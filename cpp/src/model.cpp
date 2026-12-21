#include "beladynet/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace beladynet {
namespace {

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Embedding tables (one per field) shared by the MLP and LSTM engines.
struct Embeddings {
    std::vector<const Tensor*> tables;
    int dim = 0;

    Embeddings(const ModelFile& m, size_t fields) {
        for (size_t f = 0; f < fields; ++f) tables.push_back(&m.at("emb." + std::to_string(f)));
        dim = tables[0]->dims[1];
    }
    // Writes the concatenated embeddings of one step into out[0 .. F*dim).
    void step(const StepFeatures& s, float* out) const {
        for (size_t f = 0; f < tables.size(); ++f) {
            const float* row = &tables[f]->data[static_cast<size_t>(s[f]) * dim];
            std::copy(row, row + dim, out + f * dim);
        }
    }
};

// ---- Model A: embeddings + MLP (float32) ------------------------------------------------
class MlpPredictor : public Predictor {
public:
    explicit MlpPredictor(const ModelFile& m) : m_(m), emb_(m_, m_.cards.size()) {
        for (int i = 0; m_.has("fc." + std::to_string(i) + ".weight"); ++i) {
            layers_.push_back({&m_.at("fc." + std::to_string(i) + ".weight"), &m_.at("fc." + std::to_string(i) + ".bias")});
        }
        if (layers_.empty()) throw std::runtime_error("mlp model has no layers");
        x_.resize(static_cast<size_t>(m_.history) * m_.cards.size() * emb_.dim);
    }
    float logit(const FeatureWindow& w) override {
        const size_t step_len = m_.cards.size() * emb_.dim;
        for (int p = 0; p < m_.history; ++p) emb_.step(w.at(p), &x_[p * step_len]);
        std::vector<float> in = x_, out;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Tensor& W = *layers_[l].first;
            const Tensor& b = *layers_[l].second;
            const int rows = W.dims[0], cols = W.dims[1];
            out.assign(rows, 0.0f);
            for (int r = 0; r < rows; ++r) {
                float acc = b.data[r];
                const float* wr = &W.data[static_cast<size_t>(r) * cols];
                for (int c = 0; c < cols; ++c) acc += wr[c] * in[c];
                out[r] = (l + 1 < layers_.size()) ? std::max(acc, 0.0f) : acc;  // ReLU between layers
            }
            in.swap(out);
        }
        return in[0];
    }
    int history() const override { return m_.history; }
    std::string kind() const override { return "mlp"; }

private:
    ModelFile m_;
    Embeddings emb_;
    std::vector<std::pair<const Tensor*, const Tensor*>> layers_;
    std::vector<float> x_;
};

// ---- Model A, int8 post-training quantisation --------------------------------------------
// int8 embeddings and weights (per-output-channel scales), int8 activations with static
// scales, int32 accumulation, float rescale + bias. Mirrors beladynet/quantize.py.
class MlpInt8Predictor : public Predictor {
public:
    explicit MlpInt8Predictor(const ModelFile& m) : m_(m), emb_(m_, m_.cards.size()) {
        for (int i = 0; m_.has("fc." + std::to_string(i) + ".weight_q"); ++i) {
            const std::string p = "fc." + std::to_string(i) + ".";
            layers_.push_back({&m_.at(p + "weight_q"), &m_.at(p + "w_scale"), &m_.at(p + "bias"),
                               m_.at(p + "in_scale").data[0]});
        }
        if (layers_.empty()) throw std::runtime_error("mlp_int8 model has no layers");
        // Pre-convert weights to int8.
        for (const Layer& l : layers_) {
            std::vector<int8_t> q(l.w->size());
            for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(l.w->data[i]);
            wq_.push_back(std::move(q));
        }
    }
    float logit(const FeatureWindow& w) override {
        const size_t step_len = m_.cards.size() * emb_.dim;
        std::vector<float> xf(static_cast<size_t>(m_.history) * step_len);
        for (int p = 0; p < m_.history; ++p) emb_.step(w.at(p), &xf[p * step_len]);
        std::vector<int32_t> a(xf.begin(), xf.end());  // embeddings already hold int8 values
        std::vector<float> y;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            const int rows = L.w->dims[0], cols = L.w->dims[1];
            y.assign(rows, 0.0f);
            for (int r = 0; r < rows; ++r) {
                int32_t acc = 0;
                const int8_t* wr = &wq_[l][static_cast<size_t>(r) * cols];
                for (int c = 0; c < cols; ++c) acc += static_cast<int32_t>(wr[c]) * a[c];
                y[r] = static_cast<float>(acc) * (L.w_scale->data[r] * L.in_scale) + L.bias->data[r];
            }
            if (l + 1 == layers_.size()) break;
            const float next_scale = layers_[l + 1].in_scale;
            a.assign(rows, 0);
            for (int r = 0; r < rows; ++r) {
                const float q = std::nearbyint(std::max(y[r], 0.0f) / next_scale);  // ReLU + quantise
                a[r] = static_cast<int32_t>(std::min(q, 127.0f));
            }
        }
        return y[0];
    }
    int history() const override { return m_.history; }
    std::string kind() const override { return "mlp_int8"; }

private:
    struct Layer {
        const Tensor* w;
        const Tensor* w_scale;
        const Tensor* bias;
        float in_scale;
    };
    ModelFile m_;
    Embeddings emb_;
    std::vector<Layer> layers_;
    std::vector<std::vector<int8_t>> wq_;
};

// ---- Model B: embeddings + single-layer LSTM (PyTorch gate order i, f, g, o) ------------
class LstmPredictor : public Predictor {
public:
    explicit LstmPredictor(const ModelFile& m)
        : m_(m), emb_(m_, m_.cards.size()), wih_(m_.at("lstm.w_ih")), whh_(m_.at("lstm.w_hh")),
          bih_(m_.at("lstm.b_ih")), bhh_(m_.at("lstm.b_hh")), wout_(m_.at("out.weight")), bout_(m_.at("out.bias")) {
        hidden_ = whh_.dims[1];
        in_ = wih_.dims[1];
    }
    float logit(const FeatureWindow& w) override {
        std::vector<float> h(hidden_, 0.0f), c(hidden_, 0.0f), x(in_), g(4 * hidden_);
        for (int p = 0; p < m_.history; ++p) {
            emb_.step(w.at(p), x.data());
            for (int r = 0; r < 4 * hidden_; ++r) {
                float acc = bih_.data[r] + bhh_.data[r];
                const float* wi = &wih_.data[static_cast<size_t>(r) * in_];
                for (int k = 0; k < in_; ++k) acc += wi[k] * x[k];
                const float* wh = &whh_.data[static_cast<size_t>(r) * hidden_];
                for (int k = 0; k < hidden_; ++k) acc += wh[k] * h[k];
                g[r] = acc;
            }
            for (int j = 0; j < hidden_; ++j) {
                const float i_g = sigmoid(g[j]);
                const float f_g = sigmoid(g[hidden_ + j]);
                const float g_g = std::tanh(g[2 * hidden_ + j]);
                const float o_g = sigmoid(g[3 * hidden_ + j]);
                c[j] = f_g * c[j] + i_g * g_g;
                h[j] = o_g * std::tanh(c[j]);
            }
        }
        float out = bout_.data[0];
        for (int j = 0; j < hidden_; ++j) out += wout_.data[j] * h[j];
        return out;
    }
    int history() const override { return m_.history; }
    std::string kind() const override { return "lstm"; }

private:
    ModelFile m_;
    Embeddings emb_;
    const Tensor &wih_, &whh_, &bih_, &bhh_, &wout_, &bout_;
    int hidden_ = 0, in_ = 0;
};

// ---- Integer perceptron: bias + sum of table[position][field][value] ---------------------
class PerceptronPredictor : public Predictor {
public:
    explicit PerceptronPredictor(const ModelFile& m) : m_(m), table_(m_.at("table")) {
        bias_ = static_cast<int32_t>(m_.at("bias").data[0]);
        vmax_ = table_.dims[2];
        for (float v : table_.data) wq_.push_back(static_cast<int32_t>(v));
    }
    float logit(const FeatureWindow& w) override {
        int32_t sum = bias_;
        const int fields = static_cast<int>(m_.cards.size());
        for (int p = 0; p < m_.history; ++p)
            for (int f = 0; f < fields; ++f) sum += wq_[(static_cast<size_t>(p) * fields + f) * vmax_ + w.at(p)[f]];
        return static_cast<float>(sum);
    }
    int history() const override { return m_.history; }
    std::string kind() const override { return "perceptron"; }

private:
    ModelFile m_;
    const Tensor& table_;
    std::vector<int32_t> wq_;
    int32_t bias_ = 0;
    int vmax_ = 0;
};

}  // namespace

const Tensor& ModelFile::at(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("model file is missing tensor " + name);
    return it->second;
}

ModelFile read_model_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open model file: " + path);
    std::string tok;
    int version = 0;
    in >> tok >> version;
    if (tok != "BELADYNET_MODEL" || version != 1) throw std::runtime_error("not a BeladyNet model file: " + path);
    ModelFile m;
    while (in >> tok) {
        if (tok == "end") break;
        if (tok == "feature_version") {
            std::string v;
            in >> v;
            if (v != kFeatureVersion) throw std::runtime_error("model was trained on features '" + v + "', simulator has '" + kFeatureVersion + "'");
        } else if (tok == "kind") {
            in >> m.kind;
        } else if (tok == "history") {
            in >> m.history;
        } else if (tok == "fields") {
            int n = 0;
            in >> n;
            m.cards.resize(n);
            for (int& c : m.cards) in >> c;
        } else if (tok == "tensor") {
            std::string name;
            int ndim = 0;
            in >> name >> ndim;
            Tensor t;
            size_t total = 1;
            for (int d = 0; d < ndim; ++d) {
                int v = 0;
                in >> v;
                t.dims.push_back(v);
                total *= static_cast<size_t>(v);
            }
            t.data.resize(total);
            for (float& v : t.data) in >> v;
            m.tensors.emplace(name, std::move(t));
        } else {
            in.ignore(1 << 20, '\n');  // unknown metadata line
        }
        if (!in) throw std::runtime_error("malformed model file: " + path);
    }
    if (m.cards.size() != static_cast<size_t>(kNumFields))
        throw std::runtime_error("model expects a different number of feature fields");
    for (int f = 0; f < kNumFields; ++f)
        if (m.cards[f] != kFieldCard[f]) throw std::runtime_error("model feature cardinalities do not match");
    if (m.history <= 0) throw std::runtime_error("model history must be positive");
    return m;
}

std::unique_ptr<Predictor> load_predictor(const std::string& path) {
    const ModelFile m = read_model_file(path);
    if (m.kind == "mlp") return std::make_unique<MlpPredictor>(m);
    if (m.kind == "mlp_int8") return std::make_unique<MlpInt8Predictor>(m);
    if (m.kind == "lstm") return std::make_unique<LstmPredictor>(m);
    if (m.kind == "perceptron") return std::make_unique<PerceptronPredictor>(m);
    throw std::runtime_error("unsupported model kind: " + m.kind);
}

}  // namespace beladynet
