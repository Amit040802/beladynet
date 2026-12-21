// Model-file inference engines and the predictor-driven policy.
#include <gtest/gtest.h>

#include <fstream>
#include <sstream>

#include "beladynet/dataset.hpp"
#include "beladynet/model.hpp"
#include "beladynet/predictive_policy.hpp"
#include "test_util.hpp"

using namespace beladynet;
using beladynet::testing::make_config;
using beladynet::testing::make_trace;

namespace {

std::string header(const std::string& kind, int history) {
    std::ostringstream o;
    o << "BELADYNET_MODEL 1\nfeature_version " << kFeatureVersion << "\nkind " << kind << "\nhistory " << history
      << "\nfields " << kNumFields;
    for (int c : kFieldCard) o << " " << c;
    o << "\n";
    return o.str();
}

std::string write_file(const std::string& name, const std::string& body) {
    const std::string path = ::testing::TempDir() + "/" + name;
    std::ofstream(path) << body;
    return path;
}

// history-1 MLP with 1-dim embeddings: emb.0[v] = v, all other fields 0, one linear layer
// logit = pc_ctr_value - 4.5
std::string tiny_mlp() {
    std::ostringstream o;
    o << header("mlp", 1);
    for (int f = 0; f < kNumFields; ++f) {
        o << "tensor emb." << f << " 2 " << kFieldCard[f] << " 1\n";
        for (int v = 0; v < kFieldCard[f]; ++v) o << (f == 0 ? v : 0) << " ";
        o << "\n";
    }
    o << "tensor fc.0.weight 2 1 " << kNumFields << "\n1 0 0 0 0 0\ntensor fc.0.bias 1 1\n-4.5\nend\n";
    return o.str();
}

// history-1 perceptron: bias plus +10 / -10 depending on the reuse bucket.
std::string tiny_perceptron(int bias, bool reuse_rule) {
    std::ostringstream o;
    o << header("perceptron", 1) << "tensor table 3 1 " << kNumFields << " 9\n";
    for (int f = 0; f < kNumFields; ++f)
        for (int v = 0; v < 9; ++v) o << ((reuse_rule && f == kReuse) ? (v <= 3 ? 10 : -10) : 0) << " ";
    o << "\ntensor bias 1 1\n" << bias << "\nend\n";
    return o.str();
}

FeatureWindow window_with(const StepFeatures& f, int k = 1) {
    FeatureWindow w(k);
    w.push(f);
    return w;
}

}  // namespace

TEST(Model, TinyMlpHandComputed) {
    auto p = load_predictor(write_file("mlp.txt", tiny_mlp()));
    EXPECT_EQ(p->kind(), "mlp");
    StepFeatures f{5, 1, 1, 1, 1, 1};
    EXPECT_FLOAT_EQ(p->logit(window_with(f)), 0.5f);
    f[0] = 4;
    EXPECT_FLOAT_EQ(p->logit(window_with(f)), -0.5f);
}

TEST(Model, PerceptronSumsTableEntries) {
    auto p = load_predictor(write_file("perc.txt", tiny_perceptron(-1, true)));
    StepFeatures f{1, 1, 2, 1, 1, 1};
    EXPECT_FLOAT_EQ(p->logit(window_with(f)), 9.0f);  // -1 + 10
    f[kReuse] = 6;
    EXPECT_FLOAT_EQ(p->logit(window_with(f)), -11.0f);
}

TEST(Model, LstmWithZeroWeightsReturnsOutputBias) {
    std::ostringstream o;
    const int H = 2, D = kNumFields;  // 1-dim embeddings
    o << header("lstm", 3);
    for (int f = 0; f < kNumFields; ++f) {
        o << "tensor emb." << f << " 2 " << kFieldCard[f] << " 1\n";
        for (int v = 0; v < kFieldCard[f]; ++v) o << "0.5 ";
        o << "\n";
    }
    auto zeros = [&](const std::string& name, int r, int c) {
        o << "tensor " << name << " 2 " << r << " " << c << "\n";
        for (int i = 0; i < r * c; ++i) o << "0 ";
        o << "\n";
    };
    zeros("lstm.w_ih", 4 * H, D);
    zeros("lstm.w_hh", 4 * H, H);
    o << "tensor lstm.b_ih 1 " << 4 * H << "\n0 0 0 0 0 0 0 0\ntensor lstm.b_hh 1 " << 4 * H << "\n0 0 0 0 0 0 0 0\n";
    o << "tensor out.weight 2 1 " << H << "\n1 1\ntensor out.bias 1 1\n0.25\nend\n";
    auto p = load_predictor(write_file("lstm.txt", o.str()));
    // With zero weights the gates are sigmoid(0)=0.5 and g=tanh(0)=0, so c=h=0.
    EXPECT_FLOAT_EQ(p->logit(window_with(StepFeatures{1, 1, 1, 1, 1, 1}, 3)), 0.25f);
}

TEST(Model, RejectsMismatchedFeatureSchema) {
    std::string body = tiny_mlp();
    body.replace(body.find("fields 6 9"), 10, "fields 6 8");
    EXPECT_THROW(load_predictor(write_file("bad.txt", body)), std::runtime_error);
}

TEST(LearnedPolicy, AverseInsertionResistsThrashing) {
    // Cyclic pattern over 8 lines in a 4-way set: LRU never hits. A predictor that marks
    // everything averse keeps evicting the newest line, so 3 lines stay resident (like MIN).
    std::vector<uint64_t> lines;
    for (int r = 0; r < 50; ++r)
        for (uint64_t l = 0; l < 8; ++l) lines.push_back(l);
    const auto trace = make_trace(lines);
    PolicyOptions opts;
    opts.model_path = write_file("averse.txt", tiny_perceptron(-1, false));
    const auto hits = [&](const std::string& p) {
        return simulate(trace, make_config("C:256:4:1", p), opts).levels[0].stats.hits;
    };
    EXPECT_EQ(hits("lru"), 0u);
    EXPECT_GT(hits("learned"), trace.records.size() * 3 / 10);
    EXPECT_LE(hits("learned"), hits("belady"));
}

TEST(LearnedPolicy, SmallWorkingSetIsNotStarvedByStaleFriendlyLines) {
    // Regression test: a 16-way set is filled with 16 "stale" friendly lines from an earlier
    // phase, then a working set of 8 lines is reused cyclically. Every reuse after the first
    // round must hit; stale lines must be the ones that get evicted.
    std::vector<uint64_t> lines;
    for (uint64_t l = 100; l < 116; ++l) lines.push_back(l);
    for (int r = 0; r < 20; ++r)
        for (uint64_t l = 0; l < 8; ++l) lines.push_back(l);
    PolicyOptions opts;
    opts.model_path = write_file("friendly.txt", tiny_perceptron(+1, false));  // always friendly
    const SimResult r = simulate(make_trace(lines), make_config("C:1K:16:1", "learned"), opts);
    EXPECT_EQ(r.levels[0].stats.hits, 8u * 19u);
}

TEST(LearnedPolicy, OnlineFeaturesMatchTheDataset) {
    // The features the policy computes online at the LLC must equal the dataset features.
    std::vector<uint64_t> lines;
    for (uint64_t i = 0; i < 4000; ++i) lines.push_back((i * 7919) % 900 + (i % 3 == 0 ? 0 : i % 50));
    const auto trace = make_trace(lines);
    const HierarchyConfig cfg = make_config("L1:512:2:1,L2:2K:4:4,L3:8K:8:10");

    std::vector<StepFeatures> online;
    auto factory = [&](const LevelConfig& c, size_t i) -> std::unique_ptr<ReplacementPolicy> {
        if (i + 1 < cfg.levels.size()) return make_policy(c.policy, {});
        auto p = std::make_unique<PredictivePolicy>("hawkeye", nullptr);
        p->record_features(&online);
        return p;
    };
    Hierarchy h(cfg, factory);
    h.run(trace.records);

    const LabelledStream ls = label_llc_stream(trace, cfg, {});
    const auto offline = extract_features(ls.stream, ls.num_sets, ls.assoc);
    ASSERT_EQ(online.size(), offline.size());
    EXPECT_EQ(online, offline);
}

TEST(LearnedPolicy, HawkeyeLiteNeverBeatsBelady) {
    std::vector<uint64_t> lines;
    for (uint64_t i = 0; i < 6000; ++i) lines.push_back((i % 5 == 0) ? (i * 31) % 2000 : i % 40);
    const auto trace = make_trace(lines);
    const auto cfg = [](const std::string& p) { return make_config("C:2K:8:1", p); };
    EXPECT_LE(simulate(trace, cfg("hawkeye"), {}).levels[0].stats.hits,
              simulate(trace, cfg("belady"), {}).levels[0].stats.hits);
}
