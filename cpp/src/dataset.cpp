#include "beladynet/dataset.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "beladynet/simulator.hpp"

namespace beladynet {
namespace {

constexpr char kDatasetMagic[8] = {'B', 'L', 'D', 'N', 'D', 'S', 'E', 'T'};
constexpr uint32_t kDatasetVersion = 1;
constexpr uint32_t kRowSize = kNumFields + 6;
constexpr size_t kHeaderSize = 128;
static_assert(kRowSize == 12, "dataset rows are 12 bytes");

std::string schema_json() {
    std::ostringstream o;
    o << "{\"feature_version\": \"" << kFeatureVersion << "\", \"fields\": [";
    for (int i = 0; i < kNumFields; ++i)
        o << (i ? ", " : "") << "{\"name\": \"" << kFieldNames[i] << "\", \"card\": " << kFieldCard[i] << "}";
    o << "]}";
    return o.str();
}

template <typename T>
void put(char* buf, size_t off, T v) {
    std::memcpy(buf + off, &v, sizeof(T));
}
template <typename T>
T get(const char* buf, size_t off) {
    T v;
    std::memcpy(&v, buf + off, sizeof(T));
    return v;
}

}  // namespace

LabelledStream label_llc_stream(const Trace& trace, const HierarchyConfig& cfg,
                                const PolicyOptions& opts) {
    const size_t llc = cfg.levels.size() - 1;
    // The LLC's own policy does not influence the stream that reaches it (non-inclusive),
    // so record it with LRU and then replay it under Belady's MIN.
    HierarchyConfig rec = cfg;
    rec.levels[llc].policy = "lru";
    LabelledStream out;
    out.stream = record_level_stream(trace, rec, opts, llc);

    LevelConfig opt_cfg = cfg.levels[llc];
    opt_cfg.policy = "belady";
    CacheLevel opt(opt_cfg, cfg.line_size, make_policy("belady", opts));
    const std::vector<uint64_t> next = compute_next_use(out.stream);
    opt.set_next_use(next);
    out.opt_hit.resize(out.stream.size());
    for (size_t i = 0; i < out.stream.size(); ++i) {
        const AccessInfo& a = out.stream[i];
        out.opt_hit[i] = opt.access(a.line, a.pc, a.is_write, false).hit ? 1 : 0;
    }
    out.labels.resize(out.stream.size());
    for (size_t i = 0; i < out.stream.size(); ++i)
        out.labels[i] = (next[i] != kNever && out.opt_hit[next[i]]) ? 1 : 0;
    out.num_sets = opt.num_sets();
    out.assoc = opt_cfg.assoc;
    return out;
}

std::vector<StepFeatures> extract_features(const std::vector<AccessInfo>& stream, uint32_t num_sets,
                                           uint32_t assoc, const FeatureParams& params) {
    FeatureExtractor fx(num_sets, assoc, params);
    std::vector<StepFeatures> feats;
    feats.reserve(stream.size());
    for (const AccessInfo& a : stream)
        feats.push_back(fx.observe(static_cast<uint32_t>(a.line & (num_sets - 1)), a.line, a.pc, a.is_write));
    return feats;
}

void write_dataset(const std::string& path, const Dataset& ds) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write dataset: " + path);
    const std::string schema = schema_json();
    char head[kHeaderSize] = {};
    std::memcpy(head, kDatasetMagic, 8);
    put<uint32_t>(head, 8, kDatasetVersion);
    put<uint32_t>(head, 12, kRowSize);
    put<uint64_t>(head, 16, ds.rows.size());
    put<uint32_t>(head, 24, kNumFields);
    put<uint32_t>(head, 28, ds.num_sets);
    put<uint32_t>(head, 32, ds.assoc);
    put<uint32_t>(head, 36, static_cast<uint32_t>(schema.size()));
    std::memcpy(head + 40, kFeatureVersion, std::min<size_t>(31, std::strlen(kFeatureVersion)));
    std::memcpy(head + 72, ds.workload.data(), std::min<size_t>(31, ds.workload.size()));
    out.write(head, kHeaderSize);
    out.write(schema.data(), static_cast<std::streamsize>(schema.size()));

    std::vector<char> buf(ds.rows.size() * kRowSize);
    for (size_t i = 0; i < ds.rows.size(); ++i) {
        char* r = buf.data() + i * kRowSize;
        std::memcpy(r, ds.rows[i].features.data(), kNumFields);
        r[kNumFields] = static_cast<char>(ds.rows[i].label);
        r[kNumFields + 1] = static_cast<char>(ds.rows[i].flags);
        put<uint32_t>(r, kNumFields + 2, ds.rows[i].pc);
    }
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (!out) throw std::runtime_error("write failed: " + path);
}

Dataset read_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open dataset: " + path);
    char head[kHeaderSize];
    in.read(head, kHeaderSize);
    if (!in || std::memcmp(head, kDatasetMagic, 8) != 0) throw std::runtime_error("not a dataset: " + path);
    if (get<uint32_t>(head, 8) != kDatasetVersion || get<uint32_t>(head, 12) != kRowSize ||
        get<uint32_t>(head, 24) != kNumFields)
        throw std::runtime_error("incompatible dataset version: " + path);
    if (std::string(head + 40, strnlen(head + 40, 32)) != kFeatureVersion)
        throw std::runtime_error("dataset was produced with a different feature version");
    Dataset ds;
    const uint64_t n = get<uint64_t>(head, 16);
    ds.num_sets = get<uint32_t>(head, 28);
    ds.assoc = get<uint32_t>(head, 32);
    ds.workload = std::string(head + 72, strnlen(head + 72, 32));
    in.seekg(static_cast<std::streamoff>(kHeaderSize + get<uint32_t>(head, 36)));
    std::vector<char> buf(n * kRowSize);
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (!in) throw std::runtime_error("truncated dataset: " + path);
    ds.rows.resize(n);
    for (uint64_t i = 0; i < n; ++i) {
        const char* r = buf.data() + i * kRowSize;
        std::memcpy(ds.rows[i].features.data(), r, kNumFields);
        ds.rows[i].label = static_cast<uint8_t>(r[kNumFields]);
        ds.rows[i].flags = static_cast<uint8_t>(r[kNumFields + 1]);
        ds.rows[i].pc = get<uint32_t>(r, kNumFields + 2);
    }
    return ds;
}

}  // namespace beladynet
