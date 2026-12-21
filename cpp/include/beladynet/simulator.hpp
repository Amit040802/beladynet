// High-level simulation entry points used by the CLI, the Python wrapper and the tests.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "beladynet/cache.hpp"
#include "beladynet/policies.hpp"
#include "beladynet/trace.hpp"

namespace beladynet {

// Default hierarchy, scaled down ~8x from a modern core together with the working sets so
// that traces of a few million accesses still stress the last-level cache.
inline constexpr const char kDefaultLevels[] = "L1:16K:4:4,L2:64K:8:12,L3:256K:16:40";

struct SimJob {
    std::string trace_path;
    HierarchyConfig hierarchy;
    PolicyOptions policy_opts;
    uint64_t max_records = 0;  // 0 = whole trace
    std::string tag;
};

struct LevelResult {
    LevelConfig config;
    LevelStats stats;
};

struct SimResult {
    std::string workload;
    std::vector<LevelResult> levels;
    uint64_t accesses = 0;
    uint64_t instructions = 0;
    uint64_t total_cycles = 0;
    uint64_t memory_writes = 0;
    double amat = 0.0;
    double seconds = 0.0;
};

// Runs a trace through the hierarchy. Levels whose policy is "belady" get exact future
// knowledge of their own access stream: in a non-inclusive hierarchy the stream reaching
// level i depends only on the levels above it, so it is recorded in an earlier pass.
// (In inclusive mode back-invalidations make this an approximation.)
SimResult simulate(const Trace& trace, const HierarchyConfig& cfg, const PolicyOptions& opts);

// Records the demand stream that reaches `level` (policies as configured, Belady levels
// above it resolved). Used for dataset generation and oracle labelling.
std::vector<AccessInfo> record_level_stream(const Trace& trace, const HierarchyConfig& cfg,
                                            const PolicyOptions& opts, size_t level);

std::string to_json(const SimResult& r, const SimJob& job);

// Parses CLI-style arguments shared by `run` and `batch` jobs. Unknown flags throw.
SimJob parse_job_args(const std::vector<std::string>& args, std::string* out_path = nullptr);

}  // namespace beladynet
