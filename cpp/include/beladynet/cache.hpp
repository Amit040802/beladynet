// Set-associative cache levels and a configurable multi-level hierarchy.
//
// Model (documented simplifications):
//  * Demand accesses only, one core, no prefetching, serial lookup (L1 -> L2 -> ... -> DRAM).
//  * Write-allocate, write-back. A dirty eviction marks the line dirty in the next level that
//    holds it (or counts a DRAM write); write-backs never disturb replacement state.
//  * Non-inclusive (default): misses fill every level, evictions are independent.
//    Inclusive: an eviction from level i back-invalidates the line in all levels above i.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "beladynet/trace.hpp"

namespace beladynet {

inline constexpr uint64_t kNever = UINT64_MAX;  // "no future use"

// One access as seen by a single cache level.
struct AccessInfo {
    uint64_t line = 0;           // line address = byte address >> log2(line size)
    uint32_t pc = 0;             // PC id of the instruction that caused the access
    bool is_write = false;       // original CPU operation (a store's L1 miss is a read-for-ownership)
    uint64_t index = 0;          // position in this level's demand stream: 0, 1, 2, ...
    uint64_t next_use = kNever;  // oracle only: stream index of the next access to `line`
};

class ReplacementPolicy {
public:
    virtual ~ReplacementPolicy() = default;
    virtual std::string name() const = 0;
    virtual void init(uint32_t num_sets, uint32_t num_ways) = 0;
    // Called for every access before the hit/miss is resolved (hook for predictors).
    virtual void on_access(uint32_t set, const AccessInfo& info) {
        (void)set;
        (void)info;
    }
    virtual void on_hit(uint32_t set, uint32_t way, const AccessInfo& info) = 0;
    // Chooses the way to evict; only called when every way of the set is valid.
    virtual uint32_t victim(uint32_t set, const AccessInfo& info) = 0;
    // A new line has been installed in `way`.
    virtual void on_fill(uint32_t set, uint32_t way, const AccessInfo& info) = 0;
    // The line in `way` left the cache (eviction or back-invalidation).
    virtual void on_evict(uint32_t set, uint32_t way) {
        (void)set;
        (void)way;
    }
};

struct LevelConfig {
    std::string name = "L1";
    uint64_t size_bytes = 32 * 1024;
    uint32_t assoc = 8;
    uint32_t latency = 4;  // lookup latency in cycles
    std::string policy = "lru";
};

struct LevelStats {
    uint64_t accesses = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t writebacks = 0;     // dirty lines evicted from this level
    uint64_t invalidations = 0;  // back-invalidations received (inclusive mode)
};

struct CacheLine {
    bool valid = false;
    bool dirty = false;
    uint64_t line = 0;
};

class CacheLevel {
public:
    CacheLevel(LevelConfig cfg, uint32_t line_size, std::unique_ptr<ReplacementPolicy> policy);

    struct Result {
        bool hit = false;
        bool evicted = false;  // a valid line was evicted to make room
        CacheLine victim;      // the evicted line (if evicted)
    };

    // Demand access: hit -> update policy; miss -> install the line (evicting if needed).
    Result access(uint64_t line, uint32_t pc, bool is_write, bool set_dirty);
    // Removes a line if present (inclusive back-invalidation). Returns true if it was there.
    bool invalidate(uint64_t line, bool* was_dirty);
    // Marks a resident line dirty (write-back from the level above). Returns false if absent.
    bool mark_dirty(uint64_t line);
    bool contains(uint64_t line) const;

    // Oracle support (Belady): next_use[i] is the stream index of the next access after i.
    void set_next_use(std::vector<uint64_t> next_use) { next_use_ = std::move(next_use); }
    // Records the demand stream (line, pc, is_write) of this level.
    void set_recording(bool on) { recording_ = on; }
    const std::vector<AccessInfo>& recorded() const { return recorded_; }
    // Optional per-access callback after the hit/miss is resolved (used for dataset dumps).
    void set_observer(std::function<void(const AccessInfo&, bool hit)> fn) { observer_ = std::move(fn); }

    const LevelConfig& config() const { return cfg_; }
    const LevelStats& stats() const { return stats_; }
    uint32_t num_sets() const { return num_sets_; }
    uint32_t set_of(uint64_t line) const { return static_cast<uint32_t>(line & (num_sets_ - 1)); }
    ReplacementPolicy& policy() { return *policy_; }

private:
    int find_way(uint32_t set, uint64_t line) const;

    LevelConfig cfg_;
    uint32_t num_sets_;
    uint32_t ways_;
    std::vector<CacheLine> lines_;  // num_sets * ways, set-major
    std::unique_ptr<ReplacementPolicy> policy_;
    LevelStats stats_;
    std::vector<uint64_t> next_use_;
    bool recording_ = false;
    std::vector<AccessInfo> recorded_;
    std::function<void(const AccessInfo&, bool)> observer_;
};

struct HierarchyConfig {
    std::vector<LevelConfig> levels;
    uint32_t line_size = 64;
    uint32_t memory_latency = 200;
    bool inclusive = false;
};

// Parses "L1:16K:4:4,L2:64K:8:12,L3:256K:16:30" (name:size:assoc:latency[:policy]).
std::vector<LevelConfig> parse_levels(const std::string& spec);
std::string format_levels(const std::vector<LevelConfig>& levels);
// Validates sizes/associativity (powers of two, at least one set). Throws on error.
void validate(const HierarchyConfig& cfg);

using PolicyFactory = std::function<std::unique_ptr<ReplacementPolicy>(const LevelConfig&, size_t level)>;

class Hierarchy {
public:
    Hierarchy(const HierarchyConfig& cfg, const PolicyFactory& factory);

    // Simulates one CPU access and returns its latency in cycles.
    uint64_t access(uint64_t addr, uint32_t pc, bool is_write);
    void run(const std::vector<TraceRecord>& records);

    CacheLevel& level(size_t i) { return *levels_[i]; }
    const CacheLevel& level(size_t i) const { return *levels_[i]; }
    size_t num_levels() const { return levels_.size(); }
    const HierarchyConfig& config() const { return cfg_; }
    uint64_t accesses() const { return accesses_; }
    uint64_t total_cycles() const { return total_cycles_; }
    uint64_t memory_writes() const { return memory_writes_; }
    double amat() const { return accesses_ ? static_cast<double>(total_cycles_) / accesses_ : 0.0; }

private:
    void write_back(size_t from_level, uint64_t line);

    HierarchyConfig cfg_;
    uint32_t line_shift_;
    std::vector<std::unique_ptr<CacheLevel>> levels_;
    uint64_t accesses_ = 0;
    uint64_t total_cycles_ = 0;
    uint64_t memory_writes_ = 0;
};

// next_use[i] = smallest j > i with lines[j] == lines[i], or kNever.
std::vector<uint64_t> compute_next_use(const std::vector<AccessInfo>& stream);

}  // namespace beladynet
