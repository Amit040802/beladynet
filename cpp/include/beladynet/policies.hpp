// Replacement policies: LRU, Random, SRRIP, Belady (offline oracle) and predictor-driven
// policies (Hawkeye-lite and Learned, see predictive_policy.hpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "beladynet/cache.hpp"

namespace beladynet {

// Least-recently-used: evict the way with the oldest access timestamp.
class LruPolicy : public ReplacementPolicy {
public:
    std::string name() const override { return "lru"; }
    void init(uint32_t num_sets, uint32_t num_ways) override;
    void on_hit(uint32_t set, uint32_t way, const AccessInfo&) override { touch(set, way); }
    uint32_t victim(uint32_t set, const AccessInfo&) override;
    void on_fill(uint32_t set, uint32_t way, const AccessInfo&) override { touch(set, way); }

private:
    void touch(uint32_t set, uint32_t way) { stamp_[set * ways_ + way] = ++clock_; }
    uint32_t ways_ = 0;
    uint64_t clock_ = 0;
    std::vector<uint64_t> stamp_;
};

// Uniformly random victim from a fixed-seed generator (deterministic across runs).
class RandomPolicy : public ReplacementPolicy {
public:
    explicit RandomPolicy(uint64_t seed = 12345) : state_(seed) {}
    std::string name() const override { return "random"; }
    void init(uint32_t, uint32_t num_ways) override { ways_ = num_ways; }
    void on_hit(uint32_t, uint32_t, const AccessInfo&) override {}
    uint32_t victim(uint32_t set, const AccessInfo&) override;
    void on_fill(uint32_t, uint32_t, const AccessInfo&) override {}

private:
    uint32_t ways_ = 0;
    uint64_t state_;
};

// Static Re-Reference Interval Prediction (Jaleel et al., ISCA'10) with 2-bit RRPVs:
// insert with a "long" re-reference prediction (RRPV=2), promote to 0 on hit, evict RRPV=3.
class SrripPolicy : public ReplacementPolicy {
public:
    std::string name() const override { return "srrip"; }
    void init(uint32_t num_sets, uint32_t num_ways) override;
    void on_hit(uint32_t set, uint32_t way, const AccessInfo&) override { rrpv_[set * ways_ + way] = 0; }
    uint32_t victim(uint32_t set, const AccessInfo&) override;
    void on_fill(uint32_t set, uint32_t way, const AccessInfo&) override {
        rrpv_[set * ways_ + way] = kMax - 1;
    }

private:
    static constexpr uint8_t kMax = 3;
    uint32_t ways_ = 0;
    std::vector<uint8_t> rrpv_;
};

// Belady's MIN: evict the line whose next use is farthest in the future. Requires the level
// to provide AccessInfo::next_use (see CacheLevel::set_next_use). Never bypasses, so it is an
// upper bound for every other policy here (none of which bypass either).
class BeladyPolicy : public ReplacementPolicy {
public:
    std::string name() const override { return "belady"; }
    void init(uint32_t num_sets, uint32_t num_ways) override;
    void on_hit(uint32_t set, uint32_t way, const AccessInfo& info) override {
        next_[set * ways_ + way] = info.next_use;
    }
    uint32_t victim(uint32_t set, const AccessInfo& info) override;
    void on_fill(uint32_t set, uint32_t way, const AccessInfo& info) override {
        next_[set * ways_ + way] = info.next_use;
    }

private:
    uint32_t ways_ = 0;
    std::vector<uint64_t> next_;
};

struct PolicyOptions {
    uint64_t seed = 12345;   // Random policy
    std::string model_path;  // Learned policy: exported model file
};

// Creates a policy by name: lru | random | srrip | belady | hawkeye | learned.
std::unique_ptr<ReplacementPolicy> make_policy(const std::string& name, const PolicyOptions& opts);

bool is_known_policy(const std::string& name);

}  // namespace beladynet
