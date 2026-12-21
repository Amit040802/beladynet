#include "beladynet/policies.hpp"

#include <stdexcept>

namespace beladynet {

// ---- LRU ------------------------------------------------------------------------------
void LruPolicy::init(uint32_t num_sets, uint32_t num_ways) {
    ways_ = num_ways;
    stamp_.assign(static_cast<size_t>(num_sets) * num_ways, 0);
}

uint32_t LruPolicy::victim(uint32_t set, const AccessInfo&) {
    const uint64_t* s = &stamp_[static_cast<size_t>(set) * ways_];
    uint32_t best = 0;
    for (uint32_t w = 1; w < ways_; ++w)
        if (s[w] < s[best]) best = w;
    return best;
}

// ---- Random ---------------------------------------------------------------------------
uint32_t RandomPolicy::victim(uint32_t, const AccessInfo&) {
    // splitmix64 step
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<uint32_t>(z % ways_);
}

// ---- SRRIP ----------------------------------------------------------------------------
void SrripPolicy::init(uint32_t num_sets, uint32_t num_ways) {
    ways_ = num_ways;
    rrpv_.assign(static_cast<size_t>(num_sets) * num_ways, kMax);
}

uint32_t SrripPolicy::victim(uint32_t set, const AccessInfo&) {
    uint8_t* s = &rrpv_[static_cast<size_t>(set) * ways_];
    while (true) {
        for (uint32_t w = 0; w < ways_; ++w)
            if (s[w] == kMax) return w;
        for (uint32_t w = 0; w < ways_; ++w) ++s[w];  // age everyone and retry
    }
}

// ---- Belady ---------------------------------------------------------------------------
void BeladyPolicy::init(uint32_t num_sets, uint32_t num_ways) {
    ways_ = num_ways;
    next_.assign(static_cast<size_t>(num_sets) * num_ways, kNever);
}

uint32_t BeladyPolicy::victim(uint32_t set, const AccessInfo&) {
    const uint64_t* s = &next_[static_cast<size_t>(set) * ways_];
    uint32_t best = 0;
    for (uint32_t w = 1; w < ways_; ++w)
        if (s[w] > s[best]) best = w;
    return best;
}

}  // namespace beladynet
