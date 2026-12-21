// Online feature extraction for the last-level cache.
//
// Every feature is computable by hardware at the time of the access (no future information).
// The same code produces the training dataset (`beladynet_sim dump`) and feeds the Learned
// policy at inference time, so training and deployment can never disagree on features.
//
// Per access we produce one "step" of kNumFields small categorical values. Value 0 of every
// field is reserved for padding (history slots before the first access). A model sees the last
// k steps (the current access and k-1 previous LLC accesses).
//
//   pc_ctr  1..8  per-PC 3-bit counter trained online by OPTgen (Hawkeye's idea): OPTgen
//                 replays Belady's decisions on *past* accesses of sampled sets, so the counter
//                 says "lines loaded by this PC usually were kept by OPT".
//   pc_conf 1..4  how many OPTgen training events that PC has seen (0, 1-3, 4-15, 16+)
//   reuse   1..6  set-local reuse distance of this line, relative to associativity A:
//                 <=A/4, <=A/2, <=A, <=1.5A, <=2A, not seen in the last 2A set accesses
//   stride  1..6  line delta vs. the previous LLC access of the same PC:
//                 none, 0, +-1, <=8, <=64, larger
//   page    1..4  LLC accesses since this 4 KB page was last touched: none, <=16, <=256, more
//   write   1..2  load or store miss
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace beladynet {

inline constexpr int kNumFields = 6;
inline constexpr const char kFeatureVersion[] = "beladynet-features-v1";

enum Field : int { kPcCtr = 0, kPcConf, kReuse, kStride, kPage, kWrite };
inline constexpr std::array<const char*, kNumFields> kFieldNames = {"pc_ctr", "pc_conf", "reuse",
                                                                   "stride", "page",    "write"};
// Number of distinct values per field, including the padding value 0.
inline constexpr std::array<int, kNumFields> kFieldCard = {9, 5, 7, 7, 5, 3};

using StepFeatures = std::array<uint8_t, kNumFields>;

struct FeatureParams {
    uint32_t pc_table_bits = 11;      // 2048-entry per-PC counter table
    uint32_t optgen_sample_every = 4; // OPTgen watches 1 in 4 sets (64 of 256, as in Hawkeye)
    uint32_t optgen_window_mult = 8;  // OPTgen history = 8 x associativity accesses per set
    uint32_t reuse_window_mult = 2;   // reuse history = 2 x associativity partial tags per set
    uint32_t reuse_tag_bits = 10;     // partial tag width in the reuse history
    uint32_t stride_table_bits = 8;   // 256-entry per-PC last-address table
    uint32_t page_table_bits = 8;     // 256-entry recent-page table
    uint32_t page_shift = 6;          // line address >> 6 = 4 KB page (for 64-byte lines)
    uint8_t counter_init = 4;         // initial value of the 3-bit PC counters
};

// OPTgen (Jain & Lin, ISCA'16): computes, for past accesses of one cache set, whether
// Belady's OPT would have hit. An access's outcome becomes known when its line is reused
// (or falls out of the history window), using an occupancy vector of the set over time.
class OptGen {
public:
    OptGen(uint32_t assoc, uint32_t window);

    // Processes an access; calls train(pc_index, opt_hit) for each earlier access whose OPT
    // outcome is resolved by this access.
    template <typename TrainFn>
    void access(uint64_t line, uint32_t pc_index, TrainFn&& train);

private:
    struct Entry {
        uint64_t line = 0;
        uint32_t pc_index = 0;
        bool resolved = true;
    };
    uint32_t assoc_;
    uint32_t window_;
    std::vector<Entry> hist_;     // ring buffer: hist_[time % window_]
    std::vector<uint8_t> occ_;    // occupancy (lines OPT keeps) per time quantum
    uint64_t time_ = 0;
};

class FeatureExtractor {
public:
    FeatureExtractor(uint32_t num_sets, uint32_t assoc, FeatureParams params = {});

    // Computes the features of this access from the current state, then updates the state.
    StepFeatures observe(uint32_t set, uint64_t line, uint32_t pc, bool is_write);

    // Current OPTgen counter (0..7) for a PC; used by the Hawkeye-lite policy.
    uint8_t pc_counter(uint32_t pc) const { return pc_ctr_[pc_index(pc)]; }
    const FeatureParams& params() const { return params_; }

private:
    uint32_t pc_index(uint32_t pc) const;
    uint8_t reuse_bucket(uint32_t set, uint16_t partial_tag) const;
    void train(uint32_t pc_index, bool opt_hit);

    struct StrideEntry {
        bool valid = false;
        uint16_t last_line = 0;  // low 16 bits of the last line address
    };
    struct PageEntry {
        bool valid = false;
        uint16_t tag = 0;
        uint64_t time = 0;
    };

    FeatureParams params_;
    uint32_t num_sets_, assoc_, set_bits_;
    uint32_t reuse_len_;
    std::vector<uint8_t> pc_ctr_, pc_conf_;
    std::vector<OptGen> optgen_;          // one per sampled set
    std::vector<uint16_t> reuse_tags_;    // num_sets * reuse_len_ ring buffers
    std::vector<uint64_t> set_time_;      // accesses seen per set
    std::vector<StrideEntry> stride_;
    std::vector<PageEntry> page_;
    uint64_t global_time_ = 0;
};

// Sliding window over the last k step features. at(0) is the oldest step, at(k-1) the
// current access. Slots older than the first access hold zeros (padding).
class FeatureWindow {
public:
    explicit FeatureWindow(int k) : k_(k), buf_(static_cast<size_t>(k), StepFeatures{}) {}
    void push(const StepFeatures& f) {
        buf_[pos_] = f;
        pos_ = (pos_ + 1) % static_cast<size_t>(k_);
    }
    const StepFeatures& at(int i) const { return buf_[(pos_ + static_cast<size_t>(i)) % k_]; }
    int size() const { return k_; }

private:
    int k_;
    std::vector<StepFeatures> buf_;
    size_t pos_ = 0;
};

// Mixing function for table indices (murmur3 finalizer).
inline uint32_t mix32(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

template <typename TrainFn>
void OptGen::access(uint64_t line, uint32_t pc_index, TrainFn&& train) {
    const uint64_t t = time_;
    // 1) Previous access to this line inside the window (newest first). Its OPT outcome is
    //    decided now: OPT could keep the line over [s, t) iff the set never exceeded its
    //    capacity during that interval.
    const uint64_t oldest = (t >= window_) ? t - window_ + 1 : 0;
    for (uint64_t s = t; s-- > oldest;) {
        Entry& e = hist_[s % window_];
        if (e.line != line) continue;
        if (!e.resolved) {
            uint8_t peak = 0;
            for (uint64_t q = s; q < t; ++q) peak = std::max(peak, occ_[q % window_]);
            const bool opt_hit = peak < assoc_;
            if (opt_hit)
                for (uint64_t q = s; q < t; ++q) ++occ_[q % window_];
            train(e.pc_index, opt_hit);
            e.resolved = true;
        }
        break;
    }
    // 2) The entry leaving the window was never reused within it: OPT would not keep it.
    Entry& slot = hist_[t % window_];
    if (t >= window_ && !slot.resolved) train(slot.pc_index, false);
    slot = Entry{line, pc_index, false};
    occ_[t % window_] = 0;
    ++time_;
}

}  // namespace beladynet
