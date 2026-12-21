#include "beladynet/features.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace beladynet {

OptGen::OptGen(uint32_t assoc, uint32_t window)
    : assoc_(assoc), window_(window), hist_(window), occ_(window, 0) {}

FeatureExtractor::FeatureExtractor(uint32_t num_sets, uint32_t assoc, FeatureParams params)
    : params_(params), num_sets_(num_sets), assoc_(assoc) {
    if (num_sets == 0 || (num_sets & (num_sets - 1)) != 0)
        throw std::invalid_argument("FeatureExtractor: number of sets must be a power of two");
    set_bits_ = 0;
    while ((1u << set_bits_) < num_sets_) ++set_bits_;
    reuse_len_ = std::max(1u, params_.reuse_window_mult * assoc_);

    pc_ctr_.assign(size_t{1} << params_.pc_table_bits, params_.counter_init);
    pc_conf_.assign(size_t{1} << params_.pc_table_bits, 0);
    const uint32_t sampled = (num_sets_ + params_.optgen_sample_every - 1) / params_.optgen_sample_every;
    optgen_.assign(sampled, OptGen(assoc_, params_.optgen_window_mult * assoc_));
    reuse_tags_.assign(static_cast<size_t>(num_sets_) * reuse_len_, 0);
    set_time_.assign(num_sets_, 0);
    stride_.assign(size_t{1} << params_.stride_table_bits, StrideEntry{});
    page_.assign(size_t{1} << params_.page_table_bits, PageEntry{});
}

uint32_t FeatureExtractor::pc_index(uint32_t pc) const {
    return mix32(pc ^ 0x5bd1e995u) & ((1u << params_.pc_table_bits) - 1);
}

void FeatureExtractor::train(uint32_t idx, bool opt_hit) {
    uint8_t& c = pc_ctr_[idx];
    if (opt_hit) {
        if (c < 7) ++c;
    } else if (c > 0) {
        --c;
    }
    if (pc_conf_[idx] < 255) ++pc_conf_[idx];
}

uint8_t FeatureExtractor::reuse_bucket(uint32_t set, uint16_t partial_tag) const {
    const uint64_t t = set_time_[set];
    const uint16_t* ring = &reuse_tags_[static_cast<size_t>(set) * reuse_len_];
    const uint64_t depth = std::min<uint64_t>(reuse_len_, t);
    uint64_t dist = 0;  // 0 = not found
    for (uint64_t k = 1; k <= depth; ++k) {
        if (ring[(t - k) % reuse_len_] == partial_tag) {
            dist = k;
            break;
        }
    }
    const uint64_t a = assoc_;
    if (dist == 0) return 6;
    if (dist <= std::max<uint64_t>(1, a / 4)) return 1;
    if (dist <= std::max<uint64_t>(1, a / 2)) return 2;
    if (dist <= a) return 3;
    if (dist <= a + a / 2) return 4;
    if (dist <= 2 * a) return 5;
    return 6;
}

StepFeatures FeatureExtractor::observe(uint32_t set, uint64_t line, uint32_t pc, bool is_write) {
    StepFeatures f{};

    // ---- features from the state *before* this access ----
    const uint32_t pci = pc_index(pc);
    f[kPcCtr] = static_cast<uint8_t>(1 + pc_ctr_[pci]);
    const uint8_t conf = pc_conf_[pci];
    f[kPcConf] = conf == 0 ? 1 : conf < 4 ? 2 : conf < 16 ? 3 : 4;

    const uint16_t ptag =
        static_cast<uint16_t>(mix32(line >> set_bits_) & ((1u << params_.reuse_tag_bits) - 1));
    f[kReuse] = reuse_bucket(set, ptag);

    StrideEntry& se = stride_[mix32(pc ^ 0x27d4eb2fu) & ((1u << params_.stride_table_bits) - 1)];
    if (!se.valid) {
        f[kStride] = 1;
    } else {
        const int delta = std::abs(static_cast<int16_t>(static_cast<uint16_t>(line) - se.last_line));
        f[kStride] = delta == 0 ? 2 : delta == 1 ? 3 : delta <= 8 ? 4 : delta <= 64 ? 5 : 6;
    }

    const uint64_t page = line >> params_.page_shift;
    PageEntry& pe = page_[mix32(page ^ 0x165667b1u) & ((1u << params_.page_table_bits) - 1)];
    const uint16_t page_tag = static_cast<uint16_t>(mix32(page) >> 16);
    if (!pe.valid || pe.tag != page_tag) {
        f[kPage] = 1;
    } else {
        const uint64_t dt = global_time_ - pe.time;
        f[kPage] = dt <= 16 ? 2 : dt <= 256 ? 3 : 4;
    }
    f[kWrite] = is_write ? 2 : 1;

    // ---- state updates ----
    if (set % params_.optgen_sample_every == 0)
        optgen_[set / params_.optgen_sample_every].access(
            line, pci, [this](uint32_t idx, bool hit) { train(idx, hit); });
    reuse_tags_[static_cast<size_t>(set) * reuse_len_ + set_time_[set] % reuse_len_] = ptag;
    ++set_time_[set];
    se = StrideEntry{true, static_cast<uint16_t>(line)};
    pe = PageEntry{true, page_tag, global_time_};
    ++global_time_;
    return f;
}

}  // namespace beladynet
