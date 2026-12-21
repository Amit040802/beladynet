#include "beladynet/predictive_policy.hpp"

namespace beladynet {

PredictivePolicy::PredictivePolicy(std::string name, std::unique_ptr<Predictor> predictor, FeatureParams params)
    : name_(std::move(name)), predictor_(std::move(predictor)), params_(params) {}

void PredictivePolicy::init(uint32_t num_sets, uint32_t num_ways) {
    ways_ = num_ways;
    rrpv_.assign(static_cast<size_t>(num_sets) * num_ways, kMaxRrpv);
    extractor_ = std::make_unique<FeatureExtractor>(num_sets, num_ways, params_);
    window_ = std::make_unique<FeatureWindow>(predictor_ ? predictor_->history() : 1);
}

void PredictivePolicy::on_access(uint32_t set, const AccessInfo& info) {
    const StepFeatures f = extractor_->observe(set, info.line, info.pc, info.is_write);
    if (sink_) sink_->push_back(f);
    window_->push(f);
    current_friendly_ = predictor_ ? predictor_->logit(*window_) >= 0.0f : f[kPcCtr] >= 5;
    ++predictions_;
    friendly_ += current_friendly_ ? 1 : 0;
}

void PredictivePolicy::on_hit(uint32_t set, uint32_t way, const AccessInfo&) {
    rrpv_[static_cast<size_t>(set) * ways_ + way] = current_friendly_ ? 0 : kMaxRrpv;
}

void PredictivePolicy::on_fill(uint32_t set, uint32_t way, const AccessInfo&) {
    uint8_t* s = &rrpv_[static_cast<size_t>(set) * ways_];
    if (current_friendly_) {
        // Age the other friendly lines, but only while none of them has reached RRPV 6.
        // Without this check, old and new lines pile up at 6, their order is lost, and the
        // lowest-index tie-break evicts freshly inserted lines while dead lines stay resident
        // (a small working set then thrashes behind stale lines of a previous phase).
        bool saturated = false;
        for (uint32_t w = 0; w < ways_; ++w)
            if (w != way && s[w] == kMaxRrpv - 1) saturated = true;
        if (!saturated)
            for (uint32_t w = 0; w < ways_; ++w)
                if (w != way && s[w] < kMaxRrpv - 1) ++s[w];
        s[way] = 0;
    } else {
        s[way] = kMaxRrpv;
    }
}

uint32_t PredictivePolicy::victim(uint32_t set, const AccessInfo&) {
    const uint8_t* s = &rrpv_[static_cast<size_t>(set) * ways_];
    uint32_t best = 0;
    for (uint32_t w = 0; w < ways_; ++w) {
        if (s[w] == kMaxRrpv) return w;
        if (s[w] > s[best]) best = w;
    }
    return best;
}

}  // namespace beladynet
