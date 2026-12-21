// Predictor-driven replacement (Hawkeye-style insertion on top of 3-bit RRIP).
//
// On every LLC access the online FeatureExtractor produces the step features, the predictor
// classifies the access as cache-friendly or cache-averse, and:
//   friendly -> RRPV 0 (and on insertion, age the other lines, saturating at 6),
//   averse   -> RRPV 7 (first in line for eviction).
// The victim is a line with RRPV 7 if one exists, otherwise the line with the highest RRPV.
//
//   "hawkeye": predictor = OPTgen-trained 3-bit PC counter >= 4 (simplified Hawkeye)
//   "learned": predictor = an exported BeladyNet model (MLP / int8 MLP / LSTM / perceptron)
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "beladynet/cache.hpp"
#include "beladynet/features.hpp"
#include "beladynet/model.hpp"

namespace beladynet {

class PredictivePolicy : public ReplacementPolicy {
public:
    // predictor == nullptr selects the Hawkeye-lite PC-counter rule.
    PredictivePolicy(std::string name, std::unique_ptr<Predictor> predictor, FeatureParams params = {});

    std::string name() const override { return name_; }
    void init(uint32_t num_sets, uint32_t num_ways) override;
    void on_access(uint32_t set, const AccessInfo& info) override;
    void on_hit(uint32_t set, uint32_t way, const AccessInfo& info) override;
    uint32_t victim(uint32_t set, const AccessInfo& info) override;
    void on_fill(uint32_t set, uint32_t way, const AccessInfo& info) override;

    // Testing hook: record the step features computed online.
    void record_features(std::vector<StepFeatures>* sink) { sink_ = sink; }
    uint64_t predictions() const { return predictions_; }
    uint64_t friendly_predictions() const { return friendly_; }

private:
    static constexpr uint8_t kMaxRrpv = 7;
    std::string name_;
    std::unique_ptr<Predictor> predictor_;
    FeatureParams params_;
    std::unique_ptr<FeatureExtractor> extractor_;
    std::unique_ptr<FeatureWindow> window_;
    uint32_t ways_ = 0;
    std::vector<uint8_t> rrpv_;
    bool current_friendly_ = false;
    std::vector<StepFeatures>* sink_ = nullptr;
    uint64_t predictions_ = 0, friendly_ = 0;
};

}  // namespace beladynet
