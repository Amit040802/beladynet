#include <stdexcept>

#include "beladynet/model.hpp"
#include "beladynet/policies.hpp"
#include "beladynet/predictive_policy.hpp"

namespace beladynet {

bool is_known_policy(const std::string& name) {
    return name == "lru" || name == "random" || name == "srrip" || name == "belady" ||
           name == "hawkeye" || name == "learned";
}

std::unique_ptr<ReplacementPolicy> make_policy(const std::string& name, const PolicyOptions& opts) {
    if (name == "lru") return std::make_unique<LruPolicy>();
    if (name == "random") return std::make_unique<RandomPolicy>(opts.seed);
    if (name == "srrip") return std::make_unique<SrripPolicy>();
    if (name == "belady") return std::make_unique<BeladyPolicy>();
    if (name == "hawkeye") return std::make_unique<PredictivePolicy>("hawkeye", nullptr);
    if (name == "learned") {
        if (opts.model_path.empty()) throw std::invalid_argument("policy 'learned' needs --model");
        return std::make_unique<PredictivePolicy>("learned", load_predictor(opts.model_path));
    }
    throw std::invalid_argument("unknown policy: " + name);
}

}  // namespace beladynet
