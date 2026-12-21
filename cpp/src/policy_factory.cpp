#include <stdexcept>

#include "beladynet/policies.hpp"

namespace beladynet {

bool is_known_policy(const std::string& name) {
    return name == "lru" || name == "random" || name == "srrip" || name == "belady";
}

std::unique_ptr<ReplacementPolicy> make_policy(const std::string& name, const PolicyOptions& opts) {
    if (name == "lru") return std::make_unique<LruPolicy>();
    if (name == "random") return std::make_unique<RandomPolicy>(opts.seed);
    if (name == "srrip") return std::make_unique<SrripPolicy>();
    if (name == "belady") return std::make_unique<BeladyPolicy>();
    throw std::invalid_argument("unknown policy: " + name);
}

}  // namespace beladynet
