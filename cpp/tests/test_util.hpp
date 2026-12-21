// Helpers shared by the unit tests.
#pragma once

#include <string>
#include <vector>

#include "beladynet/simulator.hpp"

namespace beladynet::testing {

// Builds an in-memory trace where each element is a line id (address = id * 64).
inline Trace make_trace(const std::vector<uint64_t>& line_ids, uint32_t pc = 1,
                        const std::vector<bool>& writes = {}) {
    Trace t;
    t.header.workload = "unit";
    for (size_t i = 0; i < line_ids.size(); ++i) {
        const bool w = i < writes.size() && writes[i];
        t.records.push_back({line_ids[i] * 64, pc, w});
    }
    t.header.num_records = t.records.size();
    t.header.num_instructions = t.records.size();
    return t;
}

// Hierarchy from a level spec string, with an optional LLC policy override.
inline HierarchyConfig make_config(const std::string& levels, const std::string& llc_policy = "",
                                   bool inclusive = false) {
    HierarchyConfig cfg;
    cfg.levels = parse_levels(levels);
    if (!llc_policy.empty()) cfg.levels.back().policy = llc_policy;
    cfg.inclusive = inclusive;
    return cfg;
}

inline uint64_t llc_hits(const SimResult& r) { return r.levels.back().stats.hits; }

}  // namespace beladynet::testing
