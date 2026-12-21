// Synthetic workloads with deliberately different cache behaviour.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tracer.hpp"

namespace beladynet {

struct WorkloadSpec {
    std::string name;
    uint32_t id;  // also the PC namespace: PCs are id*100 + site
    std::string description;
};

struct GeneratedTrace {
    Tracer tracer;
    std::vector<std::pair<std::string, double>> params;  // sizes used, written to the .meta.json
};

// All workloads in a fixed order.
const std::vector<WorkloadSpec>& workload_specs();

// Runs the named workload kernel and returns its trace. `small` selects tiny problem sizes
// (used by unit tests and CI). Throws std::invalid_argument for unknown names.
GeneratedTrace generate_workload(const std::string& name, bool small);

}  // namespace beladynet
