// Oracle labelling of the LLC access stream and the binary dataset format read by Python.
//
// Label of LLC access i: 1 ("cache-friendly") if Belady's MIN keeps the line until its next
// use, i.e. the next access to the same line hits under MIN; 0 ("cache-averse") otherwise,
// including lines that are never used again.
//
// File layout (little-endian): 128-byte header, schema JSON (schema_len bytes), then rows of
// 12 bytes: uint8 features[kNumFields], uint8 label, uint8 flags (bit0 = MIN hit), uint32 pc.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "beladynet/cache.hpp"
#include "beladynet/features.hpp"
#include "beladynet/policies.hpp"
#include "beladynet/trace.hpp"

namespace beladynet {

struct LabelledStream {
    std::vector<AccessInfo> stream;  // LLC demand accesses in order
    std::vector<uint8_t> labels;     // Belady friendly (1) / averse (0)
    std::vector<uint8_t> opt_hit;    // did this access hit under Belady?
    uint32_t num_sets = 0;
    uint32_t assoc = 0;
};

// Records the stream reaching the last level and labels it with Belady's MIN.
LabelledStream label_llc_stream(const Trace& trace, const HierarchyConfig& cfg,
                                const PolicyOptions& opts);

std::vector<StepFeatures> extract_features(const std::vector<AccessInfo>& stream, uint32_t num_sets,
                                           uint32_t assoc, const FeatureParams& params = {});

struct DatasetRow {
    StepFeatures features{};
    uint8_t label = 0;
    uint8_t flags = 0;
    uint32_t pc = 0;
};

struct Dataset {
    std::string workload;
    uint32_t num_sets = 0;
    uint32_t assoc = 0;
    std::vector<DatasetRow> rows;
};

void write_dataset(const std::string& path, const Dataset& ds);
Dataset read_dataset(const std::string& path);

}  // namespace beladynet
