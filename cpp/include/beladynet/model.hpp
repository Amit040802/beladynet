// Inference of exported BeladyNet predictors inside the simulator.
//
// Model files are plain text written by beladynet/export.py:
//   BELADYNET_MODEL 1
//   feature_version <string>      (must match kFeatureVersion)
//   kind mlp | mlp_int8 | lstm | perceptron
//   history <k>
//   fields <F> <card_0> ... <card_F-1>
//   tensor <name> <ndim> <d0> ... <dn-1>
//   <values ...>
//   ...
//   end
//
// Every engine reproduces the PyTorch forward pass exactly (same layouts, same gate order,
// same integer rounding), which tests/test_export.py verifies on real datasets.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "beladynet/features.hpp"

namespace beladynet {

struct Tensor {
    std::vector<int> dims;
    std::vector<float> data;
    size_t size() const { return data.size(); }
};

struct ModelFile {
    std::string kind;
    int history = 0;
    std::vector<int> cards;
    std::map<std::string, Tensor> tensors;
    const Tensor& at(const std::string& name) const;
    bool has(const std::string& name) const { return tensors.count(name) > 0; }
};

ModelFile read_model_file(const std::string& path);

class Predictor {
public:
    virtual ~Predictor() = default;
    // Logit of "cache-friendly" for the access at the end of the window (>= 0 -> friendly).
    virtual float logit(const FeatureWindow& window) = 0;
    virtual int history() const = 0;
    virtual std::string kind() const = 0;
};

// Loads any supported model file; throws if the feature version or schema does not match.
std::unique_ptr<Predictor> load_predictor(const std::string& path);

}  // namespace beladynet
