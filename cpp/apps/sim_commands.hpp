// Dataset / model sub-commands of beladynet_sim (implemented in sim_commands.cpp).
#pragma once

#include <string>
#include <vector>

namespace beladynet {

// dump --trace T --out DATASET.bin [hierarchy flags]: Belady-labelled LLC feature dataset.
int cmd_dump(const std::vector<std::string>& args);

// predict --model M --dataset D --out PREDS.bin: C++ logits for every dataset row (float32),
// computed with the same sliding window as the Learned policy. Used for parity tests.
int cmd_predict(const std::vector<std::string>& args);

}  // namespace beladynet
