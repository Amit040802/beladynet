// Dataset / model sub-commands of beladynet_sim (implemented in sim_commands.cpp).
#pragma once

#include <string>
#include <vector>

namespace beladynet {

// dump --trace T --out DATASET.bin [hierarchy flags]: Belady-labelled LLC feature dataset.
int cmd_dump(const std::vector<std::string>& args);

}  // namespace beladynet
