#include "sim_commands.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "beladynet/dataset.hpp"
#include "beladynet/simulator.hpp"

namespace beladynet {

int cmd_dump(const std::vector<std::string>& args) {
    std::string out_path;
    const SimJob job = parse_job_args(args, &out_path);
    if (out_path.empty()) throw std::invalid_argument("dump needs --out");
    const Trace trace = read_trace(job.trace_path, job.max_records);

    const LabelledStream ls = label_llc_stream(trace, job.hierarchy, job.policy_opts);
    const std::vector<StepFeatures> feats = extract_features(ls.stream, ls.num_sets, ls.assoc);

    Dataset ds;
    ds.workload = trace.header.workload;
    ds.num_sets = ls.num_sets;
    ds.assoc = ls.assoc;
    ds.rows.resize(ls.stream.size());
    uint64_t friendly = 0, opt_hits = 0;
    for (size_t i = 0; i < ls.stream.size(); ++i) {
        ds.rows[i] = DatasetRow{feats[i], ls.labels[i], ls.opt_hit[i], ls.stream[i].pc};
        friendly += ls.labels[i];
        opt_hits += ls.opt_hit[i];
    }
    write_dataset(out_path, ds);
    const double n = ls.stream.empty() ? 1.0 : static_cast<double>(ls.stream.size());
    std::printf("%-14s %8zu LLC accesses  friendly=%.3f  belady_hit_rate=%.3f  -> %s\n",
                ds.workload.c_str(), ls.stream.size(), friendly / n, opt_hits / n, out_path.c_str());
    return 0;
}

}  // namespace beladynet
