#include "sim_commands.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "beladynet/dataset.hpp"
#include "beladynet/model.hpp"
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

int cmd_predict(const std::vector<std::string>& args) {
    std::string model_path, dataset_path, out_path;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--model" && i + 1 < args.size()) model_path = args[++i];
        else if (args[i] == "--dataset" && i + 1 < args.size()) dataset_path = args[++i];
        else if (args[i] == "--out" && i + 1 < args.size()) out_path = args[++i];
        else throw std::invalid_argument("predict: unknown argument " + args[i]);
    }
    if (model_path.empty() || dataset_path.empty() || out_path.empty())
        throw std::invalid_argument("predict needs --model, --dataset and --out");
    auto predictor = load_predictor(model_path);
    const Dataset ds = read_dataset(dataset_path);
    FeatureWindow window(predictor->history());
    std::vector<float> logits;
    logits.reserve(ds.rows.size());
    for (const DatasetRow& r : ds.rows) {
        window.push(r.features);
        logits.push_back(predictor->logit(window));
    }
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    std::printf("%s: %zu predictions with %s model -> %s\n", ds.workload.c_str(), logits.size(),
                predictor->kind().c_str(), out_path.c_str());
    return 0;
}

}  // namespace beladynet
