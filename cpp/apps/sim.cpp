// beladynet_sim: trace-driven cache hierarchy simulator.
//
//   beladynet_sim run   --trace T [--levels L1:16K:4:4,L2:64K:8:12,L3:256K:16:40]
//                       [--llc-policy lru|random|srrip|belady|hawkeye|learned] [--model M]
//                       [--inclusive] [--line 64] [--mem-latency 200] [--max-records N] [--out F]
//   beladynet_sim batch --jobs JOBS.txt --out RESULTS.jsonl [--threads N]
//         (one job per line, same flags as `run`, plus --tag NAME)
//   beladynet_sim dump  --trace T --out DATASET.bin [hierarchy flags]   (oracle-labelled features)
//   beladynet_sim predict --model M --dataset D --out PREDS.bin         (C++ inference, parity tests)
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "beladynet/simulator.hpp"
#include "sim_commands.hpp"

using namespace beladynet;

namespace {

int cmd_run(const std::vector<std::string>& args) {
    std::string out_path;
    const SimJob job = parse_job_args(args, &out_path);
    const Trace trace = read_trace(job.trace_path, job.max_records);
    const SimResult r = simulate(trace, job.hierarchy, job.policy_opts);
    const std::string json = to_json(r, job);
    if (out_path.empty()) {
        std::cout << json << "\n";
    } else {
        std::ofstream(out_path) << json << "\n";
    }
    return 0;
}

std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> out;
    std::istringstream is(line);
    std::string tok;
    while (is >> tok) out.push_back(tok);
    return out;
}

int cmd_batch(const std::vector<std::string>& args) {
    std::string jobs_path, out_path;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--jobs" && i + 1 < args.size()) jobs_path = args[++i];
        else if (args[i] == "--out" && i + 1 < args.size()) out_path = args[++i];
        else if (args[i] == "--threads" && i + 1 < args.size()) threads = std::stoul(args[++i]);
        else throw std::invalid_argument("batch: unknown argument " + args[i]);
    }
    if (jobs_path.empty() || out_path.empty()) throw std::invalid_argument("batch needs --jobs and --out");

    std::vector<SimJob> jobs;
    std::ifstream in(jobs_path);
    for (std::string line; std::getline(in, line);) {
        const auto toks = split_ws(line);
        if (toks.empty() || toks[0][0] == '#') continue;
        jobs.push_back(parse_job_args(toks));
    }

    // Traces are loaded once and shared read-only between worker threads.
    std::mutex trace_mutex;
    std::map<std::string, std::shared_ptr<const Trace>> trace_cache;
    auto get_trace = [&](const SimJob& job) {
        const std::string key = job.trace_path + "#" + std::to_string(job.max_records);
        std::lock_guard<std::mutex> lock(trace_mutex);
        auto it = trace_cache.find(key);
        if (it == trace_cache.end())
            it = trace_cache.emplace(key, std::make_shared<const Trace>(read_trace(job.trace_path, job.max_records))).first;
        return it->second;
    };

    std::vector<std::string> results(jobs.size());
    std::vector<std::string> errors(jobs.size());
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (size_t i = next++; i < jobs.size(); i = next++) {
            try {
                const auto trace = get_trace(jobs[i]);
                results[i] = to_json(simulate(*trace, jobs[i].hierarchy, jobs[i].policy_opts), jobs[i]);
            } catch (const std::exception& e) {
                errors[i] = e.what();
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(threads, jobs.size()); ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    std::ofstream out(out_path);
    int failures = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (!errors[i].empty()) {
            std::cerr << "job " << i << " (" << jobs[i].tag << ") failed: " << errors[i] << "\n";
            ++failures;
        } else {
            out << results[i] << "\n";
        }
    }
    return failures ? 1 : 0;
}

int usage() {
    std::cerr << "usage: beladynet_sim {run|batch|dump|predict} [options]  (see source header)\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    const std::vector<std::string> args(argv + 2, argv + argc);
    try {
        if (cmd == "run") return cmd_run(args);
        if (cmd == "batch") return cmd_batch(args);
        if (cmd == "dump") return cmd_dump(args);
        if (cmd == "predict") return cmd_predict(args);
        return usage();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
