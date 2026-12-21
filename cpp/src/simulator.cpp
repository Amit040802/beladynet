#include "beladynet/simulator.hpp"

#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace beladynet {
namespace {

// Builds a hierarchy where Belady levels that already have an oracle get it, and Belady
// levels that do not yet (still being recorded) temporarily use LRU.
std::unique_ptr<Hierarchy> build(const HierarchyConfig& cfg, const PolicyOptions& opts,
                                 const std::vector<std::vector<uint64_t>>& next_use,
                                 const std::vector<bool>& ready) {
    auto factory = [&](const LevelConfig& c, size_t i) {
        const bool placeholder = (c.policy == "belady" && !ready[i]);
        return make_policy(placeholder ? "lru" : c.policy, opts);
    };
    auto h = std::make_unique<Hierarchy>(cfg, factory);
    for (size_t i = 0; i < cfg.levels.size(); ++i)
        if (cfg.levels[i].policy == "belady" && ready[i]) h->level(i).set_next_use(next_use[i]);
    return h;
}

// Resolves oracle next-use arrays for every Belady level from the top down.
void resolve_oracles(const Trace& trace, const HierarchyConfig& cfg, const PolicyOptions& opts,
                     size_t up_to, std::vector<std::vector<uint64_t>>& next_use,
                     std::vector<bool>& ready) {
    for (size_t i = 0; i < up_to && i < cfg.levels.size(); ++i) {
        if (cfg.levels[i].policy != "belady") continue;
        auto h = build(cfg, opts, next_use, ready);
        h->level(i).set_recording(true);
        h->run(trace.records);
        next_use[i] = compute_next_use(h->level(i).recorded());
        ready[i] = true;
    }
}

std::string json_str(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out + "\"";
}

}  // namespace

std::vector<AccessInfo> record_level_stream(const Trace& trace, const HierarchyConfig& cfg,
                                            const PolicyOptions& opts, size_t level) {
    std::vector<std::vector<uint64_t>> next_use(cfg.levels.size());
    std::vector<bool> ready(cfg.levels.size(), false);
    resolve_oracles(trace, cfg, opts, level, next_use, ready);
    auto h = build(cfg, opts, next_use, ready);
    h->level(level).set_recording(true);
    h->run(trace.records);
    return h->level(level).recorded();
}

SimResult simulate(const Trace& trace, const HierarchyConfig& cfg, const PolicyOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<uint64_t>> next_use(cfg.levels.size());
    std::vector<bool> ready(cfg.levels.size(), false);
    resolve_oracles(trace, cfg, opts, cfg.levels.size(), next_use, ready);
    auto h = build(cfg, opts, next_use, ready);
    h->run(trace.records);

    SimResult r;
    r.workload = trace.header.workload;
    for (size_t i = 0; i < h->num_levels(); ++i)
        r.levels.push_back({h->level(i).config(), h->level(i).stats()});
    r.accesses = h->accesses();
    r.instructions = trace.header.num_instructions;
    r.total_cycles = h->total_cycles();
    r.memory_writes = h->memory_writes();
    r.amat = h->amat();
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

std::string to_json(const SimResult& r, const SimJob& job) {
    std::ostringstream o;
    o << std::setprecision(10);
    const double kilo_instr = r.instructions > 0 ? r.instructions / 1000.0 : r.accesses / 1000.0;
    o << "{" << "\"tag\": " << json_str(job.tag) << ", \"trace\": " << json_str(job.trace_path)
      << ", \"workload\": " << json_str(r.workload)
      << ", \"levels_spec\": " << json_str(format_levels(job.hierarchy.levels))
      << ", \"llc_policy\": " << json_str(job.hierarchy.levels.back().policy)
      << ", \"model\": " << json_str(job.policy_opts.model_path)
      << ", \"inclusive\": " << (job.hierarchy.inclusive ? "true" : "false")
      << ", \"line_size\": " << job.hierarchy.line_size
      << ", \"memory_latency\": " << job.hierarchy.memory_latency << ", \"accesses\": " << r.accesses
      << ", \"instructions\": " << r.instructions << ", \"total_cycles\": " << r.total_cycles
      << ", \"memory_writes\": " << r.memory_writes << ", \"amat\": " << r.amat
      << ", \"sim_seconds\": " << r.seconds << ", \"levels\": [";
    for (size_t i = 0; i < r.levels.size(); ++i) {
        const LevelConfig& c = r.levels[i].config;
        const LevelStats& s = r.levels[i].stats;
        const double hit_rate = s.accesses ? static_cast<double>(s.hits) / s.accesses : 0.0;
        o << (i ? ", " : "") << "{\"name\": " << json_str(c.name) << ", \"size_bytes\": " << c.size_bytes
          << ", \"assoc\": " << c.assoc << ", \"latency\": " << c.latency
          << ", \"policy\": " << json_str(c.policy) << ", \"accesses\": " << s.accesses
          << ", \"hits\": " << s.hits << ", \"misses\": " << s.misses << ", \"hit_rate\": " << hit_rate
          << ", \"mpki\": " << s.misses / kilo_instr << ", \"evictions\": " << s.evictions
          << ", \"writebacks\": " << s.writebacks << ", \"invalidations\": " << s.invalidations << "}";
    }
    o << "]}";
    return o.str();
}

SimJob parse_job_args(const std::vector<std::string>& args, std::string* out_path) {
    SimJob job;
    std::string levels = kDefaultLevels, llc_policy;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::invalid_argument("missing value for " + a);
            return args[++i];
        };
        if (a == "--trace") job.trace_path = value();
        else if (a == "--levels") levels = value();
        else if (a == "--line") job.hierarchy.line_size = static_cast<uint32_t>(std::stoul(value()));
        else if (a == "--mem-latency") job.hierarchy.memory_latency = static_cast<uint32_t>(std::stoul(value()));
        else if (a == "--inclusive") job.hierarchy.inclusive = true;
        else if (a == "--llc-policy") llc_policy = value();
        else if (a == "--model") job.policy_opts.model_path = value();
        else if (a == "--seed") job.policy_opts.seed = std::stoull(value());
        else if (a == "--max-records") job.max_records = std::stoull(value());
        else if (a == "--tag") job.tag = value();
        else if (a == "--out" && out_path) *out_path = value();
        else throw std::invalid_argument("unknown argument: " + a);
    }
    if (job.trace_path.empty()) throw std::invalid_argument("--trace is required");
    job.hierarchy.levels = parse_levels(levels);
    if (!llc_policy.empty()) job.hierarchy.levels.back().policy = llc_policy;
    for (const LevelConfig& c : job.hierarchy.levels)
        if (!is_known_policy(c.policy)) throw std::invalid_argument("unknown policy: " + c.policy);
    validate(job.hierarchy);
    return job;
}

}  // namespace beladynet
