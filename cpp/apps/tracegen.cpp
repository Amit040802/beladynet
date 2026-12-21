// beladynet_tracegen: runs the instrumented workload kernels and writes their traces.
//
//   beladynet_tracegen --out data/traces                 # all workloads
//   beladynet_tracegen --out data/traces --workload bfs  # one workload
//   beladynet_tracegen --out tests/tmp --small           # tiny sizes for tests / CI
//   beladynet_tracegen --list
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "workloads.hpp"

using namespace beladynet;

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out;
}

void write_meta(const std::string& path, const WorkloadSpec& spec, const GeneratedTrace& g,
                bool small) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"workload\": \"" << spec.name << "\",\n";
    out << "  \"id\": " << spec.id << ",\n";
    out << "  \"description\": \"" << json_escape(spec.description) << "\",\n";
    out << "  \"scale\": \"" << (small ? "small" : "default") << "\",\n";
    out << "  \"num_records\": " << g.tracer.records().size() << ",\n";
    out << "  \"num_instructions\": " << g.tracer.instructions() << ",\n";
    out << "  \"params\": {";
    for (size_t i = 0; i < g.params.size(); ++i)
        out << (i ? ", " : "") << "\"" << g.params[i].first << "\": " << g.params[i].second;
    out << "},\n  \"sites\": {";
    bool first = true;
    for (const auto& [pc, desc] : g.tracer.sites()) {
        out << (first ? "\n" : ",\n") << "    \"" << pc << "\": \"" << json_escape(desc) << "\"";
        first = false;
    }
    out << "\n  }\n}\n";
}

int usage() {
    std::cerr << "usage: beladynet_tracegen --out DIR [--workload NAME|all] [--small] [--list]\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir, which = "all";
    bool small = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--workload" && i + 1 < argc) which = argv[++i];
        else if (a == "--small") small = true;
        else if (a == "--list") {
            for (const auto& s : workload_specs()) std::cout << s.name << "\t" << s.description << "\n";
            return 0;
        } else return usage();
    }
    if (out_dir.empty()) return usage();

    try {
        std::filesystem::create_directories(out_dir);
        for (const WorkloadSpec& spec : workload_specs()) {
            if (which != "all" && which != spec.name) continue;
            GeneratedTrace g = generate_workload(spec.name, small);
            const std::string base = out_dir + "/" + spec.name;
            TraceHeader header{g.tracer.records().size(), g.tracer.instructions(), spec.name};
            write_trace(base + ".trc", header, g.tracer.records());
            write_meta(base + ".meta.json", spec, g, small);
            std::printf("%-14s %9zu accesses  %10llu instructions  -> %s.trc\n", spec.name.c_str(),
                        g.tracer.records().size(),
                        static_cast<unsigned long long>(g.tracer.instructions()), base.c_str());
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
