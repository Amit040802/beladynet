// Memory-access trace format shared by the trace generator, the simulator and Python.
//
// File layout (little-endian):
//   TraceHeader (64 bytes)
//   num_records x TraceRecord (12 bytes each, packed: uint64 addr, uint32 pcw)
//
// `pcw` packs the program-counter id and the access type: pcw = (pc << 1) | is_write.
// Python reads the same file with numpy dtype [("addr", "<u8"), ("pcw", "<u4")].
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace beladynet {

inline constexpr char kTraceMagic[8] = {'B', 'L', 'D', 'N', 'T', 'R', 'C', '1'};
inline constexpr uint32_t kTraceVersion = 1;
inline constexpr uint32_t kTraceRecordSize = 12;

struct TraceRecord {
    uint64_t addr = 0;  // byte address (virtual)
    uint32_t pc = 0;    // stable id of the static load/store site
    bool is_write = false;
};

struct TraceHeader {
    uint64_t num_records = 0;
    uint64_t num_instructions = 0;  // estimated dynamic instruction count (for MPKI)
    std::string workload;           // up to 31 characters
};

struct Trace {
    TraceHeader header;
    std::vector<TraceRecord> records;
};

// Writes a complete trace file. Throws std::runtime_error on I/O failure.
void write_trace(const std::string& path, const TraceHeader& header,
                 const std::vector<TraceRecord>& records);

// Reads a complete trace file. If max_records > 0 only the first max_records are loaded
// (instructions are scaled proportionally). Throws std::runtime_error on bad files.
Trace read_trace(const std::string& path, uint64_t max_records = 0);

}  // namespace beladynet
