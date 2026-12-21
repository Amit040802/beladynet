#include "beladynet/trace.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace beladynet {
namespace {

constexpr size_t kHeaderSize = 64;

template <typename T>
void put(std::vector<char>& buf, size_t offset, T value) {
    std::memcpy(buf.data() + offset, &value, sizeof(T));
}

template <typename T>
T get(const char* buf, size_t offset) {
    T value;
    std::memcpy(&value, buf + offset, sizeof(T));
    return value;
}

}  // namespace

void write_trace(const std::string& path, const TraceHeader& header,
                 const std::vector<TraceRecord>& records) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open trace for writing: " + path);

    std::vector<char> head(kHeaderSize, 0);
    std::memcpy(head.data(), kTraceMagic, 8);
    put<uint32_t>(head, 8, kTraceVersion);
    put<uint32_t>(head, 12, kTraceRecordSize);
    put<uint64_t>(head, 16, static_cast<uint64_t>(records.size()));
    put<uint64_t>(head, 24, header.num_instructions);
    const size_t name_len = std::min<size_t>(header.workload.size(), 31);
    std::memcpy(head.data() + 32, header.workload.data(), name_len);
    out.write(head.data(), kHeaderSize);

    // Records are written in chunks to keep memory use flat.
    constexpr size_t kChunk = 1 << 16;
    std::vector<char> buf(kChunk * kTraceRecordSize);
    for (size_t start = 0; start < records.size(); start += kChunk) {
        const size_t n = std::min(kChunk, records.size() - start);
        for (size_t i = 0; i < n; ++i) {
            const TraceRecord& r = records[start + i];
            const uint32_t pcw = (r.pc << 1) | (r.is_write ? 1u : 0u);
            put<uint64_t>(buf, i * kTraceRecordSize, r.addr);
            put<uint32_t>(buf, i * kTraceRecordSize + 8, pcw);
        }
        out.write(buf.data(), static_cast<std::streamsize>(n * kTraceRecordSize));
    }
    if (!out) throw std::runtime_error("write failed: " + path);
}

Trace read_trace(const std::string& path, uint64_t max_records) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open trace: " + path);

    char head[kHeaderSize];
    in.read(head, kHeaderSize);
    if (!in || std::memcmp(head, kTraceMagic, 8) != 0)
        throw std::runtime_error("not a BeladyNet trace (bad magic): " + path);
    if (get<uint32_t>(head, 8) != kTraceVersion || get<uint32_t>(head, 12) != kTraceRecordSize)
        throw std::runtime_error("unsupported trace version: " + path);

    Trace trace;
    trace.header.num_records = get<uint64_t>(head, 16);
    trace.header.num_instructions = get<uint64_t>(head, 24);
    trace.header.workload = std::string(head + 32, strnlen(head + 32, 32));

    uint64_t n = trace.header.num_records;
    if (max_records > 0 && max_records < n) {
        // Keep MPKI meaningful for truncated traces by scaling instructions.
        trace.header.num_instructions =
            static_cast<uint64_t>(static_cast<double>(trace.header.num_instructions) *
                                  static_cast<double>(max_records) / static_cast<double>(n));
        n = max_records;
        trace.header.num_records = n;
    }

    std::vector<char> buf(n * kTraceRecordSize);
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (!in) throw std::runtime_error("truncated trace: " + path);

    trace.records.resize(n);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t pcw = get<uint32_t>(buf.data(), i * kTraceRecordSize + 8);
        trace.records[i].addr = get<uint64_t>(buf.data(), i * kTraceRecordSize);
        trace.records[i].pc = pcw >> 1;
        trace.records[i].is_write = (pcw & 1u) != 0;
    }
    return trace;
}

}  // namespace beladynet
