// Instrumentation used by the workload kernels to emit memory-access traces.
//
// Kernels run real computations on real data, but every traced load/store records a
// *virtual* address produced by a deterministic bump allocator (VirtualArena). This makes
// traces bit-identical across machines, compilers and runs (no ASLR / malloc dependence).
//
// Each static load/store site in the kernel source is registered once with Tracer::site()
// and receives a stable PC id: pc = workload_id * 100 + site_index.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "beladynet/trace.hpp"

namespace beladynet {

// Small, portable PRNG (splitmix64). std:: distributions are implementation-defined, so we
// implement our own to keep traces identical across standard libraries.
class Rng {
public:
    explicit Rng(uint64_t seed) : state_(seed) {}

    uint64_t next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // Uniform integer in [0, n). The tiny modulo bias is irrelevant for trace generation.
    uint64_t below(uint64_t n) { return next() % n; }
    // Uniform double in [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    template <typename T>
    void shuffle(std::vector<T>& v) {
        for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(i)]);
    }

private:
    uint64_t state_;
};

// Hands out page-aligned virtual address ranges for the kernel's data structures.
class VirtualArena {
public:
    explicit VirtualArena(uint64_t base = 0x10000000ull) : next_(base) {}
    uint64_t alloc(uint64_t bytes) {
        const uint64_t addr = next_;
        next_ = (next_ + bytes + kPage - 1) / kPage * kPage + kPage;  // + one guard page
        return addr;
    }

private:
    static constexpr uint64_t kPage = 4096;
    uint64_t next_;
};

class Tracer {
public:
    Tracer(std::string workload, uint32_t workload_id, uint64_t max_records = 8'000'000)
        : workload_(std::move(workload)), pc_base_(workload_id * 100), max_records_(max_records) {}

    // Registers a static load/store site and returns its PC id.
    uint32_t site(const std::string& description) {
        const uint32_t pc = pc_base_ + static_cast<uint32_t>(sites_.size()) + 1;
        sites_[pc] = description;
        return pc;
    }

    void load(uint32_t pc, uint64_t addr) { emit(pc, addr, false); }
    void store(uint32_t pc, uint64_t addr) { emit(pc, addr, true); }
    // Accounts for non-memory instructions (arithmetic, compares, branches) so that MPKI
    // can be reported per kilo-instruction. These are rough per-loop estimates.
    void alu(uint64_t n) { instructions_ += n; }

    const std::string& workload() const { return workload_; }
    const std::vector<TraceRecord>& records() const { return records_; }
    uint64_t instructions() const { return instructions_; }
    const std::map<uint32_t, std::string>& sites() const { return sites_; }

private:
    void emit(uint32_t pc, uint64_t addr, bool is_write) {
        if (records_.size() >= max_records_)
            throw std::runtime_error("trace for " + workload_ + " exceeds record cap");
        records_.push_back({addr, pc, is_write});
        ++instructions_;  // the load/store instruction itself
    }

    std::string workload_;
    uint32_t pc_base_;
    uint64_t max_records_;
    uint64_t instructions_ = 0;
    std::vector<TraceRecord> records_;
    std::map<uint32_t, std::string> sites_;
};

// A std::vector<T> whose element accesses are traced at virtual addresses.
template <typename T>
class TracedArray {
public:
    TracedArray(Tracer& tracer, VirtualArena& arena, size_t n, const T& init = T{})
        : tracer_(&tracer), data_(n, init), base_(arena.alloc(n * sizeof(T))) {}

    T load(uint32_t pc, size_t i) const {
        tracer_->load(pc, addr(i));
        return data_[i];
    }
    void store(uint32_t pc, size_t i, const T& value) {
        tracer_->store(pc, addr(i));
        data_[i] = value;
    }
    // Traced read of one field of a struct element (offset in bytes within the element).
    const T& load_field(uint32_t pc, size_t i, size_t field_offset) const {
        tracer_->load(pc, addr(i) + field_offset);
        return data_[i];
    }

    uint64_t addr(size_t i) const { return base_ + i * sizeof(T); }
    // Untraced access, used only by setup code outside the region of interest.
    T& raw(size_t i) { return data_[i]; }
    const T& raw(size_t i) const { return data_[i]; }
    size_t size() const { return data_.size(); }

private:
    Tracer* tracer_;
    std::vector<T> data_;
    uint64_t base_;
};

}  // namespace beladynet
