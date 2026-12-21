#include "beladynet/cache.hpp"

#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace beladynet {
namespace {

bool is_pow2(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

uint32_t log2_u64(uint64_t x) {
    uint32_t r = 0;
    while (x >>= 1) ++r;
    return r;
}

uint64_t parse_size(const std::string& s) {
    if (s.empty()) throw std::invalid_argument("empty size");
    uint64_t mult = 1;
    std::string digits = s;
    const char suffix = s.back();
    if (suffix == 'K' || suffix == 'k') mult = 1024, digits.pop_back();
    else if (suffix == 'M' || suffix == 'm') mult = 1024 * 1024, digits.pop_back();
    return std::stoull(digits) * mult;
}

std::string format_size(uint64_t bytes) {
    if (bytes % (1024 * 1024) == 0) return std::to_string(bytes / (1024 * 1024)) + "M";
    if (bytes % 1024 == 0) return std::to_string(bytes / 1024) + "K";
    return std::to_string(bytes);
}

}  // namespace

// ---------------------------------------------------------------------------------------
// CacheLevel
// ---------------------------------------------------------------------------------------

CacheLevel::CacheLevel(LevelConfig cfg, uint32_t line_size, std::unique_ptr<ReplacementPolicy> policy)
    : cfg_(std::move(cfg)), policy_(std::move(policy)) {
    ways_ = cfg_.assoc;
    num_sets_ = static_cast<uint32_t>(cfg_.size_bytes / (static_cast<uint64_t>(line_size) * ways_));
    lines_.resize(static_cast<size_t>(num_sets_) * ways_);
    policy_->init(num_sets_, ways_);
}

int CacheLevel::find_way(uint32_t set, uint64_t line) const {
    const CacheLine* s = &lines_[static_cast<size_t>(set) * ways_];
    for (uint32_t w = 0; w < ways_; ++w)
        if (s[w].valid && s[w].line == line) return static_cast<int>(w);
    return -1;
}

bool CacheLevel::contains(uint64_t line) const { return find_way(set_of(line), line) >= 0; }

CacheLevel::Result CacheLevel::access(uint64_t line, uint32_t pc, bool is_write, bool set_dirty) {
    AccessInfo info;
    info.line = line;
    info.pc = pc;
    info.is_write = is_write;
    info.index = stats_.accesses;
    if (!next_use_.empty()) info.next_use = next_use_.at(info.index);
    if (recording_) recorded_.push_back(info);
    ++stats_.accesses;

    const uint32_t set = set_of(line);
    CacheLine* s = &lines_[static_cast<size_t>(set) * ways_];
    policy_->on_access(set, info);

    Result res;
    const int way = find_way(set, line);
    if (way >= 0) {
        ++stats_.hits;
        res.hit = true;
        if (set_dirty) s[way].dirty = true;
        policy_->on_hit(set, static_cast<uint32_t>(way), info);
    } else {
        ++stats_.misses;
        // Prefer an invalid way; otherwise ask the policy for a victim.
        int target = -1;
        for (uint32_t w = 0; w < ways_; ++w) {
            if (!s[w].valid) {
                target = static_cast<int>(w);
                break;
            }
        }
        if (target < 0) {
            target = static_cast<int>(policy_->victim(set, info));
            if (target < 0 || static_cast<uint32_t>(target) >= ways_)
                throw std::logic_error(policy_->name() + " returned an invalid victim way");
            res.evicted = true;
            res.victim = s[target];
            ++stats_.evictions;
            if (s[target].dirty) ++stats_.writebacks;
            policy_->on_evict(set, static_cast<uint32_t>(target));
        }
        s[target] = CacheLine{true, set_dirty, line};
        policy_->on_fill(set, static_cast<uint32_t>(target), info);
    }
    if (observer_) observer_(info, res.hit);
    return res;
}

bool CacheLevel::invalidate(uint64_t line, bool* was_dirty) {
    const uint32_t set = set_of(line);
    const int way = find_way(set, line);
    if (way < 0) return false;
    CacheLine& l = lines_[static_cast<size_t>(set) * ways_ + way];
    if (was_dirty) *was_dirty = l.dirty;
    l = CacheLine{};
    ++stats_.invalidations;
    policy_->on_evict(set, static_cast<uint32_t>(way));
    return true;
}

bool CacheLevel::mark_dirty(uint64_t line) {
    const uint32_t set = set_of(line);
    const int way = find_way(set, line);
    if (way < 0) return false;
    lines_[static_cast<size_t>(set) * ways_ + way].dirty = true;
    return true;
}

// ---------------------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------------------

std::vector<LevelConfig> parse_levels(const std::string& spec) {
    std::vector<LevelConfig> levels;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::vector<std::string> parts;
        std::stringstream is(item);
        std::string p;
        while (std::getline(is, p, ':')) parts.push_back(p);
        if (parts.size() < 4 || parts.size() > 5)
            throw std::invalid_argument("bad level spec '" + item + "' (want name:size:assoc:latency[:policy])");
        LevelConfig c;
        c.name = parts[0];
        c.size_bytes = parse_size(parts[1]);
        c.assoc = static_cast<uint32_t>(std::stoul(parts[2]));
        c.latency = static_cast<uint32_t>(std::stoul(parts[3]));
        if (parts.size() == 5) c.policy = parts[4];
        levels.push_back(c);
    }
    if (levels.empty()) throw std::invalid_argument("no cache levels given");
    return levels;
}

std::string format_levels(const std::vector<LevelConfig>& levels) {
    std::string out;
    for (size_t i = 0; i < levels.size(); ++i) {
        const LevelConfig& c = levels[i];
        out += (i ? "," : "") + c.name + ":" + format_size(c.size_bytes) + ":" +
               std::to_string(c.assoc) + ":" + std::to_string(c.latency) + ":" + c.policy;
    }
    return out;
}

void validate(const HierarchyConfig& cfg) {
    if (!is_pow2(cfg.line_size)) throw std::invalid_argument("line size must be a power of two");
    for (const LevelConfig& c : cfg.levels) {
        if (c.assoc == 0) throw std::invalid_argument(c.name + ": associativity must be > 0");
        const uint64_t set_bytes = static_cast<uint64_t>(cfg.line_size) * c.assoc;
        if (c.size_bytes < set_bytes || c.size_bytes % set_bytes != 0)
            throw std::invalid_argument(c.name + ": size must be a multiple of line*assoc");
        if (!is_pow2(c.size_bytes / set_bytes))
            throw std::invalid_argument(c.name + ": number of sets must be a power of two");
    }
}

// ---------------------------------------------------------------------------------------
// Hierarchy
// ---------------------------------------------------------------------------------------

Hierarchy::Hierarchy(const HierarchyConfig& cfg, const PolicyFactory& factory) : cfg_(cfg) {
    validate(cfg_);
    line_shift_ = log2_u64(cfg_.line_size);
    for (size_t i = 0; i < cfg_.levels.size(); ++i)
        levels_.push_back(std::make_unique<CacheLevel>(cfg_.levels[i], cfg_.line_size,
                                                       factory(cfg_.levels[i], i)));
}

void Hierarchy::write_back(size_t from_level, uint64_t line) {
    // Dirty data moves to the next level that holds the line; otherwise to DRAM.
    for (size_t j = from_level + 1; j < levels_.size(); ++j)
        if (levels_[j]->mark_dirty(line)) return;
    ++memory_writes_;
}

uint64_t Hierarchy::access(uint64_t addr, uint32_t pc, bool is_write) {
    const uint64_t line = addr >> line_shift_;
    uint64_t cycles = 0;
    bool hit = false;
    for (size_t i = 0; i < levels_.size() && !hit; ++i) {
        cycles += levels_[i]->config().latency;
        // Only L1 holds the CPU's store data; lower levels receive a read-for-ownership.
        const CacheLevel::Result r = levels_[i]->access(line, pc, is_write, is_write && i == 0);
        hit = r.hit;
        if (r.evicted) {
            if (r.victim.dirty) write_back(i, r.victim.line);
            if (cfg_.inclusive) {
                for (size_t up = 0; up < i; ++up) {
                    bool dirty = false;
                    if (levels_[up]->invalidate(r.victim.line, &dirty) && dirty) ++memory_writes_;
                }
            }
        }
    }
    if (!hit) cycles += cfg_.memory_latency;
    ++accesses_;
    total_cycles_ += cycles;
    return cycles;
}

void Hierarchy::run(const std::vector<TraceRecord>& records) {
    for (const TraceRecord& r : records) access(r.addr, r.pc, r.is_write);
}

std::vector<uint64_t> compute_next_use(const std::vector<AccessInfo>& stream) {
    std::vector<uint64_t> next(stream.size(), kNever);
    std::unordered_map<uint64_t, uint64_t> seen;
    seen.reserve(stream.size() / 4 + 16);
    for (size_t i = stream.size(); i-- > 0;) {
        auto it = seen.find(stream[i].line);
        if (it != seen.end()) {
            next[i] = it->second;
            it->second = i;
        } else {
            seen.emplace(stream[i].line, i);
        }
    }
    return next;
}

}  // namespace beladynet
