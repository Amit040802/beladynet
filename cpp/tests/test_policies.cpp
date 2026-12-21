// Policy properties: Belady optimality, determinism, oracle correctness.
#include <gtest/gtest.h>

#include "beladynet/trace.hpp"
#include "test_util.hpp"

using namespace beladynet;
using beladynet::testing::llc_hits;
using beladynet::testing::make_config;
using beladynet::testing::make_trace;

namespace {

std::vector<uint64_t> random_lines(uint64_t seed, size_t n, uint64_t universe) {
    std::vector<uint64_t> v;
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        // Skewed: half of the accesses go to a small hot region.
        const uint64_t r = s >> 33;
        v.push_back((r & 1) ? (r >> 1) % 8 : (r >> 1) % universe);
    }
    return v;
}

}  // namespace

TEST(Belady, NextUseComputation) {
    std::vector<AccessInfo> s(5);
    const uint64_t lines[] = {7, 3, 7, 7, 3};
    for (size_t i = 0; i < 5; ++i) s[i].line = lines[i];
    const auto next = compute_next_use(s);
    EXPECT_EQ(next[0], 2u);
    EXPECT_EQ(next[1], 4u);
    EXPECT_EQ(next[2], 3u);
    EXPECT_EQ(next[3], kNever);
    EXPECT_EQ(next[4], kNever);
}

TEST(Belady, NeverWorseThanAnyPolicyOnRandomTraces) {
    // 4 sets x 4 ways; 60 random skewed traces. Belady's MIN is optimal among demand-fetch
    // policies that never bypass, so it must have at least as many hits as all others.
    const auto cfg_for = [](const std::string& p) { return make_config("C:1K:4:1", p); };
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        const auto trace = make_trace(random_lines(seed, 600, 64));
        const uint64_t opt = llc_hits(simulate(trace, cfg_for("belady"), {}));
        for (const std::string p : {"lru", "srrip", "random"})
            EXPECT_GE(opt, llc_hits(simulate(trace, cfg_for(p), {}))) << "seed " << seed << " " << p;
    }
}

TEST(Belady, ExactAtLlcOfMultiLevelHierarchy) {
    // In a non-inclusive hierarchy the LLC policy must not change what happens above it,
    // and Belady at the LLC must beat LRU at the LLC.
    const auto trace = make_trace(random_lines(42, 5000, 600));
    const auto levels = "L1:512:2:1,L2:2K:4:4,L3:8K:8:10";
    const SimResult lru = simulate(trace, make_config(levels, "lru"), {});
    const SimResult opt = simulate(trace, make_config(levels, "belady"), {});
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(lru.levels[i].stats.hits, opt.levels[i].stats.hits);
        EXPECT_EQ(lru.levels[i].stats.misses, opt.levels[i].stats.misses);
    }
    EXPECT_EQ(lru.levels[2].stats.accesses, opt.levels[2].stats.accesses);
    EXPECT_GE(opt.levels[2].stats.hits, lru.levels[2].stats.hits);
    EXPECT_LE(opt.amat, lru.amat);
}

TEST(Belady, WorksAtEveryLevelSimultaneously) {
    const auto trace = make_trace(random_lines(7, 3000, 300));
    HierarchyConfig cfg = make_config("L1:512:2:1:belady,L2:2K:4:4:belady");
    const SimResult r = simulate(trace, cfg, {});
    const SimResult lru = simulate(trace, make_config("L1:512:2:1,L2:2K:4:4"), {});
    // MIN is optimal for the level it controls (L1 sees the whole trace).
    EXPECT_GE(r.levels[0].stats.hits, lru.levels[0].stats.hits);
    EXPECT_EQ(r.levels[0].stats.accesses, lru.levels[0].stats.accesses);
}

TEST(RandomPolicy, DeterministicForAFixedSeed) {
    const auto trace = make_trace(random_lines(3, 2000, 100));
    const auto cfg = make_config("C:1K:4:1", "random");
    EXPECT_EQ(llc_hits(simulate(trace, cfg, {})), llc_hits(simulate(trace, cfg, {})));
    PolicyOptions other;
    other.seed = 999;
    // A different seed generally gives a different (but still valid) result.
    const uint64_t a = llc_hits(simulate(trace, cfg, {}));
    const uint64_t b = llc_hits(simulate(trace, cfg, other));
    EXPECT_LE(a, trace.records.size());
    EXPECT_LE(b, trace.records.size());
}

TEST(TraceIo, RoundTrip) {
    const auto trace = make_trace({1, 2, 3, 1000000}, 42, {false, true, false, true});
    const std::string path = ::testing::TempDir() + "/roundtrip.trc";
    write_trace(path, trace.header, trace.records);
    const Trace back = read_trace(path);
    ASSERT_EQ(back.records.size(), 4u);
    EXPECT_EQ(back.header.workload, "unit");
    EXPECT_EQ(back.records[3].addr, 1000000u * 64);
    EXPECT_EQ(back.records[1].pc, 42u);
    EXPECT_TRUE(back.records[1].is_write);
    EXPECT_FALSE(back.records[2].is_write);
    const Trace head = read_trace(path, 2);
    EXPECT_EQ(head.records.size(), 2u);
}
