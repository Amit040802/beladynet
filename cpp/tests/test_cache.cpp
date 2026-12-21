// Cache level / hierarchy mechanics with hand-computed expected values.
#include <gtest/gtest.h>

#include "test_util.hpp"

using namespace beladynet;
using beladynet::testing::make_config;
using beladynet::testing::make_trace;

namespace {
// One set, two ways, 64-byte lines => 128-byte cache.
constexpr const char* kOneSet2Way = "C:128:2:1";
constexpr uint64_t A = 0, B = 1, C = 2, D = 3, E = 4, F = 5;
}  // namespace

TEST(Config, ParsesLevelSpec) {
    const auto levels = parse_levels("L1:16K:4:4,L2:1M:16:30:srrip");
    ASSERT_EQ(levels.size(), 2u);
    EXPECT_EQ(levels[0].size_bytes, 16u * 1024);
    EXPECT_EQ(levels[0].assoc, 4u);
    EXPECT_EQ(levels[0].policy, "lru");
    EXPECT_EQ(levels[1].size_bytes, 1024u * 1024);
    EXPECT_EQ(levels[1].policy, "srrip");
    EXPECT_EQ(format_levels(levels), "L1:16K:4:4:lru,L2:1M:16:30:srrip");
}

TEST(Config, RejectsNonPowerOfTwoSets) {
    HierarchyConfig cfg;
    cfg.levels = parse_levels("L1:192:1:1");  // 3 sets
    EXPECT_THROW(validate(cfg), std::invalid_argument);
    EXPECT_THROW(parse_levels("L1:16K:4"), std::invalid_argument);
}

TEST(Cache, SetIndexUsesLowLineBits) {
    LevelConfig c{"L1", 4 * 64 * 2, 2, 1, "lru"};  // 4 sets x 2 ways
    CacheLevel level(c, 64, make_policy("lru", {}));
    EXPECT_EQ(level.num_sets(), 4u);
    EXPECT_EQ(level.set_of(0), 0u);
    EXPECT_EQ(level.set_of(5), 1u);
    EXPECT_EQ(level.set_of(7), 3u);
}

TEST(Cache, LruTwoWayHandComputed) {
    // A miss, B miss, A hit, C miss (evicts B, the LRU line), B miss (evicts A).
    const SimResult r = simulate(make_trace({A, B, A, C, B}), make_config(kOneSet2Way), {});
    EXPECT_EQ(r.levels[0].stats.hits, 1u);
    EXPECT_EQ(r.levels[0].stats.misses, 4u);
    EXPECT_EQ(r.levels[0].stats.evictions, 2u);
}

TEST(Cache, LruVersusBeladyKnownDifference) {
    // Sequence A B C A B in a 2-way set.
    //  LRU:    A,B miss; C evicts A; A evicts B; B evicts C  -> 0 hits.
    //  Belady: on C, next uses are A@3, B@4 -> evict B; A hits; B misses -> 1 hit.
    const auto trace = make_trace({A, B, C, A, B});
    EXPECT_EQ(simulate(trace, make_config(kOneSet2Way, "lru"), {}).levels[0].stats.hits, 0u);
    EXPECT_EQ(simulate(trace, make_config(kOneSet2Way, "belady"), {}).levels[0].stats.hits, 1u);
}

TEST(Cache, SrripResistsScans) {
    // Hot lines A,B are re-referenced (RRPV -> 0), then a scan C D E F, then A,B again.
    // 4-way LRU loses A,B to the scan; SRRIP evicts the scan lines (inserted at RRPV=2) instead.
    const auto trace = make_trace({A, B, A, B, C, D, E, F, A, B});
    const auto cfg = "C:256:4:1";
    EXPECT_EQ(simulate(trace, make_config(cfg, "lru"), {}).levels[0].stats.hits, 2u);
    EXPECT_EQ(simulate(trace, make_config(cfg, "srrip"), {}).levels[0].stats.hits, 4u);
}

TEST(Hierarchy, AmatHandComputed) {
    // L1 (4 cycles) + L2 (12 cycles) + DRAM (200). First access misses everywhere: 216
    // cycles; second hits L1: 4 cycles. AMAT = (216 + 4) / 2 = 110.
    HierarchyConfig cfg = make_config("L1:128:2:4,L2:256:4:12");
    cfg.memory_latency = 200;
    const SimResult r = simulate(make_trace({A, A}), cfg, {});
    EXPECT_EQ(r.total_cycles, 220u);
    EXPECT_DOUBLE_EQ(r.amat, 110.0);
    EXPECT_EQ(r.levels[1].stats.accesses, 1u);  // L2 only sees the L1 miss
}

TEST(Hierarchy, InclusiveBackInvalidation) {
    // L1 and L2 both 1 set x 2 ways. A, B, A(L1 hit, invisible to L2), C:
    //   L1 evicts B (A was touched more recently); L2 evicts A (its LRU line).
    // Inclusive: A is back-invalidated from L1, so the final A misses in L1.
    const auto trace = make_trace({A, B, A, C, A});
    const auto levels = "L1:128:2:1,L2:128:2:1";
    const SimResult nine = simulate(trace, make_config(levels, "", false), {});
    const SimResult incl = simulate(trace, make_config(levels, "", true), {});
    EXPECT_EQ(nine.levels[0].stats.hits, 2u);
    EXPECT_EQ(incl.levels[0].stats.hits, 1u);
    EXPECT_EQ(incl.levels[0].stats.invalidations, 1u);
}

TEST(Hierarchy, DirtyEvictionIsWrittenBack) {
    // 1-way L1: store A then load B evicts dirty A. L2 holds A (non-inclusive fills both
    // levels), so the dirty data lands in L2 and nothing goes to DRAM yet.
    const auto trace = make_trace({A, B}, 1, {true, false});
    const SimResult r = simulate(trace, make_config("L1:64:1:1,L2:256:4:1"), {});
    EXPECT_EQ(r.levels[0].stats.writebacks, 1u);
    EXPECT_EQ(r.memory_writes, 0u);
}

TEST(Hierarchy, MpkiAndStreamIndices) {
    // Six distinct lines into a 2-line cache: every access misses.
    const auto trace = make_trace({A, B, C, D, E, F});
    const SimResult r = simulate(trace, make_config(kOneSet2Way), {});
    EXPECT_EQ(r.levels[0].stats.misses, 6u);
    EXPECT_EQ(r.instructions, 6u);
}
