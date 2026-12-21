// OPTgen, online features and Belady labels on hand-made sequences.
#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "beladynet/dataset.hpp"
#include "test_util.hpp"

using namespace beladynet;
using beladynet::testing::make_config;
using beladynet::testing::make_trace;

namespace {
using Events = std::vector<std::pair<uint32_t, bool>>;

Events run_optgen(uint32_t assoc, uint32_t window, const std::vector<std::pair<uint64_t, uint32_t>>& seq) {
    OptGen og(assoc, window);
    Events ev;
    for (const auto& [line, pc] : seq) og.access(line, pc, [&](uint32_t p, bool hit) { ev.emplace_back(p, hit); });
    return ev;
}

constexpr uint64_t A = 10, B = 11, C = 12;
}  // namespace

TEST(OptGen, ReuseWithFreeCapacityIsAnOptHit) {
    // 1-way set: A B A. OPT can keep A across [0,2) because nothing else needs the slot.
    const Events ev = run_optgen(1, 8, {{A, 0}, {B, 1}, {A, 0}});
    ASSERT_EQ(ev.size(), 1u);
    EXPECT_EQ(ev[0], std::make_pair(0u, true));
}

TEST(OptGen, CapacityConflictIsAnOptMiss) {
    // 1-way set: A B C B A. B's interval [1,3) fits (occupancy 0) and claims the slot;
    // A's interval [0,4) then overlaps a full quantum, so OPT would have missed on A.
    const Events ev = run_optgen(1, 8, {{A, 0}, {B, 1}, {C, 2}, {B, 1}, {A, 0}});
    ASSERT_EQ(ev.size(), 2u);
    EXPECT_EQ(ev[0], std::make_pair(1u, true));
    EXPECT_EQ(ev[1], std::make_pair(0u, false));
}

TEST(OptGen, EntriesLeavingTheWindowTrainNegatively) {
    const Events ev = run_optgen(1, 2, {{A, 5}, {B, 6}, {C, 7}});
    ASSERT_EQ(ev.size(), 1u);
    EXPECT_EQ(ev[0], std::make_pair(5u, false));  // A was never reused within 2 accesses
}

TEST(Features, StrideClasses) {
    FeatureExtractor fx(1, 4);
    const uint64_t lines[] = {100, 101, 101, 110, 200, 5000};
    const uint8_t expected[] = {1, 3, 2, 5, 6, 6};  // none, +-1, 0, <=64, >64, >64
    for (size_t i = 0; i < 6; ++i) EXPECT_EQ(fx.observe(0, lines[i], 7, false)[kStride], expected[i]) << i;
}

TEST(Features, ReuseDistanceRelativeToAssociativity) {
    FeatureExtractor fx(1, 4);  // A = 4, thresholds 1, 2, 4, 6, 8
    EXPECT_EQ(fx.observe(0, A, 1, false)[kReuse], 6);  // first touch
    EXPECT_EQ(fx.observe(0, B, 1, false)[kReuse], 6);
    EXPECT_EQ(fx.observe(0, A, 1, false)[kReuse], 2);  // distance 2 <= A/2
    EXPECT_EQ(fx.observe(0, A, 1, false)[kReuse], 1);  // distance 1 <= A/4
}

TEST(Features, PcCounterLearnsFriendlyPcs) {
    FeatureParams p;
    p.optgen_sample_every = 1;
    FeatureExtractor fx(1, 4, p);
    StepFeatures f{};
    for (int i = 0; i < 64; ++i) f = fx.observe(0, static_cast<uint64_t>(i % 3), 42, false);
    EXPECT_EQ(f[kPcCtr], 8);  // counter saturated at 7 (+1 offset)
    EXPECT_EQ(f[kPcConf], 4);
    EXPECT_EQ(f[kWrite], 1);
    EXPECT_EQ(fx.pc_counter(42), 7);
    // A streaming PC never reuses its lines and is trained towards 0.
    for (int i = 0; i < 200; ++i) fx.observe(0, 1000 + static_cast<uint64_t>(i), 43, true);
    EXPECT_EQ(fx.pc_counter(43), 0);
}

TEST(Features, AllValuesWithinDeclaredCardinality) {
    FeatureExtractor fx(16, 4);
    for (uint64_t i = 0; i < 5000; ++i) {
        const uint64_t line = (i * 2654435761ull) % 300;
        const StepFeatures f = fx.observe(static_cast<uint32_t>(line & 15), line, static_cast<uint32_t>(i % 5), i % 7 == 0);
        for (int k = 0; k < kNumFields; ++k) {
            EXPECT_GE(f[k], 1);
            EXPECT_LT(f[k], kFieldCard[k]);
        }
    }
}

TEST(FeatureWindow, OrdersOldestToNewestWithZeroPadding) {
    FeatureWindow w(3);
    StepFeatures a{}, b{};
    a.fill(1);
    b.fill(2);
    w.push(a);
    EXPECT_EQ(w.at(0)[0], 0);  // padding
    EXPECT_EQ(w.at(2)[0], 1);  // current
    w.push(b);
    EXPECT_EQ(w.at(1)[0], 1);
    EXPECT_EQ(w.at(2)[0], 2);
}

TEST(Labels, BeladyLabelsHandComputed) {
    // A B C A B in a 2-way set. MIN evicts B at C, so A's next access hits: label(A@0) = 1.
    // B@1 is evicted before reuse; the rest are never reused. Labels: 1 0 0 0 0.
    const LabelledStream ls = label_llc_stream(make_trace({0, 1, 2, 0, 1}), make_config("C:128:2:1"), {});
    EXPECT_EQ(ls.labels, (std::vector<uint8_t>{1, 0, 0, 0, 0}));
    EXPECT_EQ(ls.opt_hit, (std::vector<uint8_t>{0, 0, 0, 1, 0}));
    // A A B B A: every reuse fits, so all accesses with a future use are friendly.
    const LabelledStream l2 = label_llc_stream(make_trace({0, 0, 1, 1, 0}), make_config("C:128:2:1"), {});
    EXPECT_EQ(l2.labels, (std::vector<uint8_t>{1, 1, 1, 0, 0}));
}

TEST(Labels, LlcStreamExcludesUpperLevelHits) {
    // A A: the second access hits L1, so the LLC sees only one access.
    const LabelledStream ls = label_llc_stream(make_trace({0, 0}), make_config("L1:128:2:1,L2:256:4:5"), {});
    EXPECT_EQ(ls.stream.size(), 1u);
}

TEST(DatasetIo, RoundTrip) {
    Dataset ds;
    ds.workload = "unit";
    ds.num_sets = 4;
    ds.assoc = 2;
    DatasetRow r;
    r.features = {1, 2, 3, 4, 2, 1};
    r.label = 1;
    r.flags = 1;
    r.pc = 777;
    ds.rows = {r, r};
    const std::string path = ::testing::TempDir() + "/ds.bin";
    write_dataset(path, ds);
    const Dataset back = read_dataset(path);
    ASSERT_EQ(back.rows.size(), 2u);
    EXPECT_EQ(back.rows[1].features, r.features);
    EXPECT_EQ(back.rows[1].pc, 777u);
    EXPECT_EQ(back.workload, "unit");
    EXPECT_EQ(back.assoc, 2u);
}
