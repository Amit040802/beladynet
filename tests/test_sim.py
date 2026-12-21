"""Python <-> C++ simulator wrapper."""

from __future__ import annotations

from beladynet.sim import Job, run_batch, run_one, to_frame

from .conftest import requires_sim

ONE_SET_2WAY = "C:128:2:1"  # one set, two ways


@requires_sim
def test_run_one_lru_vs_belady(tiny_trace) -> None:
    # A B C A B: LRU gets 0 hits, Belady 1 hit (evicts B, whose next use is farther).
    trace = tiny_trace([0, 1, 2, 0, 1])
    lru = run_one(Job(trace=trace, levels=ONE_SET_2WAY, llc_policy="lru"))
    opt = run_one(Job(trace=trace, levels=ONE_SET_2WAY, llc_policy="belady"))
    assert lru["levels"][0]["hits"] == 0
    assert opt["levels"][0]["hits"] == 1
    assert opt["amat"] < lru["amat"]


@requires_sim
def test_batch_matches_single_runs(tiny_trace) -> None:
    trace = tiny_trace([i % 7 for i in range(200)])
    levels = "L1:128:2:1,L2:512:4:5"
    jobs = [Job(trace=trace, levels=levels, llc_policy=p) for p in ("lru", "srrip")]
    batch = run_batch(jobs, threads=2)
    singles = [run_one(Job(trace=trace, levels=j.levels, llc_policy=j.llc_policy)) for j in jobs]
    for b, s in zip(batch, singles, strict=True):
        assert b["levels"] == s["levels"]
    df = to_frame(batch)
    assert list(df["llc_policy"]) == ["lru", "srrip"]
    assert {"llc_hit_rate", "llc_mpki", "amat", "L1_hit_rate"} <= set(df.columns)
