"""Trace format round-trip and statistics on tiny hand-made traces."""

from pathlib import Path

import numpy as np

from beladynet.traces import read_trace, reuse_time_distance, trace_stats, write_trace


def test_round_trip(tmp_path: Path) -> None:
    addr = np.array([0, 64, 128, 0, 4096], dtype=np.uint64)
    pc = np.array([101, 102, 101, 103, 101], dtype=np.uint32)
    w = np.array([0, 1, 0, 0, 1], dtype=bool)
    path = tmp_path / "t.trc"
    write_trace(path, "tiny", addr, pc, w, num_instructions=17)

    t = read_trace(path)
    assert t.workload == "tiny"
    assert t.num_instructions == 17
    np.testing.assert_array_equal(t.addr, addr)
    np.testing.assert_array_equal(t.pc, pc)
    np.testing.assert_array_equal(t.is_write, w)


def test_reuse_time_distance() -> None:
    lines = np.array([5, 7, 5, 5, 9, 7])
    # 5: first, 7: first, 5: 2 since idx0, 5: 1 since idx2, 9: first, 7: 4 since idx1
    np.testing.assert_array_equal(reuse_time_distance(lines), [-1, -1, 2, 1, -1, 4])


def test_trace_stats(tmp_path: Path) -> None:
    addr = np.array([0, 8, 64, 0], dtype=np.uint64)  # lines 0, 0, 1, 0
    path = tmp_path / "s.trc"
    write_trace(path, "s", addr, np.ones(4, dtype=np.uint32))
    s = trace_stats(read_trace(path))
    assert s["accesses"] == 4
    assert s["footprint_kb"] == round(2 * 64 / 1024, 1)
    assert s["unique_pcs"] == 1
