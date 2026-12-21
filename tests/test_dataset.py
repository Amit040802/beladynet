"""Datasets: windowing, splits, and Belady label correctness against a Python reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from beladynet import config
from beladynet.dataset import WindowDataset, dump, field_cards, make_windows, read_dataset

from .conftest import requires_sim

ONE_LEVEL = "LLC:1K:4:10"  # 16 lines: 4 sets x 4 ways, every access reaches this level


def test_make_windows_oldest_first_and_zero_padded() -> None:
    feats = np.arange(1, 13, dtype=np.uint8).reshape(6, 2)  # 6 steps, 2 fields
    win = make_windows(feats, k=3)
    assert win.shape == (6, 3, 2)
    np.testing.assert_array_equal(win[0], [[0, 0], [0, 0], [1, 2]])
    np.testing.assert_array_equal(win[1], [[0, 0], [1, 2], [3, 4]])
    np.testing.assert_array_equal(win[5], [[7, 8], [9, 10], [11, 12]])
    # Current access is always the last step: no future information leaks into a window.
    np.testing.assert_array_equal(win[:, -1], feats)


def test_window_dataset_batches() -> None:
    n = 10
    ds = WindowDataset(
        np.ones((n, 4, 3), np.uint8), np.arange(n) % 2, np.arange(n, dtype=np.uint32)
    )
    x, y, pcs = ds.__getitems__([1, 2, 3])
    assert x.shape == (3, 4, 3) and x.dtype.is_floating_point is False
    assert y.tolist() == [1.0, 0.0, 1.0] and pcs.shape == (3,)


def test_splits_are_disjoint_and_cover_all_workloads() -> None:
    exp = config.load()
    train, val, test = set(exp.train), set(exp.val), set(exp.test)
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(exp.workloads)


def _belady_reference(lines: list[int], num_sets: int, ways: int) -> np.ndarray:
    """Textbook MIN for one set-associative level: per access, did OPT hit?"""
    n = len(lines)
    next_use = np.full(n, np.iinfo(np.int64).max)
    last: dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        next_use[i] = last.get(lines[i], np.iinfo(np.int64).max)
        last[lines[i]] = i
    sets: list[dict[int, int]] = [{} for _ in range(num_sets)]  # line -> its next use
    hit = np.zeros(n, dtype=bool)
    for i, line in enumerate(lines):
        s = sets[line % num_sets]
        if line in s:
            hit[i] = True
        elif len(s) == ways:
            del s[max(s, key=s.get)]
        s[line] = next_use[i]
    return hit


@requires_sim
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cpp_labels_match_python_belady(tiny_trace, tmp_path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    lines = rng.integers(0, 40, size=3000).tolist()
    trace = tiny_trace(lines, name=f"rand{seed}")
    ds = read_dataset(dump("tiny", out=tmp_path / "tiny.bin", trace=trace, levels=ONE_LEVEL))
    assert len(ds) == len(lines) and (ds.num_sets, ds.assoc) == (4, 4)

    opt_hit = _belady_reference(lines, 4, 4)
    np.testing.assert_array_equal(ds.opt_hit, opt_hit)
    # label[i] = 1 iff the *next* access to the same line is an OPT hit.
    expected = np.zeros(len(lines), dtype=np.uint8)
    last: dict[int, int] = {}
    for i, line in enumerate(lines):
        if line in last:
            expected[last[line]] = opt_hit[i]
        last[line] = i
    np.testing.assert_array_equal(ds.labels, expected)
    assert ds.labels.sum() == ds.opt_hit.sum()


@requires_sim
def test_features_respect_cardinalities(tiny_trace, tmp_path: Path) -> None:
    trace = tiny_trace([(i * 7) % 50 for i in range(2000)], pcs=[1 + i % 3 for i in range(2000)])
    ds = read_dataset(dump("tiny", out=tmp_path / "tiny.bin", trace=trace, levels=ONE_LEVEL))
    cards = field_cards(ds.schema)
    assert (ds.features >= 1).all(), "0 is reserved for history padding"
    assert (ds.features < np.array(cards, dtype=np.uint8)).all()
