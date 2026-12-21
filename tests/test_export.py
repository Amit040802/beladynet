"""Export -> C++ import round trip: the C++ engines must reproduce the Python logits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from beladynet.dataset import dump, make_windows, read_dataset
from beladynet.export import (
    cpp_logits,
    export_lstm,
    export_mlp,
    export_mlp_int8,
    export_perceptron,
    parity,
)
from beladynet.models import build
from beladynet.quantize import quantize_mlp, quantize_perceptron
from beladynet.train import predict_logits

from .conftest import requires_sim

CARDS = [9, 5, 7, 7, 5, 3]


@pytest.fixture
def tiny_dataset(tiny_trace, tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    lines = (rng.integers(0, 60, size=4000) + (np.arange(4000) // 500) * 13).tolist()
    pcs = rng.integers(1, 9, size=4000).tolist()
    trace = tiny_trace(lines, pcs=pcs)
    return dump("tiny", out=tmp_path / "tiny.bin", trace=trace, levels="LLC:1K:4:10")


def _randomised(kind: str) -> torch.nn.Module:
    torch.manual_seed(7)
    model = build(kind, CARDS)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    return model


def _torch_fn(model):
    return lambda w: predict_logits(model, w, np.zeros(len(w), dtype=np.uint32))


@requires_sim
@pytest.mark.parametrize("kind,export", [("mlp", export_mlp), ("lstm", export_lstm)])
def test_float_models_round_trip(kind, export, tiny_dataset: Path, tmp_path: Path) -> None:
    model = _randomised(kind)
    p = parity(export(model, tmp_path / f"{kind}.txt"), _torch_fn(model), tiny_dataset)
    assert p["rows"] > 1000
    assert p["max_abs_diff"] < 1e-4
    assert p["decision_agreement"] > 0.999


@requires_sim
def test_int8_mlp_is_bit_exact(tiny_dataset: Path, tmp_path: Path) -> None:
    model = _randomised("mlp")
    windows = make_windows(read_dataset(tiny_dataset).features)
    q = quantize_mlp(model, windows[:500])
    p = parity(export_mlp_int8(q, tmp_path / "q.txt"), q.logits, tiny_dataset)
    assert p["max_abs_diff"] == 0.0


@requires_sim
@pytest.mark.parametrize("bits", [8, 4])
def test_perceptron_is_bit_exact(bits: int, tiny_dataset: Path, tmp_path: Path) -> None:
    q = quantize_perceptron(_randomised("perceptron"), bits)
    p = parity(export_perceptron(q, tmp_path / "p.txt"), q.logits, tiny_dataset)
    assert p["max_abs_diff"] == 0.0


@requires_sim
def test_cpp_rejects_mismatched_schema(tiny_dataset: Path, tmp_path: Path) -> None:
    path = export_mlp(_randomised("mlp"), tmp_path / "m.txt")
    text = path.read_text().replace("beladynet-features-v1", "beladynet-features-v0")
    path.write_text(text)
    with pytest.raises(Exception):  # noqa: B017 - C++ exits non-zero, any error type is fine
        cpp_logits(path, tiny_dataset)
