"""Export of trained predictors to the plain-text format read by the C++ simulator
(``cpp/include/beladynet/model.hpp``), plus a C++/Python parity check."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import TextIO

import numpy as np
from torch import nn

from . import paths
from .dataset import make_windows, read_dataset
from .models import LSTMPolicyNet, MLPPolicyNet
from .quantize import QuantizedMLP, QuantizedPerceptron

FEATURE_VERSION = "beladynet-features-v1"


def _header(f: TextIO, kind: str, history: int, cards: list[int]) -> None:
    f.write("BELADYNET_MODEL 1\n")
    f.write(f"feature_version {FEATURE_VERSION}\nkind {kind}\nhistory {history}\n")
    f.write(f"fields {len(cards)} {' '.join(map(str, cards))}\n")


def _tensor(f: TextIO, name: str, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    f.write(f"tensor {name} {arr.ndim} {' '.join(map(str, arr.shape))}\n")
    if np.issubdtype(arr.dtype, np.integer):
        f.write(" ".join(str(int(v)) for v in arr.ravel()))
    else:  # %.9g round-trips float32 exactly
        f.write(" ".join(f"{float(v):.9g}" for v in arr.astype(np.float32).ravel()))
    f.write("\n")


def _embeddings(f: TextIO, model: nn.Module) -> None:
    for i, t in enumerate(model.emb.tables):
        _tensor(f, f"emb.{i}", t.weight.detach().numpy())


def export_mlp(model: MLPPolicyNet, path: Path) -> Path:
    with open(path, "w") as f:
        _header(f, "mlp", model.history, model.cards)
        _embeddings(f, model)
        linears = [m for m in model.mlp if isinstance(m, nn.Linear)]
        for i, lin in enumerate(linears):
            _tensor(f, f"fc.{i}.weight", lin.weight.detach().numpy())
            _tensor(f, f"fc.{i}.bias", lin.bias.detach().numpy())
        f.write("end\n")
    return path


def export_lstm(model: LSTMPolicyNet, path: Path) -> Path:
    with open(path, "w") as f:
        _header(f, "lstm", model.history, model.cards)
        _embeddings(f, model)
        _tensor(f, "lstm.w_ih", model.lstm.weight_ih_l0.detach().numpy())
        _tensor(f, "lstm.w_hh", model.lstm.weight_hh_l0.detach().numpy())
        _tensor(f, "lstm.b_ih", model.lstm.bias_ih_l0.detach().numpy())
        _tensor(f, "lstm.b_hh", model.lstm.bias_hh_l0.detach().numpy())
        _tensor(f, "out.weight", model.out.weight.detach().numpy())
        _tensor(f, "out.bias", model.out.bias.detach().numpy())
        f.write("end\n")
    return path


def export_mlp_int8(q: QuantizedMLP, path: Path) -> Path:
    with open(path, "w") as f:
        _header(f, "mlp_int8", q.history, q.cards)
        for i, e in enumerate(q.emb_q):
            _tensor(f, f"emb.{i}", e.astype(np.int32))
        for i, layer in enumerate(q.layers):
            _tensor(f, f"fc.{i}.weight_q", layer.w_q.astype(np.int32))
            _tensor(f, f"fc.{i}.w_scale", layer.w_scale)
            _tensor(f, f"fc.{i}.bias", layer.bias)
            _tensor(f, f"fc.{i}.in_scale", np.array([layer.in_scale], dtype=np.float32))
        f.write("end\n")
    return path


def export_perceptron(q: QuantizedPerceptron, path: Path) -> Path:
    with open(path, "w") as f:
        _header(f, "perceptron", q.history, q.cards)
        _tensor(f, "table", q.table_q.astype(np.int32))
        _tensor(f, "bias", np.array([q.bias_q], dtype=np.int32))
        f.write("end\n")
    return path


def cpp_logits(model_file: Path, dataset: Path) -> np.ndarray:
    """Runs the C++ inference engine over every row of a dataset (``beladynet_sim predict``)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "preds.bin"
        cmd = [str(paths.executable("beladynet_sim")), "predict", "--model", str(model_file)]
        cmd += ["--dataset", str(dataset), "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return np.fromfile(out, dtype=np.float32)


def parity(model_file: Path, python_logits_fn, dataset: Path, history: int = 8) -> dict[str, float]:
    """Compares C++ and Python logits on every row of a dataset file."""
    ds = read_dataset(dataset)
    py = python_logits_fn(make_windows(ds.features, history))
    cc = cpp_logits(model_file, dataset)
    assert len(py) == len(cc)
    return {
        "rows": len(py),
        "max_abs_diff": float(np.max(np.abs(py - cc))),
        "decision_agreement": float(np.mean((py >= 0) == (cc >= 0))),
    }
