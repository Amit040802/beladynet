"""Belady-labelled LLC datasets: generation (via C++), loading, history windows and splits.

Rows are produced by ``beladynet_sim dump`` (see ``cpp/include/beladynet/dataset.hpp``); the
field schema (names and cardinalities) is read from the file header, so the C++ feature
extractor is the single source of truth.

Splits are **by workload**: whole programs are held out for validation and testing, so test
accuracy measures generalisation to unseen code rather than memorisation of PCs.
"""

from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import config, paths
from .sim import Job

MAGIC = b"BLDNDSET"
HEADER_SIZE = 128
HISTORY = 8  # steps per model input: current LLC access + 7 previous ones


@dataclass
class LlcDataset:
    workload: str
    features: np.ndarray  # (n, F) uint8 step features
    labels: np.ndarray  # (n,) uint8, 1 = Belady keeps the line until its next use
    opt_hit: np.ndarray  # (n,) bool, access hit under Belady
    pc: np.ndarray  # (n,) uint32 raw PC id (only used by the raw-PC ablation)
    schema: dict
    num_sets: int
    assoc: int

    def __len__(self) -> int:
        return len(self.labels)


def field_cards(schema: dict) -> list[int]:
    return [f["card"] for f in schema["fields"]]


def field_names(schema: dict) -> list[str]:
    return [f["name"] for f in schema["fields"]]


def read_dataset(path: str | Path) -> LlcDataset:
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"{path}: not a BeladyNet dataset")
    version, row_size, n, num_fields, sets, assoc, schema_len = struct.unpack_from(
        "<IIQIIII", raw, 8
    )
    if version != 1:
        raise ValueError(f"{path}: unsupported dataset version {version}")
    workload = raw[72:104].split(b"\0", 1)[0].decode()
    schema = json.loads(raw[HEADER_SIZE : HEADER_SIZE + schema_len])
    dtype = np.dtype([("f", "u1", (num_fields,)), ("label", "u1"), ("flags", "u1"), ("pc", "<u4")])
    assert dtype.itemsize == row_size
    rows = np.frombuffer(raw, dtype=dtype, count=n, offset=HEADER_SIZE + schema_len)
    return LlcDataset(
        workload=workload,
        features=rows["f"].copy(),
        labels=rows["label"].copy(),
        opt_hit=(rows["flags"] & 1).astype(bool),
        pc=rows["pc"].copy(),
        schema=schema,
        num_sets=sets,
        assoc=assoc,
    )


def dataset_path(workload: str) -> Path:
    return paths.DATASETS / f"{workload}.bin"


def dump(workload: str, out: Path | None = None, **job_overrides) -> Path:
    """Runs the C++ oracle labeller + feature extractor for one workload.

    ``job_overrides`` (e.g. ``trace=...``, ``levels=...``) replace the experiment defaults."""
    out = out or dataset_path(workload)
    out.parent.mkdir(parents=True, exist_ok=True)
    job = Job.default(workload, **job_overrides)
    cmd = [str(paths.executable("beladynet_sim")), "dump", *job.args(), "--out", str(out)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(proc.stdout.strip())
    return out


def dump_all() -> pd.DataFrame:
    """Generates the dataset of every workload and writes per-workload label statistics."""
    exp = config.load()
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(exp.workloads)) as pool:
        list(pool.map(dump, exp.workloads))
    rows = []
    for w in exp.workloads:
        ds = read_dataset(dataset_path(w))
        rows.append(
            {
                "workload": w,
                "split": exp.split_of(w),
                "llc_accesses": len(ds),
                "friendly_frac": round(float(ds.labels.mean()), 4),
                "belady_hit_rate": round(float(ds.opt_hit.mean()), 4),
                "unique_pcs": int(np.unique(ds.pc).size),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "dataset_stats.csv", index=False)
    print(df.to_string(index=False))
    return df


def make_windows(features: np.ndarray, k: int = HISTORY) -> np.ndarray:
    """(n, F) step features -> (n, k, F) windows [t-k+1 .. t], zero-padded at the start.

    Matches ``FeatureWindow`` in C++: index 0 is the oldest step, k-1 the current access.
    Returns a read-only strided view (no copy)."""
    n, f = features.shape
    padded = np.concatenate([np.zeros((k - 1, f), dtype=features.dtype), features])
    return np.lib.stride_tricks.sliding_window_view(padded, (k, f))[:, 0]


class WindowDataset(Dataset):
    """PyTorch dataset of (history window, label, raw pc) tensors.

    Implements ``__getitems__`` so the DataLoader fetches a whole batch with one tensor
    indexing operation instead of thousands of Python calls."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray, pcs: np.ndarray) -> None:
        self.windows = torch.from_numpy(np.ascontiguousarray(windows))
        self.labels = torch.from_numpy(labels.astype(np.float32))
        self.pcs = torch.from_numpy(pcs.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.windows[i].long(), self.labels[i], self.pcs[i]

    def __getitems__(self, idx: list[int]):
        t = torch.as_tensor(idx)
        return self.windows[t].long(), self.labels[t], self.pcs[t]


def _identity(batch):
    return batch


def loader(ds: WindowDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=_identity, generator=gen
    )


@dataclass
class SplitData:
    windows: np.ndarray  # (n, k, F) uint8
    labels: np.ndarray  # (n,) uint8
    pcs: np.ndarray  # (n,) uint32
    workload: np.ndarray  # (n,) workload name per row

    def torch_dataset(self) -> WindowDataset:
        return WindowDataset(self.windows, self.labels, self.pcs)

    def __len__(self) -> int:
        return len(self.labels)


def load_split(
    workloads: tuple[str, ...] | list[str],
    max_rows_per_workload: int | None = None,
    seed: int = 0,
    k: int = HISTORY,
) -> SplitData:
    """Loads and windows the given workloads. Windows are built on the full per-workload
    sequence *before* subsampling, so every sampled row keeps its true history."""
    rng = np.random.default_rng(seed)
    parts = []
    for w in workloads:
        ds = read_dataset(dataset_path(w))
        win = make_windows(ds.features, k)
        idx = np.arange(len(ds))
        if max_rows_per_workload and len(idx) > max_rows_per_workload:
            idx = np.sort(rng.choice(idx, size=max_rows_per_workload, replace=False))
        parts.append((win[idx], ds.labels[idx], ds.pc[idx], np.full(len(idx), w)))
    return SplitData(*(np.concatenate([p[i] for p in parts]) for i in range(4)))


def schema() -> dict:
    """Feature schema, read from any generated dataset header."""
    exp = config.load()
    return read_dataset(dataset_path(exp.workloads[0])).schema


if __name__ == "__main__":
    dump_all()
