"""Experiment configuration (workloads, train/val/test split, default hierarchy, seed)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import paths


@dataclass(frozen=True)
class Hierarchy:
    levels: str
    line_size: int = 64
    memory_latency: int = 200
    inclusive: bool = False


@dataclass(frozen=True)
class Experiment:
    seed: int
    hierarchy: Hierarchy
    workloads: tuple[str, ...]
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    baseline_policies: tuple[str, ...]

    def split_of(self, workload: str) -> str:
        for name in ("train", "val", "test"):
            if workload in getattr(self, name):
                return name
        raise KeyError(workload)


@lru_cache(maxsize=4)
def load(path: Path | None = None) -> Experiment:
    raw = json.loads((path or paths.CONFIGS / "experiment.json").read_text())
    split = raw["split"]
    exp = Experiment(
        seed=int(raw["seed"]),
        hierarchy=Hierarchy(**raw["hierarchy"]),
        workloads=tuple(raw["workloads"]),
        train=tuple(split["train"]),
        val=tuple(split["val"]),
        test=tuple(split["test"]),
        baseline_policies=tuple(raw["baseline_policies"]),
    )
    # Hold-out by workload: no workload may appear in two splits.
    seen = [*exp.train, *exp.val, *exp.test]
    if len(seen) != len(set(seen)) or set(seen) != set(exp.workloads):
        raise ValueError("train/val/test must partition the workload list")
    return exp


def seed_everything(seed: int) -> None:
    """Fixes every random number generator we use (Python, NumPy, PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - also seed the legacy global RNG
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover - torch is a hard dependency elsewhere
        pass


def trace_path(workload: str) -> Path:
    return paths.TRACES / f"{workload}.trc"
