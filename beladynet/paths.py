"""Central place for repository paths and locations of the C++ executables."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
TRACES = DATA / "traces"
DATASETS = DATA / "datasets"
CHECKPOINTS = DATA / "checkpoints"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIGURES = ROOT / "docs" / "figures"


def bin_dir() -> Path:
    """Directory holding the compiled C++ tools (override with BELADYNET_BIN_DIR)."""
    return Path(os.environ.get("BELADYNET_BIN_DIR", ROOT / "build" / "bin"))


def executable(name: str) -> Path:
    """Path of a C++ tool such as ``beladynet_sim``; raises if it has not been built."""
    exe = bin_dir() / (name + (".exe" if sys.platform == "win32" else ""))
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found - run `make build` first")
    return exe


def ensure_dirs() -> None:
    for d in (TRACES, DATASETS, CHECKPOINTS, RESULTS, MODELS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
