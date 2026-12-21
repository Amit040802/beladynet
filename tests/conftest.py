"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from beladynet import paths
from beladynet.traces import write_trace


def _built(name: str) -> bool:
    try:
        paths.executable(name)
        return True
    except FileNotFoundError:
        return False


requires_sim = pytest.mark.skipif(not _built("beladynet_sim"), reason="C++ simulator not built")


@pytest.fixture
def tiny_trace(tmp_path: Path):
    """Factory: writes a trace whose accesses are the given line ids (address = id * 64)."""

    def make(lines: list[int], pcs: list[int] | None = None, name: str = "tiny") -> Path:
        path = tmp_path / f"{name}.trc"
        pc = np.ones(len(lines), dtype=np.uint32) if pcs is None else np.asarray(pcs)
        write_trace(path, name, np.asarray(lines, dtype=np.uint64) * 64, pc)
        return path

    return make
