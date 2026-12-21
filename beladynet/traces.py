"""Reading, writing and summarising BeladyNet memory-access traces.

The binary format is defined in ``cpp/include/beladynet/trace.hpp``: a 64-byte header followed
by packed 12-byte records ``(uint64 addr, uint32 pcw)`` with ``pcw = (pc << 1) | is_write``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

MAGIC = b"BLDNTRC1"
HEADER_SIZE = 64
RECORD_DTYPE = np.dtype([("addr", "<u8"), ("pcw", "<u4")])  # packed, itemsize 12


@dataclass
class TraceData:
    workload: str
    num_instructions: int
    addr: np.ndarray  # uint64 byte addresses
    pc: np.ndarray  # uint32 PC ids
    is_write: np.ndarray  # bool

    def __len__(self) -> int:
        return len(self.addr)


def read_trace(path: str | Path) -> TraceData:
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"{path}: not a BeladyNet trace")
    version, record_size, n, instructions = struct.unpack_from("<IIQQ", raw, 8)
    if version != 1 or record_size != RECORD_DTYPE.itemsize:
        raise ValueError(f"{path}: unsupported trace version {version}")
    name = raw[32:64].split(b"\0", 1)[0].decode()
    rec = np.frombuffer(raw, dtype=RECORD_DTYPE, count=n, offset=HEADER_SIZE)
    return TraceData(
        workload=name,
        num_instructions=int(instructions),
        addr=rec["addr"].copy(),
        pc=(rec["pcw"] >> 1).astype(np.uint32),
        is_write=(rec["pcw"] & 1).astype(bool),
    )


def write_trace(
    path: str | Path,
    workload: str,
    addr: np.ndarray,
    pc: np.ndarray,
    is_write: np.ndarray | None = None,
    num_instructions: int | None = None,
) -> None:
    """Writes a trace file (used by tests to build tiny hand-crafted traces)."""
    addr = np.asarray(addr, dtype=np.uint64)
    pc = np.asarray(pc, dtype=np.uint32)
    w = np.zeros(len(addr), dtype=np.uint32) if is_write is None else np.asarray(is_write)
    rec = np.empty(len(addr), dtype=RECORD_DTYPE)
    rec["addr"] = addr
    rec["pcw"] = (pc << np.uint32(1)) | w.astype(np.uint32)
    header = bytearray(HEADER_SIZE)
    header[:8] = MAGIC
    instr = len(addr) if num_instructions is None else num_instructions
    struct.pack_into("<IIQQ", header, 8, 1, RECORD_DTYPE.itemsize, len(addr), instr)
    name = workload.encode()[:31]
    header[32 : 32 + len(name)] = name
    Path(path).write_bytes(bytes(header) + rec.tobytes())


def reuse_time_distance(lines: np.ndarray) -> np.ndarray:
    """For each access, number of accesses since the previous access to the same line
    (-1 for the first touch). Vectorised: stable-sort by line, then diff positions."""
    order = np.argsort(lines, kind="stable")
    sorted_lines = lines[order]
    same_as_prev = np.empty(len(lines), dtype=bool)
    same_as_prev[0] = False
    same_as_prev[1:] = sorted_lines[1:] == sorted_lines[:-1]
    dist_sorted = np.full(len(lines), -1, dtype=np.int64)
    dist_sorted[1:][same_as_prev[1:]] = np.diff(order)[same_as_prev[1:]]
    dist = np.empty_like(dist_sorted)
    dist[order] = dist_sorted
    return dist


def trace_stats(trace: TraceData, line_size: int = 64) -> dict[str, float | str | int]:
    lines = trace.addr // np.uint64(line_size)
    dist = reuse_time_distance(lines)
    reused = dist[dist >= 0]
    unique_lines = int(np.unique(lines).size)
    return {
        "workload": trace.workload,
        "accesses": len(trace),
        "instructions": trace.num_instructions,
        "mem_ops_per_instr": round(len(trace) / max(trace.num_instructions, 1), 3),
        "write_frac": round(float(trace.is_write.mean()), 3),
        "unique_pcs": int(np.unique(trace.pc).size),
        "footprint_kb": round(unique_lines * line_size / 1024, 1),
        "cold_frac": round(unique_lines / len(trace), 4),
        "reuse_dist_p50": int(np.percentile(reused, 50)) if reused.size else -1,
        "reuse_dist_p90": int(np.percentile(reused, 90)) if reused.size else -1,
    }


def load_meta(trace_path: str | Path) -> dict:
    meta_path = Path(trace_path).with_suffix(".meta.json")
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def stats_table(trace_dir: Path = paths.TRACES) -> pd.DataFrame:
    rows = [trace_stats(read_trace(p)) for p in sorted(trace_dir.glob("*.trc"))]
    if not rows:
        raise FileNotFoundError(f"no traces in {trace_dir} - run `beladynet trace` first")
    return pd.DataFrame(rows)


def main(trace_dir: Path = paths.TRACES, out_csv: Path | None = None) -> pd.DataFrame:
    df = stats_table(trace_dir)
    out_csv = out_csv or paths.RESULTS / "trace_stats.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.to_string(index=False))
    print(f"\nwrote {out_csv}")
    return df


if __name__ == "__main__":
    main()
