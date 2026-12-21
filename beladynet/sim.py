"""Python wrapper around the C++ simulator (``beladynet_sim``).

Single runs go through ``beladynet_sim run``; sweeps write a job file and use the
multi-threaded ``beladynet_sim batch`` mode, which loads each trace once.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config, paths


@dataclass
class Job:
    trace: Path
    levels: str
    llc_policy: str = "lru"
    model: Path | None = None
    inclusive: bool = False
    line_size: int = 64
    memory_latency: int = 200
    max_records: int = 0
    tag: str = ""
    extra: dict = field(default_factory=dict)  # carried through to the result row

    @classmethod
    def default(cls, workload: str, llc_policy: str = "lru", **kw) -> Job:
        h = config.load().hierarchy
        base = dict(
            levels=h.levels,
            line_size=h.line_size,
            memory_latency=h.memory_latency,
            inclusive=h.inclusive,
        )
        base.update(kw)
        base.setdefault("trace", config.trace_path(workload))
        return cls(llc_policy=llc_policy, **base)

    def args(self) -> list[str]:
        a = ["--trace", str(self.trace), "--levels", self.levels, "--llc-policy", self.llc_policy]
        a += ["--line", str(self.line_size), "--mem-latency", str(self.memory_latency)]
        if self.inclusive:
            a.append("--inclusive")
        if self.model is not None:
            a += ["--model", str(self.model)]
        if self.max_records:
            a += ["--max-records", str(self.max_records)]
        if self.tag:
            a += ["--tag", self.tag]
        return a


def run_one(job: Job) -> dict:
    out = subprocess.run(
        [str(paths.executable("beladynet_sim")), "run", *job.args()],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(out.stdout)
    result.update(job.extra)
    return result


def run_batch(jobs: list[Job], threads: int | None = None) -> list[dict]:
    """Runs many simulations in one multi-threaded C++ process; results keep job order."""
    if not jobs:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file, out_file = Path(tmp) / "jobs.txt", Path(tmp) / "out.jsonl"
        for i, j in enumerate(jobs):
            j.tag = j.tag or f"job{i}"
        jobs_file.write_text("\n".join(" ".join(j.args()) for j in jobs) + "\n")
        cmd = [str(paths.executable("beladynet_sim")), "batch", "--jobs", str(jobs_file)]
        cmd += ["--out", str(out_file)]
        if threads:
            cmd += ["--threads", str(threads)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"beladynet_sim batch failed:\n{proc.stderr}")
        by_tag = {}
        for line in out_file.read_text().splitlines():
            r = json.loads(line)
            by_tag[r["tag"]] = r
    results = []
    for j in jobs:
        r = by_tag[j.tag]
        r.update(j.extra)
        results.append(r)
    return results


def flatten(result: dict) -> dict:
    """One flat row per simulation: totals, LLC metrics and per-level hit rates."""
    levels = result["levels"]
    llc = levels[-1]
    row = {k: v for k, v in result.items() if k != "levels"}
    row.update(
        llc_hit_rate=llc["hit_rate"],
        llc_mpki=llc["mpki"],
        llc_misses=llc["misses"],
        llc_accesses=llc["accesses"],
        num_levels=len(levels),
    )
    for lvl in levels:
        row[f"{lvl['name']}_hit_rate"] = lvl["hit_rate"]
        row[f"{lvl['name']}_mpki"] = lvl["mpki"]
    return row


def to_frame(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([flatten(r) for r in results])


def run_baselines(out_csv: Path | None = None) -> pd.DataFrame:
    """LRU / Random / SRRIP / Belady at the LLC for every workload (default hierarchy)."""
    exp = config.load()
    jobs = [
        Job.default(w, p, extra={"split": exp.split_of(w)})
        for w in exp.workloads
        for p in exp.baseline_policies
    ]
    df = to_frame(run_batch(jobs))
    out_csv = out_csv or paths.RESULTS / "baseline_policies.csv"
    cols = ["workload", "split", "llc_policy", "llc_hit_rate", "llc_mpki", "amat", "llc_accesses"]
    df[cols].to_csv(out_csv, index=False, float_format="%.6g")
    pivot = df.pivot(index="workload", columns="llc_policy", values="llc_hit_rate")
    print("LLC hit rate per workload and policy:")
    print(pivot.round(4).to_string())
    print(f"\nwrote {out_csv}")
    return df


if __name__ == "__main__":
    run_baselines()
