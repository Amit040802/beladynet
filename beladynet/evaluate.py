"""Milestones 5 & 6: export every predictor variant, verify C++/Python parity, simulate all
policies on all workloads, and compute "% of the LRU-to-Belady gap closed".

Gap closed for policy P on a set of workloads (computed from LLC misses):
    (misses_LRU - misses_P) / (misses_LRU - misses_Belady)
0% = no better than LRU, 100% = as good as the offline optimum.

The headline learned variant is chosen on the *validation* workload only; held-out test
workloads never influence any choice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config, paths
from .dataset import dataset_path, load_split
from .export import export_lstm, export_mlp, export_mlp_int8, export_perceptron, parity
from .hwcost import predictor_storage
from .metrics import classification_metrics
from .quantize import quantize_mlp, quantize_perceptron, torch_dynamic_int8
from .sim import Job, run_batch, to_frame
from .train import load_model, predict_logits

BASELINES = ("lru", "random", "srrip", "hawkeye", "belady")
PERCEPTRON_BITS = (8, 6, 4)
# Variants a real LLC could host: integer-only inference within a few KB of weights.
DEPLOYABLE = ("mlp_int8", "perceptron_8bit", "perceptron_6bit", "perceptron_4bit")
DEPLOY_BUDGET_KB = 8.0


@dataclass
class Variant:
    name: str  # e.g. "mlp_int8"
    kind: str  # engine kind in the C++ model file
    file: Path | None  # exported model (None = Python-only comparison)
    params: int
    logits_fn: object  # windows (n,k,F) -> logits


def build_variants(seed: int = 1234) -> tuple[list[Variant], pd.DataFrame]:
    """Exports all variants and evaluates their classification accuracy and C++ parity."""
    exp = config.load()
    torch.set_num_threads(8)
    mlp, lstm, perc = (load_model(paths.MODELS / f"{k}.pt") for k in ("mlp", "lstm", "perceptron"))
    calib = load_split(exp.train, max_rows_per_workload=10_000, seed=seed)
    val = load_split(exp.val, None)
    test = load_split(exp.test, None)

    def torch_fn(model):
        return lambda w: predict_logits(model, w, np.zeros(len(w), dtype=np.uint32))

    variants: list[Variant] = []
    variants.append(
        Variant(
            "mlp_fp32",
            "mlp",
            export_mlp(mlp, paths.MODELS / "mlp_fp32.txt"),
            sum(p.numel() for p in mlp.parameters()),
            torch_fn(mlp),
        )
    )
    q_mlp = quantize_mlp(mlp, calib.windows)
    variants.append(
        Variant(
            "mlp_int8",
            "mlp_int8",
            export_mlp_int8(q_mlp, paths.MODELS / "mlp_int8.txt"),
            sum(p.numel() for p in mlp.parameters()),
            q_mlp.logits,
        )
    )
    variants.append(
        Variant(
            "lstm_fp32",
            "lstm",
            export_lstm(lstm, paths.MODELS / "lstm_fp32.txt"),
            sum(p.numel() for p in lstm.parameters()),
            torch_fn(lstm),
        )
    )
    for bits in PERCEPTRON_BITS:
        q = quantize_perceptron(perc, bits)
        name = f"perceptron_{bits}bit"
        variants.append(
            Variant(
                name,
                "perceptron",
                export_perceptron(q, paths.MODELS / f"{name}.txt"),
                # Weights that exist (history x feature values) + bias. The exported table is
                # padded to (k, F, max_card) for easy indexing; hardware stores only these.
                perc.history * sum(perc.cards) + 1,
                q.logits,
            )
        )
    # PyTorch dynamic int8 quantisation: accuracy comparison only (not exported).
    for base, model in (("mlp", mlp), ("lstm", lstm)):
        variants.append(
            Variant(
                f"{base}_torch_dynamic_int8",
                base,
                None,
                sum(p.numel() for p in model.parameters()),
                torch_fn(torch_dynamic_int8(model)),
            )
        )

    rows = []
    for v in variants:
        acc = {
            s: classification_metrics(d.labels, v.logits_fn(d.windows) >= 0)["accuracy"]
            for s, d in (("val", val), ("test", test))
        }
        row = {
            "variant": v.name,
            "kind": v.kind,
            "params": v.params,
            "val_accuracy": acc["val"],
            "test_accuracy": acc["test"],
            "simulated": v.file is not None,
        }
        if v.file is not None:
            p = parity(v.file, v.logits_fn, dataset_path(exp.val[0]))
            row.update(
                parity_rows=p["rows"],
                parity_max_abs_diff=p["max_abs_diff"],
                parity_decision_agreement=p["decision_agreement"],
            )
        row.update(predictor_storage(v.name, v.params))
        rows.append(row)
        print(
            f"  {v.name:26s} test_acc={acc['test']:.4f}"
            + (
                f"  C++ parity: agree={row['parity_decision_agreement']:.6f}"
                f" max|diff|={row['parity_max_abs_diff']:.2e}"
                if v.file is not None
                else ""
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "model_variants.csv", index=False, float_format="%.6g")
    return [v for v in variants if v.file is not None], df


def simulate(variants: list[Variant]) -> pd.DataFrame:
    exp = config.load()
    jobs = []
    for w in exp.workloads:
        split = exp.split_of(w)
        for p in BASELINES:
            jobs.append(Job.default(w, p, extra={"split": split, "policy": p}))
        for v in variants:
            jobs.append(
                Job.default(
                    w,
                    "learned",
                    model=v.file,
                    extra={"split": split, "policy": f"learned:{v.name}"},
                )
            )
    df = to_frame(run_batch(jobs))
    cols = [
        "workload",
        "split",
        "policy",
        "llc_hit_rate",
        "llc_mpki",
        "llc_misses",
        "llc_accesses",
        "amat",
        "sim_seconds",
    ]
    df = df[cols]
    df.to_csv(paths.RESULTS / "policy_eval.csv", index=False, float_format="%.6g")
    return df


def gap_closed(df: pd.DataFrame) -> pd.DataFrame:
    """Per-workload and aggregate (sum of misses) gap closed for every policy."""
    rows = []

    def add(scope: str, split: str, sub: pd.DataFrame) -> None:
        misses = sub.groupby("policy")["llc_misses"].sum()
        hits_rate = sub.groupby("policy").apply(
            lambda g: 1 - g["llc_misses"].sum() / g["llc_accesses"].sum(), include_groups=False
        )
        lru, opt = misses["lru"], misses["belady"]
        for p in misses.index:
            gap = (lru - misses[p]) / (lru - opt) if lru > opt else np.nan
            rows.append(
                {
                    "scope": scope,
                    "split": split,
                    "policy": p,
                    "llc_misses": int(misses[p]),
                    "llc_hit_rate": hits_rate[p],
                    "gap_closed_pct": 100 * gap,
                }
            )

    for w, sub in df.groupby("workload"):
        add(w, sub["split"].iloc[0], sub)
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        if len(sub):
            add(f"ALL_{split.upper()}", split, sub)
    return pd.DataFrame(rows)


def summarize(policy_df: pd.DataFrame, variants_df: pd.DataFrame) -> dict:
    gaps = gap_closed(policy_df)
    gaps.to_csv(paths.RESULTS / "gap_closed.csv", index=False, float_format="%.4f")
    # Model selection uses validation workloads only. Candidates must be deployable in an LLC:
    # integer arithmetic and at most DEPLOY_BUDGET_KB of weights (an LSTM or fp32 MLP is not).
    # Among them: highest *mean* per-workload validation gap closed (each validation workload
    # counts equally); ties within 0.5 pt -> smaller predictor.
    exp = config.load()
    per_wl = gaps[gaps["scope"].isin(exp.val) & gaps["policy"].str.startswith("learned:")]
    val = (
        per_wl.groupby("policy")["gap_closed_pct"]
        .mean()
        .rename("val_mean_gap_closed_pct")
        .reset_index()
    )
    val["variant"] = val["policy"].str.removeprefix("learned:")
    storage = variants_df.set_index("variant")["predictor_kb"]
    val["predictor_kb"] = val["variant"].map(storage)
    val["deployable"] = val["variant"].isin(DEPLOYABLE) & (val["predictor_kb"] <= DEPLOY_BUDGET_KB)
    val.to_csv(paths.RESULTS / "model_selection.csv", index=False, float_format="%.4f")
    cand = val[val["deployable"]]
    best_gap = cand["val_mean_gap_closed_pct"].max()
    chosen = (
        cand[cand["val_mean_gap_closed_pct"] >= best_gap - 0.5]
        .sort_values("predictor_kb")
        .iloc[0]["variant"]
    )

    def test_metric(policy: str, col: str) -> float:
        r = gaps[(gaps["scope"] == "ALL_TEST") & (gaps["policy"] == policy)]
        return float(r[col].iloc[0])

    test_wl = policy_df[policy_df["split"] == "test"]
    amat = test_wl.groupby("policy")["amat"].mean()
    headline = {
        "chosen_variant": chosen,
        "selection_rule": (
            f"deployable variants only (integer arithmetic, <= {DEPLOY_BUDGET_KB} KB of weights);"
            " highest mean per-workload gap closed on the validation workloads;"
            " ties (0.5 pt) -> smaller predictor"
        ),
        "test_workloads": list(config.load().test),
        "predictor_kb": float(storage[chosen]),
        "predictor_params": int(variants_df.set_index("variant").loc[chosen, "params"]),
        "test_gap_closed_pct": {
            p: test_metric(p, "gap_closed_pct")
            for p in ("srrip", "hawkeye", f"learned:{chosen}", "random")
        },
        "test_llc_hit_rate": {
            p: test_metric(p, "llc_hit_rate")
            for p in ("lru", "srrip", "hawkeye", f"learned:{chosen}", "belady")
        },
        "test_mean_amat": {
            p: float(amat[p]) for p in ("lru", "srrip", "hawkeye", f"learned:{chosen}", "belady")
        },
        "test_accuracy": float(variants_df.set_index("variant").loc[chosen, "test_accuracy"]),
    }
    (paths.RESULTS / "headline.json").write_text(json.dumps(headline, indent=2))
    return headline


def run() -> dict:
    paths.ensure_dirs()
    print("building and checking predictor variants ...")
    variants, vdf = build_variants()
    print("simulating policies ...")
    pdf = simulate(variants)
    headline = summarize(pdf, vdf)
    pivot = pdf.pivot(index="workload", columns="policy", values="llc_hit_rate")
    print("\nLLC hit rate:")
    print(pivot.round(4).to_string())
    print("\nheadline:", json.dumps(headline, indent=2))
    return headline


if __name__ == "__main__":
    run()
