"""Ablation: does training on more (different) programs help generalisation?

The headline protocol trains on the ``train`` workloads and selects on ``val``. Here the two
deployable model families are retrained twice with an identical recipe: once on the train
workloads and once on train + val workloads. The number of epochs is the best epoch found on
validation in the main run (``results/training/summary.json``), so no new choice is made on
any held-out data. Both versions are exported, simulated on the *test* workloads, and compared
by "% of the LRU-to-Belady gap closed".

This is reported as an ablation only; the headline numbers keep the original protocol.
Output: ``results/ablation_training_workloads.csv``.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from . import config, paths
from .dataset import field_cards, load_split, schema
from .evaluate import gap_closed
from .export import export_mlp_int8, export_perceptron
from .metrics import classification_metrics
from .models import build
from .quantize import quantize_mlp, quantize_perceptron
from .sim import Job, run_batch, to_frame
from .train import TRAINING_DIR, TrainConfig, fit

OUT_DIR = paths.DATA / "ablation"
# (model family, exported variant) pairs; both are deployable variants.
FAMILIES = (("perceptron", "perceptron_6bit"), ("mlp", "mlp_int8"))


def _export(kind: str, model: torch.nn.Module, calib: np.ndarray, name: str):
    """Quantises and exports a model; returns (model file, Python logits function)."""
    if kind == "perceptron":
        q = quantize_perceptron(model, 6)
        return export_perceptron(q, OUT_DIR / f"{name}.txt"), q.logits
    q = quantize_mlp(model, calib)
    return export_mlp_int8(q, OUT_DIR / f"{name}.txt"), q.logits


def run(cfg: TrainConfig | None = None) -> pd.DataFrame:
    cfg = cfg or TrainConfig()
    config.seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    exp = config.load()
    cards = field_cards(schema())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_epochs = {
        k: v["best_epoch"]
        for k, v in json.loads((TRAINING_DIR / "summary.json").read_text())["models"].items()
        if "best_epoch" in v
    }

    test = load_split(exp.test, None)
    train_sets = {"train": list(exp.train), "train+val": list(exp.train) + list(exp.val)}
    rows, jobs = [], []
    for set_name, workloads in train_sets.items():
        data = load_split(workloads, cfg.max_train_rows_per_workload, seed=cfg.seed)
        calib = load_split(workloads, max_rows_per_workload=10_000, seed=cfg.seed).windows
        for kind, variant in FAMILIES:
            name = f"{variant}_{set_name.replace('+', '_')}"
            print(f"training {name} on {len(workloads)} workloads ({best_epochs[kind]} epochs) ...")
            torch.manual_seed(cfg.seed)
            model = build(kind, cards)
            fit(f"ablation_{name}", model, data, None, replace(cfg, epochs=best_epochs[kind]))
            model_file, logits_fn = _export(kind, model, calib, name)
            acc = classification_metrics(test.labels, logits_fn(test.windows) >= 0)["accuracy"]
            policy = f"learned:{name}"
            rows.append(
                {
                    "variant": variant,
                    "train_set": set_name,
                    "train_workloads": " ".join(workloads),
                    "n_train_workloads": len(workloads),
                    "epochs": best_epochs[kind],
                    "test_accuracy": acc,
                    "policy": policy,
                }
            )
            jobs += [
                Job.default(
                    w, "learned", model=model_file, extra={"split": "test", "policy": policy}
                )
                for w in exp.test
            ]
    for w in exp.test:
        for p in ("lru", "belady"):
            jobs.append(Job.default(w, p, extra={"split": "test", "policy": p}))

    sims = to_frame(run_batch(jobs))
    gaps = gap_closed(sims)
    agg = gaps[gaps["scope"] == "ALL_TEST"].set_index("policy")
    per_wl = gaps[gaps["scope"] != "ALL_TEST"].pivot(
        index="policy", columns="scope", values="gap_closed_pct"
    )
    df = pd.DataFrame(rows)
    df["test_llc_hit_rate"] = df["policy"].map(agg["llc_hit_rate"])
    df["test_gap_closed_pct"] = df["policy"].map(agg["gap_closed_pct"])
    for w in exp.test:
        df[f"gap_closed_pct_{w}"] = df["policy"].map(per_wl[w])
    df = df.drop(columns="policy")
    df.to_csv(paths.RESULTS / "ablation_training_workloads.csv", index=False, float_format="%.4f")
    print(df.drop(columns="train_workloads").round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    run()
