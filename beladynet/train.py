"""Training of all predictors and the classification report.

Pipeline (``python -m beladynet.train``):
  1. load train / val / test splits (by workload; train and val are subsampled per workload)
  2. trivial baselines: majority class and the Hawkeye-style rule (PC counter >= 4)
  3. logistic regression (scikit-learn) on one-hot history features
  4. Model A (MLP), Model B (LSTM), perceptron - PyTorch, early stopping on validation loss
  5. ablation: raw-PC embedding under a random row split vs. the by-workload split
Every number is written to ``results/``; checkpoints go to ``models/``.
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from . import config, paths
from .dataset import SplitData, field_cards, load_split, loader, schema
from .metrics import classification_metrics
from .models import build, count_params

TRAINING_DIR = paths.RESULTS / "training"


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 2048
    lr: float = 3e-3
    weight_decay: float = 1e-4
    patience: int = 3  # early stopping: epochs without validation-loss improvement
    seed: int = 1234
    max_train_rows_per_workload: int = 250_000
    max_val_rows_per_workload: int = 200_000
    threads: int = 8


# ---------------------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------------------


@torch.no_grad()
def predict_logits(
    model: nn.Module, windows: np.ndarray, pcs: np.ndarray, batch: int = 65536
) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(windows), batch):
        x = torch.from_numpy(np.ascontiguousarray(windows[s : s + batch])).long()
        p = torch.from_numpy(pcs[s : s + batch].astype(np.int64))
        out.append(model(x, p).float().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def save_model(model: nn.Module, path: Path, extra: dict | None = None) -> None:
    meta = {
        "kind": model.kind,
        "cards": model.cards,
        "history": model.history,
        "params": count_params(model),
        **(extra or {}),
    }
    torch.save({"meta": meta, "state_dict": model.state_dict()}, path)


def load_model(path: Path) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model = build(meta["kind"], meta["cards"], meta["history"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _tensorboard(name: str):
    if os.environ.get("BELADYNET_TENSORBOARD") != "1":
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(log_dir=str(paths.DATA / "runs" / name))


def fit(
    name: str, model: nn.Module, train: SplitData, val: SplitData | None, cfg: TrainConfig
) -> dict:
    """Trains with AdamW + BCE loss, validates every epoch, reduces the LR on plateaus, stops
    early, and restores the best (lowest validation loss) weights.

    With ``val=None`` it trains for exactly ``cfg.epochs`` epochs at a constant LR (used when an
    epoch count was already chosen on validation data and the model is retrained elsewhere)."""
    torch.manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = loader(train.torch_dataset(), cfg.batch_size, shuffle=True, seed=cfg.seed)
    writer = _tensorboard(name)

    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history = []
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for x, y, pcs in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x, pcs), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            count += len(y)

        row = {"epoch": epoch, "train_loss": total / count}
        if val is None:
            row.update(lr=opt.param_groups[0]["lr"], seconds=time.perf_counter() - t0)
            history.append(row)
            print(
                f"  [{name}] epoch {epoch:2d}  train_loss={row['train_loss']:.4f}"
                f"  ({row['seconds']:.1f}s)"
            )
            best_epoch = epoch
            continue
        logits = predict_logits(model, val.windows, val.pcs)
        val_loss = float(
            loss_fn(torch.from_numpy(logits), torch.from_numpy(val.labels.astype(np.float32)))
        )
        m = classification_metrics(val.labels, logits >= 0)
        sched.step(val_loss)
        row.update(
            val_loss=val_loss,
            val_accuracy=m["accuracy"],
            val_f1=m["f1"],
            lr=opt.param_groups[0]["lr"],
            seconds=time.perf_counter() - t0,
        )
        history.append(row)
        if writer:
            for k, v in row.items():
                writer.add_scalar(k, v, epoch)
        print(
            f"  [{name}] epoch {epoch:2d}  train_loss={row['train_loss']:.4f}"
            f"  val_loss={val_loss:.4f}  val_acc={m['accuracy']:.4f}  ({row['seconds']:.1f}s)"
        )
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, best_epoch, bad = (
                val_loss,
                copy.deepcopy(model.state_dict()),
                epoch,
                0,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  [{name}] early stop at epoch {epoch} (best epoch {best_epoch})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(
        TRAINING_DIR / f"{name}_history.csv", index=False, float_format="%.6g"
    )
    if writer:
        writer.close()
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "train_seconds": time.perf_counter() - t_start,
    }


def one_hot(windows: np.ndarray, cards: list[int]) -> sp.csr_matrix:
    """(n, k, F) categorical windows -> sparse one-hot matrix with k*sum(cards) columns."""
    n, k, f = windows.shape
    total = sum(cards)
    field_off = np.concatenate([[0], np.cumsum(cards)[:-1]])
    cols = (np.arange(k)[:, None] * total + field_off[None, :] + windows).reshape(n, k * f)
    indptr = np.arange(0, n * k * f + 1, k * f)
    data = np.ones(n * k * f, dtype=np.float32)
    return sp.csr_matrix((data, cols.ravel(), indptr), shape=(n, k * total))


def _metric_rows(
    model_name: str, preds: dict[str, np.ndarray], splits: dict[str, SplitData], params: int
):
    """Overall metrics per split and per-workload accuracy on val/test."""
    overall, per_wl = [], []
    for split_name, data in splits.items():
        yhat = preds[split_name]
        m = classification_metrics(data.labels, yhat)
        overall.append({"model": model_name, "split": split_name, "params": params, **m})
        for w in np.unique(data.workload):
            mask = data.workload == w
            mw = classification_metrics(data.labels[mask], yhat[mask])
            per_wl.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "workload": w,
                    "accuracy": mw["accuracy"],
                    "f1": mw["f1"],
                    "friendly_frac": float(data.labels[mask].mean()),
                }
            )
    return overall, per_wl


# ---------------------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------------------


def raw_pc_ablation(
    cards: list[int],
    cfg: TrainConfig,
    test: SplitData,
    train: SplitData,
    val: SplitData,
    mlp_test_acc: float,
) -> pd.DataFrame:
    """Shows why raw PC ids are not used: with a random row split (same programs in train and
    test) a raw-PC embedding looks great; on held-out programs it does not transfer."""
    exp = config.load()
    quick = TrainConfig(**{**asdict(cfg), "epochs": 6, "patience": 2})
    rows = []

    # (a) by-workload split, raw-PC model
    raw = build("mlp_rawpc", cards)
    fit("ablation_rawpc_workload_split", raw, train, val, quick)
    acc = classification_metrics(test.labels, predict_logits(raw, test.windows, test.pcs) >= 0)[
        "accuracy"
    ]
    rows.append(
        {
            "split": "by_workload (held-out programs)",
            "model": "MLP (behavioural features)",
            "test_accuracy": mlp_test_acc,
        }
    )
    rows.append(
        {
            "split": "by_workload (held-out programs)",
            "model": "MLP + raw PC embedding",
            "test_accuracy": acc,
        }
    )

    # (b) random row split over all workloads
    pool = load_split(exp.workloads, max_rows_per_workload=100_000, seed=cfg.seed + 1)
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(pool))
    n_test, n_val = len(perm) // 5, len(perm) // 10
    parts = {
        "test": perm[:n_test],
        "val": perm[n_test : n_test + n_val],
        "train": perm[n_test + n_val :],
    }

    def subset(idx: np.ndarray) -> SplitData:
        return SplitData(pool.windows[idx], pool.labels[idx], pool.pcs[idx], pool.workload[idx])

    r_train, r_val, r_test = subset(parts["train"]), subset(parts["val"]), subset(parts["test"])
    for kind, label in (
        ("mlp", "MLP (behavioural features)"),
        ("mlp_rawpc", "MLP + raw PC embedding"),
    ):
        model = build(kind, cards)
        fit(f"ablation_{kind}_random_split", model, r_train, r_val, quick)
        acc = classification_metrics(
            r_test.labels, predict_logits(model, r_test.windows, r_test.pcs) >= 0
        )["accuracy"]
        rows.append(
            {
                "split": "random rows (programs seen in training)",
                "model": label,
                "test_accuracy": acc,
            }
        )
    return pd.DataFrame(rows)


def run(cfg: TrainConfig | None = None, ablation: bool = True) -> pd.DataFrame:
    cfg = cfg or TrainConfig()
    config.seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    exp = config.load()
    cards = field_cards(schema())
    paths.ensure_dirs()

    print("loading splits ...")
    train = load_split(exp.train, cfg.max_train_rows_per_workload, seed=cfg.seed)
    val = load_split(exp.val, cfg.max_val_rows_per_workload, seed=cfg.seed)
    test = load_split(exp.test, None)
    splits = {"val": val, "test": test}
    print(f"  train={len(train):,} rows ({', '.join(exp.train)})")
    print(f"  val  ={len(val):,} rows ({', '.join(exp.val)})")
    print(f"  test ={len(test):,} rows ({', '.join(exp.test)})")

    overall, per_wl, summary = [], [], {}

    def record(name: str, preds: dict[str, np.ndarray], params: int) -> None:
        o, p = _metric_rows(name, preds, splits, params)
        overall.extend(o)
        per_wl.extend(p)

    # -- trivial baselines ---------------------------------------------------------------
    majority = int(train.labels.mean() >= 0.5)
    record("majority_class", {s: np.full(len(d), majority) for s, d in splits.items()}, 0)
    # Hawkeye-style rule: friendly iff the OPTgen PC counter of the current access is >= 4.
    record("hawkeye_rule", {s: d.windows[:, -1, 0] >= 5 for s, d in splits.items()}, 0)

    # -- logistic regression (scikit-learn) ------------------------------------------------
    t0 = time.perf_counter()
    lr_rows = min(len(train), 400_000)
    idx = np.random.default_rng(cfg.seed).choice(len(train), lr_rows, replace=False)
    logreg = LogisticRegression(max_iter=300, C=1.0)
    logreg.fit(one_hot(train.windows[idx], cards), train.labels[idx])
    record(
        "logistic_regression",
        {s: logreg.predict(one_hot(d.windows, cards)) for s, d in splits.items()},
        int(logreg.coef_.size + logreg.intercept_.size),
    )
    summary["logistic_regression"] = {"train_seconds": time.perf_counter() - t0}

    # -- PyTorch models ----------------------------------------------------------------------
    for kind in ("mlp", "lstm", "perceptron"):
        print(f"training {kind} ...")
        torch.manual_seed(cfg.seed)
        model = build(kind, cards)
        info = fit(kind, model, train, val, cfg)
        save_model(model, paths.MODELS / f"{kind}.pt", {"best_epoch": info["best_epoch"]})
        preds = {s: predict_logits(model, d.windows, d.pcs) >= 0 for s, d in splits.items()}
        record(kind, preds, count_params(model))
        summary[kind] = {**info, "params": count_params(model)}

    metrics = pd.DataFrame(overall)
    metrics.to_csv(paths.RESULTS / "classification_metrics.csv", index=False, float_format="%.5f")
    pd.DataFrame(per_wl).to_csv(
        paths.RESULTS / "classification_per_workload.csv", index=False, float_format="%.5f"
    )
    (TRAINING_DIR / "summary.json").write_text(
        json.dumps({"config": asdict(cfg), "models": summary}, indent=2)
    )

    if ablation:
        print("raw-PC ablation ...")
        mlp_acc = float(metrics.query("model == 'mlp' and split == 'test'")["accuracy"].iloc[0])
        abl = raw_pc_ablation(cards, cfg, test, train, val, mlp_acc)
        abl.to_csv(paths.RESULTS / "ablation_raw_pc.csv", index=False, float_format="%.5f")
        print(abl.to_string(index=False))

    print("\nclassification metrics (vs. Belady labels):")
    print(
        metrics[["model", "split", "params", "accuracy", "precision", "recall", "f1"]]
        .round(4)
        .to_string(index=False)
    )
    return metrics


if __name__ == "__main__":
    run()
