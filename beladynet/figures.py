"""Figures for the README (``docs/figures``), drawn only from files in ``results/``.

Colour follows the entity across every figure (LRU is always blue, the learned predictor
always yellow, ...). The palette is a colour-vision-deficiency-checked categorical order;
because several hues are light, every chart carries a legend or direct labels and the README
repeats the numbers in tables.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, paths  # noqa: E402

INK, INK2, GRID, AXIS, CONTEXT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d6d6d6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
POLICY_COLOR = {
    "lru": SLOTS[0],
    "srrip": SLOTS[1],
    "hawkeye": SLOTS[2],
    "learned": SLOTS[3],
    "belady": SLOTS[4],
    "learned_6wl": SLOTS[5],
}
POLICY_LABEL = {
    "lru": "LRU",
    "srrip": "SRRIP",
    "hawkeye": "Hawkeye rule",
    "learned": "Learned (BeladyNet)",
    "belady": "Belady (optimal)",
    "learned_6wl": "Learned, 6 training workloads (ablation)",
}
DPI = 160


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "font.family": "sans-serif",
        }
    )


def _despine(ax, keep=("left", "bottom")) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def _save(fig, name: str) -> None:
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.FIGURES / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote docs/figures/{name}")


def _headline() -> dict:
    return json.loads((paths.RESULTS / "headline.json").read_text())


def _title_legend(ax, title: str, ncol: int, n_items: int) -> None:
    """Title on top, legend in its own band between the title and the plot."""
    rows = -(-n_items // ncol)
    ax.set_title(title, pad=12 + 17 * rows)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=ncol,
        borderaxespad=0.3,
        handlelength=1.4,
        columnspacing=1.6,
    )


def _plain_log_ticks(axis) -> None:
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _ref_line(ax, y: float, text: str, horizontal: bool = True) -> None:
    """Dashed reference line in secondary ink, named at its end."""
    if horizontal:
        ax.axhline(y, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.annotate(
            text,
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK2,
        )
    else:
        ax.axvline(y, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.annotate(
            text,
            (y, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2),
            textcoords="offset points",
            va="top",
            fontsize=8.5,
            color=INK2,
        )


# ---------------------------------------------------------------------------------------


def hit_rate_per_workload() -> None:
    """LLC hit rate of each policy on every workload (grouped horizontal bars)."""
    chosen = _headline()["chosen_variant"]
    df = pd.read_csv(paths.RESULTS / "policy_eval.csv")
    df["key"] = df["policy"].replace({f"learned:{chosen}": "learned"})
    order = ["lru", "srrip", "hawkeye", "learned", "belady"]
    df = df[df["key"].isin(order)]
    exp = config.load()
    workloads = [*exp.test, *exp.val, *exp.train]  # held-out first
    fig, ax = plt.subplots(figsize=(8, 10))
    band, n = 1.0, len(order)
    h = 0.8 * band / n
    for j, key in enumerate(order):
        sub = df[df["key"] == key].set_index("workload")
        y = np.arange(len(workloads)) * band + (j - (n - 1) / 2) * h
        vals = sub.loc[workloads, "llc_hit_rate"].to_numpy()
        ax.barh(
            y,
            vals,
            height=h,
            color=POLICY_COLOR[key],
            edgecolor="white",
            linewidth=1,
            label=POLICY_LABEL[key],
        )
        for yy, v in zip(y, vals, strict=True):
            if v < 0.005:  # a zero-length bar would read as missing data
                ax.annotate(
                    "0",
                    (0, yy),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=INK2,
                )
    ax.set_yticks(np.arange(len(workloads)) * band)
    ax.set_yticklabels([f"{w} ({exp.split_of(w)})" for w in workloads])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("LLC hit rate")
    ax.grid(axis="y", visible=False)
    _despine(ax)
    _title_legend(ax, "LLC hit rate per policy and workload", ncol=3, n_items=len(order))
    ax.text(
        0,
        -0.075,
        f"Learned = {chosen}, selected on validation workloads. Test workloads"
        " were never used for training or selection.",
        transform=ax.transAxes,
        fontsize=8,
        color=INK2,
    )
    _save(fig, "hit_rate_per_workload.png")


def gap_closed() -> None:
    """% of the LRU-to-Belady gap closed on each held-out workload and on all of them."""
    chosen = _headline()["chosen_variant"]
    exp = config.load()
    gaps = pd.read_csv(paths.RESULTS / "gap_closed.csv")
    abl = pd.read_csv(paths.RESULTS / "ablation_training_workloads.csv")
    abl6 = abl[(abl["variant"] == chosen) & (abl["train_set"] == "train+val")]
    scopes = [*exp.test, "ALL_TEST"]
    series = {"srrip": "srrip", "hawkeye": "hawkeye", "learned": f"learned:{chosen}"}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    keys = [*series, "learned_6wl"] if len(abl6) else list(series)
    n = len(keys)
    h = 0.8 / n
    for j, key in enumerate(keys):
        if key == "learned_6wl":
            vals = [float(abl6[f"gap_closed_pct_{w}"].iloc[0]) for w in exp.test]
            vals.append(float(abl6["test_gap_closed_pct"].iloc[0]))
        else:
            sub = gaps[gaps["policy"] == series[key]].set_index("scope")
            vals = [float(sub.loc[s, "gap_closed_pct"]) for s in scopes]
        y = np.arange(len(scopes)) + (j - (n - 1) / 2) * h
        ax.barh(
            y,
            vals,
            height=h,
            color=POLICY_COLOR[key],
            edgecolor="white",
            linewidth=1,
            label=POLICY_LABEL[key],
        )
        for yy, v in zip(y, vals, strict=True):
            ax.annotate(
                f"{v:.0f}%",
                (v, yy),
                xytext=(3 if v >= 0 else -3, 0),
                textcoords="offset points",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=7.5,
                color=INK,
            )
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(np.arange(len(scopes)))
    ax.set_yticklabels([*exp.test, "all test workloads"])
    ax.invert_yaxis()
    ax.set_xlabel("% of the LRU-to-Belady miss gap closed (0% = LRU, 100% = optimal)")
    ax.grid(axis="y", visible=False)
    lo = min(-10, ax.get_xlim()[0])
    ax.set_xlim(lo, 105)
    _despine(ax, keep=("bottom",))
    _title_legend(ax, "Gap closed on held-out workloads", ncol=2, n_items=n)
    _save(fig, "gap_closed.png")


def model_size_vs_hit_rate() -> None:
    """Predictor storage (log scale) vs. test LLC hit rate for every exported variant."""
    head = _headline()
    hw = pd.read_csv(paths.RESULTS / "hardware_cost.csv")
    hw = hw[hw["test_llc_hit_rate"].notna() & (hw["predictor_kb"] > 0)]
    gaps = pd.read_csv(paths.RESULTS / "gap_closed.csv")
    test = gaps[gaps["scope"] == "ALL_TEST"].set_index("policy")["llc_hit_rate"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        hw["predictor_kb"],
        hw["test_llc_hit_rate"],
        s=64,
        color=POLICY_COLOR["learned"],
        edgecolor="white",
        linewidth=2,
        zorder=3,
    )
    # Hand-placed label offsets (points): the three perceptrons sit close together.
    offsets = {"perceptron_4bit": (-6, -15, "right"), "perceptron_6bit": (7, -15, "left")}
    for _, r in hw.iterrows():
        chosen = r["variant"] == head["chosen_variant"]
        dx, dy, ha = offsets.get(r["variant"], (7, 5, "left"))
        ax.annotate(
            r["variant"] + ("  (selected)" if chosen else ""),
            (r["predictor_kb"], r["test_llc_hit_rate"]),
            xytext=(dx, dy),
            ha=ha,
            textcoords="offset points",
            fontsize=8.5,
            color=INK,
            fontweight="bold" if chosen else "normal",
        )
    ax.set_xscale("log")
    ax.set_xlim(0.07, 60)
    _plain_log_ticks(ax.xaxis)
    for key in ("belady", "hawkeye", "srrip", "lru"):
        _ref_line(ax, float(test[key]), f"{POLICY_LABEL[key]} {test[key]:.3f}")
    ax.set_xlabel("Predictor weight storage (KB, log scale)")
    ax.set_ylabel("LLC hit rate, held-out workloads")
    _despine(ax)
    ax.set_title("Predictor size vs. hit rate")
    ax.text(
        0,
        -0.16,
        "Shared feature tables (OPTgen, PC counters, reuse/stride/page tables) are"
        " costed separately in results/hardware_cost.csv.",
        transform=ax.transAxes,
        fontsize=8,
        color=INK2,
    )
    _save(fig, "model_size_vs_hit_rate.png")


def surrogate_accuracy() -> None:
    """Surrogate-predicted vs simulated mean AMAT on configs the surrogate never saw."""
    pred = pd.read_csv(paths.RESULTS / "surrogate_predictions.csv")
    s = json.loads((paths.RESULTS / "dse_summary.json").read_text())["surrogate"]
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    lo = min(pred["actual_amat"].min(), pred["predicted_amat"].min()) * 0.97
    hi = max(pred["actual_amat"].max(), pred["predicted_amat"].max()) * 1.03
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.annotate(
        "perfect prediction",
        (hi, hi),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color=INK2,
    )
    ax.scatter(
        pred["actual_amat"],
        pred["predicted_amat"],
        s=14,
        color=SLOTS[0],
        alpha=0.55,
        linewidth=0,
        zorder=2,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Simulated mean AMAT (cycles)")
    ax.set_ylabel("Surrogate-predicted mean AMAT (cycles)")
    _despine(ax)
    ax.set_title("Surrogate accuracy on unseen configurations")
    ax.text(
        0.03,
        0.97,
        f"{s['test_configs']:,} unseen configs\nMAPE {s['mape_pct']:.2f}%"
        f"   R² {s['r2']:.3f}\ntrained on {s['train_configs']} configs",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color=INK,
    )
    _save(fig, "surrogate_pred_vs_actual.png")


def pareto_front() -> None:
    """Area vs AMAT for the whole design space, with the true and the searched fronts."""
    summ = json.loads((paths.RESULTS / "dse_summary.json").read_text())
    cfg = pd.read_csv(paths.RESULTS / "dse_configs.csv")
    fronts = pd.read_csv(paths.RESULTS / "dse_pareto.csv")
    budget = summ["area_budget_kb"]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.scatter(
        cfg["area_kb"],
        cfg["amat"],
        s=10,
        color=CONTEXT,
        linewidth=0,
        zorder=1,
        label=f"all {len(cfg):,} configs (simulated, for scoring only)",
    )
    styles = {
        "exhaustive": (SLOTS[0], "true Pareto front within budget", "-", 0),
        "agent": (
            SLOTS[1],
            f"agent's verified front ({summ['agent']['simulator_calls']} sims)",
            "o",
            130,
        ),
        "random_search": (
            SLOTS[2],
            f"random search front ({summ['random_search']['simulator_calls']} sims)",
            "s",
            34,
        ),
    }
    for method, (color, label, ls, size) in styles.items():
        f = fronts[fronts["method"] == method].sort_values("area_kb")
        if method == "exhaustive":
            ax.step(f["area_kb"], f["amat"], where="post", color=color, lw=2, zorder=3, label=label)
        else:
            ax.scatter(
                f["area_kb"],
                f["amat"],
                s=size,
                marker=ls,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                zorder=4 if method == "agent" else 5,
                label=label,
            )
    d = summ["default_config"]
    ax.scatter([d["area_kb"]], [d["amat"]], s=70, marker="D", color=INK, zorder=6)
    ax.annotate(
        "default hierarchy (LRU)",
        (d["area_kb"], d["amat"]),
        xytext=(8, 4),
        textcoords="offset points",
        fontsize=8.5,
        color=INK,
    )
    o = summ["optimum"]
    ax.annotate(
        f"best within budget\n{o['config']}",
        (o["area_kb"], o["amat"]),
        xytext=(-12, -30),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    ax.axvline(budget, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.annotate(
        "area budget\n= default hierarchy",
        (budget, 0.02),
        xycoords=("data", "axes fraction"),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=8.5,
        color=INK2,
    )
    ax.set_xscale("log")
    _plain_log_ticks(ax.xaxis)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([200, 300, 400, 600, 1000, 1500]))
    ax.set_xlabel("Area (KB-equivalent of SRAM, log scale)")
    ax.set_ylabel("Mean AMAT on held-out workloads (cycles)")
    _despine(ax)
    _title_legend(ax, "Design-space exploration: area vs. AMAT", ncol=2, n_items=4)
    _save(fig, "pareto_front.png")


def dse_efficiency() -> None:
    """Regret of the best design found vs. number of simulations (mean over seeds)."""
    df = pd.read_csv(paths.RESULTS / "dse_efficiency.csv")
    mean = df.groupby(["method", "simulations"])["regret_pct"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labels = {"agent": "surrogate-guided agent", "random_search": "random search"}
    for color, method in zip(SLOTS[:2], ("agent", "random_search"), strict=True):
        ax.plot(mean.index, mean[method], color=color, marker="o", ms=6, mec="white", mew=2)
        ax.annotate(
            labels[method],
            (mean.index[-1], mean[method].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    seeds = df["seed"].nunique()
    ax.set_xlabel("Simulations used (initial random designs + verified proposals)")
    ax.set_ylabel("AMAT above the true optimum (%)")
    ax.set_ylim(bottom=-0.1)
    _despine(ax)
    ax.set_title(f"Sample efficiency under the area budget (mean of {seeds} seeds)")
    _save(fig, "dse_efficiency.png")


def main() -> None:
    _style()
    for fn in (
        hit_rate_per_workload,
        gap_closed,
        model_size_vs_hit_rate,
        surrogate_accuracy,
        pareto_front,
        dse_efficiency,
    ):
        fn()


if __name__ == "__main__":
    main()
