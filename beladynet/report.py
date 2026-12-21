"""Renders README.md from docs/README.template.md and the files in results/.

Every number in the README comes from here: the template contains only ``{{name}}``
placeholders, and rendering fails if any placeholder is unknown, so a hand-typed or stale
number cannot slip in. Run ``beladynet readme`` (or ``make readme``) after the pipeline.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from . import config, paths
from .hwcost import FIELD_CARDS, HISTORY

TEMPLATE = paths.ROOT / "docs" / "README.template.md"
README = paths.ROOT / "README.md"


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(paths.RESULTS / name)


def _json(name: str) -> dict:
    return json.loads((paths.RESULTS / name).read_text())


def pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


class Context:
    def __init__(self) -> None:
        self.exp = config.load()
        self.head = _json("headline.json")
        self.chosen = self.head["chosen_variant"]
        self.gaps = _csv("gap_closed.csv")
        self.policy = _csv("policy_eval.csv")
        self.traces = _csv("trace_stats.csv").set_index("workload")
        self.dse = _json("dse_summary.json")
        self.values: dict[str, str] = {}

    def test_gap(self, policy: str) -> float:
        g = self.gaps[(self.gaps["scope"] == "ALL_TEST") & (self.gaps["policy"] == policy)]
        return float(g["gap_closed_pct"].iloc[0])

    # -- tables ---------------------------------------------------------------------------

    def policy_table(self) -> str:
        test = self.policy[self.policy["split"] == "test"]
        instr = self.traces.loc[list(self.exp.test), "instructions"].sum()
        rows = []
        names = [
            ("lru", "LRU"),
            ("random", "Random"),
            ("srrip", "SRRIP"),
            ("hawkeye", "Hawkeye-style rule (PC counter)"),
            (f"learned:{self.chosen}", f"**Learned: {self.chosen} (BeladyNet)**"),
            ("belady", "Belady / MIN (offline optimum)"),
        ]
        for key, label in names:
            sub = test[test["policy"] == key]
            hits = 1 - sub["llc_misses"].sum() / sub["llc_accesses"].sum()
            rows.append(
                {
                    "LLC policy": label,
                    "LLC hit rate": f"{hits:.3f}",
                    "LLC MPKI": f"{1000 * sub['llc_misses'].sum() / instr:.2f}",
                    "mean AMAT (cycles)": f"{sub['amat'].mean():.2f}",
                    "gap closed": pct(self.test_gap(key)),
                }
            )
        return md_table(pd.DataFrame(rows))

    def workload_table(self) -> str:
        ds = _csv("dataset_stats.csv").set_index("workload")
        base = self.policy.pivot(index="workload", columns="policy", values="llc_hit_rate")
        rows = []
        for w in [*self.exp.train, *self.exp.val, *self.exp.test]:
            t = self.traces.loc[w]
            rows.append(
                {
                    "workload": w,
                    "split": self.exp.split_of(w),
                    "memory accesses": f"{int(t['accesses']):,}",
                    "footprint (KB)": f"{t['footprint_kb']:,.0f}",
                    "LLC accesses": f"{int(ds.loc[w, 'llc_accesses']):,}",
                    "LRU hit rate": f"{base.loc[w, 'lru']:.3f}",
                    "Belady hit rate": f"{base.loc[w, 'belady']:.3f}",
                }
            )
        return md_table(pd.DataFrame(rows))

    def classification_table(self) -> str:
        m = _csv("classification_metrics.csv")
        m = m[m["split"] == "test"]
        names = {
            "majority_class": "majority class",
            "hawkeye_rule": "Hawkeye-style rule",
            "logistic_regression": "logistic regression (scikit-learn)",
            "mlp": "Model A: embeddings + MLP",
            "lstm": "Model B: embeddings + LSTM",
            "perceptron": "perceptron (float, before quantization)",
        }
        rows = [
            {
                "model": names[r["model"]],
                "params": f"{int(r['params']):,}",
                "accuracy": f"{r['accuracy']:.3f}",
                "precision": f"{r['precision']:.3f}",
                "recall": f"{r['recall']:.3f}",
                "F1": f"{r['f1']:.3f}",
            }
            for _, r in m.iterrows()
        ]
        return md_table(pd.DataFrame(rows))

    def variant_table(self) -> str:
        hw = _csv("hardware_cost.csv").set_index("variant")
        mv = _csv("model_variants.csv").set_index("variant")
        rows = []
        for v, r in mv.iterrows():
            h = hw.loc[v]
            sim = bool(r["simulated"])
            rows.append(
                {
                    "variant": f"**{v}**" if v == self.chosen else v,
                    "params": f"{int(r['params']):,}",
                    "weights (KB)": f"{h['predictor_kb']:.2f}",
                    "test accuracy": f"{r['test_accuracy']:.3f}",
                    "C++ = Python decisions": f"{100 * r['parity_decision_agreement']:.2f}%"
                    if sim
                    else "n/a (not exported)",
                    "test LLC hit rate": f"{h['test_llc_hit_rate']:.3f}" if sim else "-",
                    "test gap closed": pct(h["test_gap_closed_pct"]) if sim else "-",
                }
            )
        return md_table(pd.DataFrame(rows))

    def feature_hw_table(self) -> str:
        f = _csv("feature_hardware.csv")
        f["bytes"] = f["bytes"].map(lambda b: f"{b:,.0f}")
        f["entries"] = f["entries"].map(lambda e: f"{e:,}")
        return md_table(f.rename(columns={"bits_per_entry": "bits/entry"}))

    def gap_workload_table(self) -> str:
        abl = _csv("ablation_training_workloads.csv")
        abl6 = abl[(abl["variant"] == self.chosen) & (abl["train_set"] == "train+val")].iloc[0]
        rows = []
        for w in [*self.exp.test, "ALL_TEST"]:
            g = self.gaps[self.gaps["scope"] == w].set_index("policy")["gap_closed_pct"]
            col = "test_gap_closed_pct" if w == "ALL_TEST" else f"gap_closed_pct_{w}"
            rows.append(
                {
                    "held-out workload": "**all test workloads**" if w == "ALL_TEST" else w,
                    "SRRIP": pct(g["srrip"]),
                    "Hawkeye rule": pct(g["hawkeye"]),
                    f"Learned ({self.chosen})": pct(g[f"learned:{self.chosen}"]),
                    "Learned, 6 training workloads": pct(abl6[col]),
                }
            )
        return md_table(pd.DataFrame(rows))

    def training_ablation_table(self) -> str:
        a = _csv("ablation_training_workloads.csv")
        rows = [
            {
                "variant": r["variant"],
                "training workloads": f"{r['n_train_workloads']}"
                f" ({r['train_workloads'].replace(' ', ', ')})",
                "test accuracy": f"{r['test_accuracy']:.3f}",
                "test gap closed": pct(r["test_gap_closed_pct"]),
            }
            for _, r in a.iterrows()
        ]
        return md_table(pd.DataFrame(rows))

    def raw_pc_table(self) -> str:
        a = _csv("ablation_raw_pc.csv")
        a["test_accuracy"] = a["test_accuracy"].map(lambda x: f"{x:.3f}")
        return md_table(
            a.rename(columns={"split": "evaluation split", "test_accuracy": "test accuracy"})
        )

    def dse_table(self) -> str:
        d = self.dse
        rows = []
        for key, label in (
            ("random_search", "random search"),
            ("surrogate_only", "surrogate only (no verification)"),
            ("agent", "**surrogate-guided agent**"),
            ("optimum", "exhaustive (ground truth)"),
        ):
            r = d[key]
            amat = r.get("best_amat", r.get("simulated_amat", r.get("amat")))
            regret = r.get("regret_pct", 0.0)
            hv = r.get("hypervolume_ratio")
            rows.append(
                {
                    "method": label,
                    "simulator calls": f"{r['simulator_calls']:,}",
                    "best AMAT within budget": f"{amat:.2f}",
                    "above optimum": pct(regret, 2),
                    "Pareto hypervolume vs. true front": f"{hv:.3f}"
                    if hv is not None
                    else ("1.000" if key == "optimum" else "-"),
                }
            )
        return md_table(pd.DataFrame(rows))

    # -- scalars ----------------------------------------------------------------------------

    def build(self) -> dict[str, str]:
        v = self.values
        h, d, s = self.head, self.dse, self.dse["surrogate"]
        lp = f"learned:{self.chosen}"
        hw = _csv("hardware_cost.csv").set_index("variant")
        abl = _csv("ablation_training_workloads.csv")
        abl_c = abl[abl["variant"] == self.chosen].set_index("train_set")
        raw = _csv("ablation_raw_pc.csv")
        ds = _csv("dataset_stats.csv")
        mv = _csv("model_variants.csv").set_index("variant")
        summary = json.loads((paths.RESULTS / "training" / "summary.json").read_text())
        sel = _csv("model_selection.csv")
        feat_learned = hw.loc["mlp_fp32", "feature_kb"]
        feat_hawkeye = hw.loc["hawkeye (PC-counter rule)", "feature_kb"]
        llc_kb = int(self.exp.hierarchy.levels.split(",")[-1].split(":")[1].rstrip("Kk"))

        v.update(
            chosen=self.chosen,
            predictor_kb=f"{h['predictor_kb']:.2f}",
            predictor_bytes=f"{h['predictor_kb'] * 1024:.0f}",
            predictor_params=f"{h['predictor_params']:,}",
            gap_learned=pct(self.test_gap(lp)),
            gap_hawkeye=pct(self.test_gap("hawkeye")),
            gap_srrip=pct(self.test_gap("srrip")),
            gap_learned_6wl=pct(abl_c.loc["train+val", "test_gap_closed_pct"]),
            gap_learned_4wl_retrain=pct(abl_c.loc["train", "test_gap_closed_pct"]),
            hit_lru=f"{h['test_llc_hit_rate']['lru']:.3f}",
            hit_learned=f"{h['test_llc_hit_rate'][lp]:.3f}",
            hit_belady=f"{h['test_llc_hit_rate']['belady']:.3f}",
            amat_lru=f"{h['test_mean_amat']['lru']:.1f}",
            amat_learned=f"{h['test_mean_amat'][lp]:.1f}",
            amat_belady=f"{h['test_mean_amat']['belady']:.1f}",
            amat_reduction_learned=pct(
                100 * (1 - h["test_mean_amat"][lp] / h["test_mean_amat"]["lru"])
            ),
            test_accuracy=f"{h['test_accuracy']:.3f}",
            feature_kb_learned=f"{hw.loc['mlp_fp32', 'feature_kb']:.1f}",
            feature_kb_hawkeye=f"{hw.loc['hawkeye (PC-counter rule)', 'feature_kb']:.1f}",
            total_kb_chosen=f"{hw.loc[self.chosen, 'total_kb']:.1f}",
            pct_llc_chosen=pct(hw.loc[self.chosen, "pct_of_llc"]),
            llc_kb=str(llc_kb),
            lstm_kb=f"{hw.loc['lstm_fp32', 'predictor_kb']:.1f}",
            mlp_fp32_kb=f"{hw.loc['mlp_fp32', 'predictor_kb']:.1f}",
            mlp_int8_kb=f"{hw.loc['mlp_int8', 'predictor_kb']:.1f}",
            int8_acc_change=f"{-hw.loc['mlp_int8', 'accuracy_loss_pts']:+.3f}",
            p4_acc_loss=f"{hw.loc['perceptron_4bit', 'accuracy_loss_pts']:.2f}",
            gap_mlp_fp32=pct(hw.loc["mlp_fp32", "test_gap_closed_pct"]),
            gap_lstm=pct(hw.loc["lstm_fp32", "test_gap_closed_pct"]),
            gap_p8=pct(hw.loc["perceptron_8bit", "test_gap_closed_pct"]),
            gap_p4=pct(hw.loc["perceptron_4bit", "test_gap_closed_pct"]),
            raw_pc_by_workload=f"{raw.iloc[1]['test_accuracy']:.3f}",
            mlp_by_workload=f"{raw.iloc[0]['test_accuracy']:.3f}",
            raw_pc_random=f"{raw.iloc[3]['test_accuracy']:.3f}",
            mlp_random=f"{raw.iloc[2]['test_accuracy']:.3f}",
            feature_kb_delta=f"{feat_learned - feat_hawkeye:.1f}",
            n_lookups=str(HISTORY * len(FIELD_CARDS)),
            unconstrained_choice=sel.loc[sel["val_mean_gap_closed_pct"].idxmax(), "variant"],
            gap_unconstrained=pct(
                self.test_gap(
                    "learned:" + sel.loc[sel["val_mean_gap_closed_pct"].idxmax(), "variant"]
                )
            ),
            n_workloads=str(len(self.exp.workloads)),
            n_train=str(len(self.exp.train)),
            n_val=str(len(self.exp.val)),
            n_test=str(len(self.exp.test)),
            test_workloads=", ".join(self.exp.test),
            val_workloads=", ".join(self.exp.val),
            train_workloads=", ".join(self.exp.train),
            llc_accesses_total=f"{ds['llc_accesses'].sum() / 1e6:.1f}M",
            memory_accesses_total=f"{self.traces['accesses'].sum() / 1e6:.1f}M",
            max_parity_diff_fp32=f"{mv.loc['mlp_fp32', 'parity_max_abs_diff']:.1e}",
            parity_rows=f"{int(mv.loc['mlp_fp32', 'parity_rows']):,}",
            epochs_perceptron=str(summary["models"]["perceptron"]["best_epoch"]),
            levels=self.exp.hierarchy.levels,
            # DSE
            dse_space=f"{d['design_space']:,}",
            dse_budget=f"{d['area_budget_kb']:.0f}",
            dse_default_amat=f"{d['default_config']['amat']:.2f}",
            dse_best=d["optimum"]["config"],
            dse_best_amat=f"{d['optimum']['amat']:.2f}",
            dse_best_area=f"{d['optimum']['area_kb']:.0f}",
            dse_reduction=pct(d["agent"]["amat_reduction_vs_default_pct"]),
            dse_agent_calls=str(d["agent"]["simulator_calls"]),
            dse_agent_extra=str(d["agent"]["simulator_calls"] - d["initial_dataset"]["configs"]),
            dse_rounds=str(d["agent"]["rounds"]),
            dse_per_round=str(d["agent"]["per_round"]),
            dse_random_regret=pct(d["random_search"]["regret_pct"], 2),
            dse_agent_regret=pct(d["agent"]["regret_pct"], 2),
            dse_init_within=str(d["initial_dataset"]["within_budget"]),
            surr_train=str(s["train_configs"]),
            surr_test=f"{s['test_configs']:,}",
            surr_mape=pct(s["mape_pct"], 2),
            surr_p90=pct(s["p90_ape_pct"], 2),
            surr_r2=f"{s['r2']:.3f}",
            surr_spearman=f"{s['spearman']:.3f}",
            surr_members=str(s["ensemble_members"]),
            surr_sim_ms=f"{1000 * s['simulator_cpu_seconds_per_config']:.0f}",
            surr_us=f"{1e6 * s['surrogate_seconds_per_config']:.1f}",
            surr_speedup=f"{s['speedup']:,.0f}",
            eff_seeds=str(d["efficiency"]["seeds"]),
            eff_init=str(d["efficiency"]["initial"]),
            eff_sims=str(d["efficiency"]["simulations"]),
            eff_agent_found=str(d["efficiency"]["found_optimum"]["agent"]),
            eff_random_found=str(d["efficiency"]["found_optimum"]["random_search"]),
            eff_random_regret=pct(d["efficiency"]["mean_final_regret_pct"]["random_search"], 2),
            eff_agent_regret=pct(d["efficiency"]["mean_final_regret_pct"]["agent"], 2),
            # tables
            table_policies=self.policy_table(),
            table_workloads=self.workload_table(),
            table_classification=self.classification_table(),
            table_variants=self.variant_table(),
            table_feature_hw=self.feature_hw_table(),
            table_gap_workloads=self.gap_workload_table(),
            table_training_ablation=self.training_ablation_table(),
            table_raw_pc=self.raw_pc_table(),
            table_dse=self.dse_table(),
        )
        timings = paths.RESULTS / "pipeline_timings.json"
        if timings.exists():
            t = json.loads(timings.read_text())
            v["make_all_minutes"] = f"{t['total_seconds'] / 60:.1f}"
            v["make_all_threads"] = str(t["cpu_count"])
        return v


def render(template: str, values: dict[str, str]) -> str:
    missing = sorted(set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template)) - set(values))
    if missing:
        raise KeyError(f"README template placeholders without a results value: {missing}")
    return re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: values[m.group(1)], template)


def main() -> None:
    values = Context().build()
    text = render(TEMPLATE.read_text(encoding="utf-8"), values)
    README.write_bytes(text.encode("utf-8"))
    print(f"wrote {README.relative_to(paths.ROOT)} ({len(values)} values from results/)")


if __name__ == "__main__":
    main()
