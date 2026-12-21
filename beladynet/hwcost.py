"""Milestone 6: hardware storage cost of every predictor variant.

Two parts are costed separately:
  * predictor weights (depends on the variant: fp32 / int8 / n-bit perceptron),
  * feature-tracking hardware shared by Hawkeye-lite and every learned variant
    (PC counter table, sampled OPTgen, reuse history, stride and page tables).
The constants below mirror ``FeatureParams`` in cpp/include/beladynet/features.hpp
(tests/test_hwcost.py checks that they stay in sync).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pandas as pd
import torch

from . import config, paths

# Mirrors FeatureParams defaults in features.hpp.
FEATURE_PARAMS = {
    "pc_table_bits": 11,
    "optgen_sample_every": 4,
    "optgen_window_mult": 8,
    "reuse_window_mult": 2,
    "reuse_tag_bits": 10,
    "stride_table_bits": 8,
    "page_table_bits": 8,
}
HISTORY = 8
FIELD_CARDS = [9, 5, 7, 7, 5, 3]


@dataclass(frozen=True)
class Llc:
    size_bytes: int
    assoc: int
    line_size: int

    @property
    def lines(self) -> int:
        return self.size_bytes // self.line_size

    @property
    def sets(self) -> int:
        return self.lines // self.assoc


def parse_size(s: str) -> int:
    mult = {"K": 1024, "M": 1024 * 1024}.get(s[-1].upper(), 1)
    return int(s[:-1] if mult > 1 else s) * mult


def default_llc() -> Llc:
    h = config.load().hierarchy
    name, size, assoc, *_ = h.levels.split(",")[-1].split(":")
    return Llc(parse_size(size), int(assoc), h.line_size)


def feature_hardware(llc: Llc | None = None) -> pd.DataFrame:
    """Storage of the online feature-tracking structures (bits per entry are documented)."""
    llc = llc or default_llc()
    p = FEATURE_PARAMS
    a = llc.assoc
    sampled = math.ceil(llc.sets / p["optgen_sample_every"])
    window = p["optgen_window_mult"] * a
    occ_bits = math.ceil(math.log2(a + 1))
    rows = [
        ("PC counter table (3-bit OPTgen counter + 5-bit confidence)", 2 ** p["pc_table_bits"], 8),
        (
            f"OPTgen history ({sampled} sampled sets x {window}: 12b tag, 11b PC idx, 1b state)",
            sampled * window,
            24,
        ),
        (
            f"OPTgen occupancy vectors ({sampled} x {window} x {occ_bits}b)",
            sampled * window,
            occ_bits,
        ),
        (
            f"Reuse history ({llc.sets} sets x {p['reuse_window_mult'] * a} partial tags)",
            llc.sets * p["reuse_window_mult"] * a,
            p["reuse_tag_bits"],
        ),
        ("Stride table (per-PC last line, 16b + valid)", 2 ** p["stride_table_bits"], 17),
        ("Page table (16b tag + 9b timestamp + valid)", 2 ** p["page_table_bits"], 26),
        (
            "Feature history window registers",
            HISTORY,
            sum(math.ceil(math.log2(c)) for c in FIELD_CARDS),
        ),
    ]
    df = pd.DataFrame(rows, columns=["structure", "entries", "bits_per_entry"])
    df["bytes"] = df["entries"] * df["bits_per_entry"] / 8
    return df


def feature_kb(policy: str, llc: Llc | None = None) -> float:
    """Feature-tracking storage a policy needs: the Hawkeye rule reads only the OPTgen-trained
    PC counter; learned predictors need every structure; LRU/SRRIP/Random need none."""
    if policy not in ("hawkeye", "learned"):
        return 0.0
    hw = feature_hardware(llc)
    if policy == "hawkeye":
        hw = hw[hw["structure"].str.startswith(("PC counter", "OPTgen"))]
    return float(hw["bytes"].sum() / 1024)


def replacement_state_kb(policy: str, llc: Llc | None = None) -> float:
    """Per-line replacement metadata: LRU log2(A) bits, SRRIP 2 bits, RRIP-3 for predictors."""
    llc = llc or default_llc()
    bits = {
        "lru": math.ceil(math.log2(llc.assoc)),
        "srrip": 2,
        "random": 0,
        "hawkeye": 3,
        "learned": 3,
    }
    return llc.lines * bits[policy] / 8 / 1024


def _mlp_structure() -> dict[str, int]:
    """Counts of embedding values, weights, biases and output channels of the trained MLP."""
    sd = torch.load(paths.MODELS / "mlp.pt", map_location="cpu", weights_only=False)["state_dict"]
    emb = sum(v.numel() for k, v in sd.items() if k.startswith("emb."))
    weights = sum(v.numel() for k, v in sd.items() if k.startswith("mlp.") and k.endswith("weight"))
    biases = sum(v.numel() for k, v in sd.items() if k.startswith("mlp.") and k.endswith("bias"))
    layers = sum(1 for k in sd if k.startswith("mlp.") and k.endswith("weight"))
    return {"emb": emb, "weights": weights, "biases": biases, "channels": biases, "layers": layers}


def predictor_storage(variant: str, params: int) -> dict[str, float]:
    """Bits needed to store the predictor's parameters in hardware."""
    if variant.endswith("fp32"):
        bits = 32 * params
    elif variant == "mlp_int8":
        s = _mlp_structure()
        # int8 embeddings + weights, int32 biases, 16-bit per-channel weight scales,
        # one 16-bit activation scale per layer.
        bits = (
            8 * (s["emb"] + s["weights"]) + 32 * s["biases"] + 16 * s["channels"] + 16 * s["layers"]
        )
    elif variant.startswith("perceptron_"):
        n = int(re.search(r"(\d+)bit", variant).group(1))
        bits = n * (params - 1) + 2 * n  # weight table + one wider bias register
    elif variant.endswith("torch_dynamic_int8"):
        bits = 8 * params + 64 * 8  # int8 weights (+ fp32 bias/scales, approximated)
    elif variant == "hawkeye":
        bits = 0
    else:
        raise ValueError(variant)
    return {"predictor_bits": bits, "predictor_kb": bits / 8 / 1024}


def build_table() -> pd.DataFrame:
    """Joins storage, accuracy and simulated hit rate for every variant."""
    llc = default_llc()
    feat_kb = feature_hardware(llc)["bytes"].sum() / 1024
    variants = pd.read_csv(paths.RESULTS / "model_variants.csv")
    gaps = pd.read_csv(paths.RESULTS / "gap_closed.csv")
    test = gaps[gaps["scope"] == "ALL_TEST"].set_index("policy")
    fp32_acc = {
        "mlp": variants.set_index("variant").loc["mlp_fp32", "test_accuracy"],
        "lstm": variants.set_index("variant").loc["lstm_fp32", "test_accuracy"],
    }

    rows = [
        {
            "variant": "hawkeye (PC-counter rule)",
            "params": 0,
            "predictor_kb": 0.0,
            "feature_kb": feature_kb("hawkeye", llc),
            "test_accuracy": float("nan"),
            "accuracy_loss_pts": float("nan"),
            "test_llc_hit_rate": test.loc["hawkeye", "llc_hit_rate"],
            "test_gap_closed_pct": test.loc["hawkeye", "gap_closed_pct"],
        }
    ]
    for _, v in variants.iterrows():
        base = "lstm" if v["variant"].startswith("lstm") else "mlp"
        ref = (
            fp32_acc[base]
            if not v["variant"].startswith("perceptron")
            else variants.set_index("variant").loc["perceptron_8bit", "test_accuracy"]
        )
        pol = f"learned:{v['variant']}"
        rows.append(
            {
                "variant": v["variant"],
                "params": int(v["params"]),
                "predictor_kb": v["predictor_kb"],
                "feature_kb": feat_kb,
                "test_accuracy": v["test_accuracy"],
                "accuracy_loss_pts": 100 * (ref - v["test_accuracy"]),
                "test_llc_hit_rate": test.loc[pol, "llc_hit_rate"]
                if pol in test.index
                else float("nan"),
                "test_gap_closed_pct": test.loc[pol, "gap_closed_pct"]
                if pol in test.index
                else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    df["total_kb"] = df["predictor_kb"] + df["feature_kb"]
    df["pct_of_llc"] = 100 * df["total_kb"] * 1024 / llc.size_bytes
    df.to_csv(paths.RESULTS / "hardware_cost.csv", index=False, float_format="%.4f")
    fh = feature_hardware(llc)
    fh.to_csv(paths.RESULTS / "feature_hardware.csv", index=False, float_format="%.1f")
    repl = pd.DataFrame(
        [
            {"policy": p, "replacement_state_kb": replacement_state_kb(p, llc)}
            for p in ("lru", "srrip", "hawkeye", "learned")
        ]
    )
    repl.to_csv(paths.RESULTS / "replacement_state.csv", index=False, float_format="%.3f")
    print(df.round(3).to_string(index=False))
    print(f"\nfeature hardware breakdown ({feat_kb:.2f} KB):")
    print(fh.to_string(index=False))
    return df


if __name__ == "__main__":
    build_table()
