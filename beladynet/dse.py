"""Milestone 7: design-space exploration (DSE) with a PyTorch surrogate and an offline agent.

Design space: L1 size/assoc, optional L2 size/assoc, LLC size/assoc, LLC replacement policy
(LRU, SRRIP, Hawkeye rule, learned predictor) and inclusive vs non-inclusive (1,728 configs).
Objective: mean AMAT over the held-out test workloads (lower is better) vs silicon area.

Pipeline (``python -m beladynet.dse``):
  1. ground truth: every config is simulated once (cached in data/dse/), used *only* to score
     the surrogate and the search methods, never by the agent itself;
  2. surrogate: an ensemble of small MLPs trained on 300 random simulated configs predicts
     per-workload AMAT; error and speed-up are measured on the 1,428 unseen configs;
  3. agent: an offline tool-using loop (tools: area model, surrogate, simulator) proposes
     configs under an area budget, verifies the most promising ones with the simulator,
     retrains the surrogate on what it verified, and returns the verified Pareto front;
  4. comparison with random search under the same simulation budget (several seeds).

Models (documented simplifications, not CACTI):
  * latency  = anchor * sqrt(capacity / anchor capacity) * (1 + 0.1 * log2(assoc / anchor
    assoc)), anchored at the default hierarchy (L1 16K/4: 4, L2 64K/8: 12, LLC 256K/16: 40);
  * area     = SRAM bits (data + tag + valid/dirty + replacement state) * (1 + 5% per doubling
    of associativity for comparators/muxes) + feature/predictor storage for Hawkeye/learned,
    in KB-equivalents of SRAM.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config, paths
from .hwcost import Llc, feature_kb, predictor_storage
from .sim import Job, run_batch, to_frame

DSE_DIR = paths.DATA / "dse"
SIM_CACHE = DSE_DIR / "sims.csv"
SEED = 1234

POLICIES = ("lru", "srrip", "hawkeye", "learned")
L1_OPTIONS = ((16, 4), (16, 8), (32, 4), (32, 8))
L2_OPTIONS = ((0, 0), (64, 8), (64, 16), (128, 8), (128, 16))  # (0, 0) = no L2
LLC_OPTIONS = tuple(itertools.product((128, 256, 512, 1024), (8, 16, 32)))
ANCHORS = {"L1": (16, 4, 4), "L2": (64, 8, 12), "LLC": (256, 16, 40)}  # (KB, assoc, cycles)
LINE, ADDRESS_BITS, ASSOC_OVERHEAD = 64, 48, 0.05

N_TRAIN_CONFIGS = 300
ENSEMBLE = 5


# ---------------------------------------------------------------------------------------
# Design space, latency and area models
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheConfig:
    l1_kb: int
    l1_assoc: int
    l2_kb: int  # 0 = two-level hierarchy
    l2_assoc: int
    llc_kb: int
    llc_assoc: int
    policy: str
    inclusive: bool

    @property
    def id(self) -> str:
        l2 = f"L2-{self.l2_kb}K-{self.l2_assoc}_" if self.l2_kb else ""
        incl = "incl" if self.inclusive else "nine"
        llc = f"LLC-{self.llc_kb}K-{self.llc_assoc}"
        return f"L1-{self.l1_kb}K-{self.l1_assoc}_{l2}{llc}_{self.policy}_{incl}"

    def latencies(self) -> tuple[int, int, int]:
        l2 = latency("L2", self.l2_kb, self.l2_assoc) if self.l2_kb else 0
        return (
            latency("L1", self.l1_kb, self.l1_assoc),
            l2,
            latency("LLC", self.llc_kb, self.llc_assoc),
        )

    def levels_spec(self) -> str:
        l1, l2, llc = self.latencies()
        parts = [f"L1:{self.l1_kb}K:{self.l1_assoc}:{l1}"]
        if self.l2_kb:
            parts.append(f"L2:{self.l2_kb}K:{self.l2_assoc}:{l2}")
        parts.append(f"L{len(parts) + 1}:{self.llc_kb}K:{self.llc_assoc}:{llc}")
        return ",".join(parts)


DEFAULT = CacheConfig(16, 4, 64, 8, 256, 16, "lru", False)  # the experiment's hierarchy
# Design knobs the agent mutates one at a time.
KNOBS = (
    ("l1_kb", "l1_assoc"),
    ("l2_kb", "l2_assoc"),
    ("llc_kb", "llc_assoc"),
    ("policy",),
    ("inclusive",),
)


def latency(role: str, kb: int, assoc: int) -> int:
    ref_kb, ref_assoc, ref_lat = ANCHORS[role]
    lat = ref_lat * math.sqrt(kb / ref_kb) * (1 + 0.1 * math.log2(assoc / ref_assoc))
    return max(1, round(lat))


def design_space() -> list[CacheConfig]:
    space = []
    for (l1, a1), (l2, a2), (llc, a3), pol, incl in itertools.product(
        L1_OPTIONS, L2_OPTIONS, LLC_OPTIONS, POLICIES, (False, True)
    ):
        if llc <= max(l1, l2):  # every level must be larger than the one above it
            continue
        space.append(CacheConfig(l1, a1, l2, a2, llc, a3, pol, incl))
    return space


def _level_bits(kb: int, assoc: int, repl_bits: int) -> float:
    lines = kb * 1024 // LINE
    sets = lines // assoc
    tag = ADDRESS_BITS - int(math.log2(sets)) - int(math.log2(LINE)) + 2  # + valid + dirty
    return lines * (8 * LINE + tag + repl_bits) * (1 + ASSOC_OVERHEAD * math.log2(assoc))


@functools.cache
def _learned_variant() -> tuple[str, int]:
    variant = json.loads((paths.RESULTS / "headline.json").read_text())["chosen_variant"]
    params = (
        pd.read_csv(paths.RESULTS / "model_variants.csv")
        .set_index("variant")
        .loc[variant, "params"]
    )
    return variant, int(params)


@functools.cache
def area_kb(c: CacheConfig) -> float:
    """Silicon area proxy in KB-equivalents of SRAM (see module docstring)."""
    bits = _level_bits(c.l1_kb, c.l1_assoc, int(math.log2(c.l1_assoc)))
    if c.l2_kb:
        bits += _level_bits(c.l2_kb, c.l2_assoc, int(math.log2(c.l2_assoc)))
    repl = {"lru": int(math.log2(c.llc_assoc)), "srrip": 2, "hawkeye": 3, "learned": 3}[c.policy]
    bits += _level_bits(c.llc_kb, c.llc_assoc, repl)
    llc = Llc(c.llc_kb * 1024, c.llc_assoc, LINE)
    bits += feature_kb(c.policy, llc) * 1024 * 8
    if c.policy == "learned":
        bits += predictor_storage(*_learned_variant())["predictor_bits"]
    return bits / 8 / 1024


# ---------------------------------------------------------------------------------------
# Simulator tool (deterministic, cached per (config, workload))
# ---------------------------------------------------------------------------------------


class Simulator:
    """Runs configs through the C++ simulator on the target workloads, with a disk cache.
    ``calls`` counts configs requested by a search method (cache hits included), which is
    the simulation budget the method consumed."""

    def __init__(self, workloads: list[str]) -> None:
        self.workloads = workloads
        self.model = paths.MODELS / f"{_learned_variant()[0]}.txt"
        self.cache = pd.read_csv(SIM_CACHE) if SIM_CACHE.exists() else pd.DataFrame()
        self.calls = 0

    def _key(self) -> set:
        if self.cache.empty:
            return set()
        return set(zip(self.cache["config"], self.cache["workload"], strict=True))

    def run(self, configs: list[CacheConfig], count: bool = True) -> pd.DataFrame:
        """Per-config mean AMAT (and per-workload AMAT columns) for the given configs."""
        if count:
            self.calls += len(configs)
        done = self._key()
        jobs = []
        for c in configs:
            for w in self.workloads:
                if (c.id, w) not in done:
                    jobs.append(
                        Job.default(
                            w,
                            c.policy,
                            levels=c.levels_spec(),
                            inclusive=c.inclusive,
                            model=self.model if c.policy == "learned" else None,
                            extra={"config": c.id},
                        )
                    )
        if jobs:
            new = to_frame(run_batch(jobs))[
                ["config", "workload", "amat", "llc_hit_rate", "sim_seconds"]
            ]
            self.cache = pd.concat([self.cache, new], ignore_index=True)
            DSE_DIR.mkdir(parents=True, exist_ok=True)
            self.cache.to_csv(SIM_CACHE, index=False)  # full precision: cached == fresh
        ids = [c.id for c in configs]
        sub = self.cache[
            self.cache["config"].isin(ids) & self.cache["workload"].isin(self.workloads)
        ]
        wide = sub.pivot(index="config", columns="workload", values="amat")[self.workloads]
        wide["amat"] = wide.mean(axis=1)
        wide["sim_seconds"] = sub.groupby("config")["sim_seconds"].sum()
        return wide.loc[ids]


# ---------------------------------------------------------------------------------------
# Surrogate: ensemble of small MLPs, config features -> log AMAT per workload
# ---------------------------------------------------------------------------------------


def encode(configs: list[CacheConfig]) -> np.ndarray:
    rows = []
    for c in configs:
        lat = c.latencies()
        rows.append(
            [
                math.log2(c.l1_kb),
                math.log2(c.l1_assoc),
                float(c.l2_kb > 0),
                math.log2(c.l2_kb) if c.l2_kb else 0.0,
                math.log2(c.l2_assoc) if c.l2_kb else 0.0,
                math.log2(c.llc_kb),
                math.log2(c.llc_assoc),
                float(c.inclusive),
                *(float(c.policy == p) for p in POLICIES),
                *lat,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class SurrogateNet(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Surrogate:
    """Ensemble of ``ENSEMBLE`` MLPs; each member uses its own seed and its own 80/20
    train/validation split of the configs (early stopping on validation MSE). The spread of
    the members' predictions is the uncertainty estimate the agent uses."""

    def __init__(self, members: int = ENSEMBLE, epochs: int = 1500, patience: int = 150) -> None:
        self.members, self.epochs, self.patience = members, epochs, patience
        self.nets: list[SurrogateNet] = []

    def fit(self, configs: list[CacheConfig], amat: np.ndarray, seed: int = SEED) -> Surrogate:
        x = encode(configs)
        y = np.log(amat).astype(np.float32)  # (n, W)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        self.y_mu, self.y_sd = y.mean(0), y.std(0) + 1e-6
        xt = torch.from_numpy((x - self.mu) / self.sd)
        yt = torch.from_numpy((y - self.y_mu) / self.y_sd)
        self.nets = []
        for m in range(self.members):
            torch.manual_seed(seed + m)
            perm = np.random.default_rng(seed + m).permutation(len(x))
            n_val = max(1, len(x) // 5)
            val, tr = torch.from_numpy(perm[:n_val]), torch.from_numpy(perm[n_val:])
            net = SurrogateNet(x.shape[1], y.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            best, best_state, bad = float("inf"), None, 0
            for _ in range(self.epochs):
                net.train()
                opt.zero_grad()
                loss = nn.functional.mse_loss(net(xt[tr]), yt[tr])
                loss.backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = nn.functional.mse_loss(net(xt[val]), yt[val]).item()
                if v < best - 1e-5:
                    best, best_state, bad = (
                        v,
                        {k: t.clone() for k, t in net.state_dict().items()},
                        0,
                    )
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(best_state)
            self.nets.append(net)
        return self

    @torch.no_grad()
    def predict(self, configs: list[CacheConfig]) -> tuple[np.ndarray, np.ndarray]:
        """Mean AMAT over workloads: ensemble mean and ensemble standard deviation."""
        x = torch.from_numpy((encode(configs) - self.mu) / self.sd)
        preds = []
        for net in self.nets:
            log_amat = net(x).numpy() * self.y_sd + self.y_mu
            preds.append(np.exp(log_amat).mean(axis=1))
        p = np.stack(preds)
        return p.mean(0), p.std(0)


# ---------------------------------------------------------------------------------------
# Pareto utilities
# ---------------------------------------------------------------------------------------


def pareto_mask(area: np.ndarray, amat: np.ndarray) -> np.ndarray:
    """True for points not dominated in (area, AMAT), both minimised."""
    order = np.lexsort((amat, area))
    mask = np.zeros(len(area), dtype=bool)
    best = np.inf
    for i in order:
        if amat[i] < best - 1e-12:
            mask[i] = True
            best = amat[i]
    return mask


def hypervolume(area: np.ndarray, amat: np.ndarray, ref: tuple[float, float]) -> float:
    """2-D hypervolume (area x AMAT) dominated by the points, w.r.t. reference point ``ref``."""
    keep = (area <= ref[0]) & (amat <= ref[1])
    a, t = area[keep], amat[keep]
    m = pareto_mask(a, t)
    a, t = a[m], t[m]
    order = np.argsort(a)
    a, t = a[order], t[order]
    edges = np.append(a[1:], ref[0])
    return float(np.sum((edges - a) * (ref[1] - t)))


# ---------------------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------------------


class DseAgent:
    """Offline tool-using agent. Each round it (1) retrains the surrogate on everything it has
    verified, (2) proposes candidates: one-parameter mutations of its current Pareto designs
    plus random exploration, (3) drops candidates over the area budget (area tool), (4) ranks
    them by an optimistic surrogate estimate (mean - std), picking the best candidate per
    area band so the whole front is covered, and (5) verifies the picks with the simulator.
    Every step is logged, so a run reads like a transcript of tool calls."""

    def __init__(self, space: list[CacheConfig], sim: Simulator, budget: float, seed: int = SEED):
        self.space, self.sim, self.budget = space, sim, budget
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.area = {c.id: area_kb(c) for c in space}
        self.by_id = {c.id: c for c in space}
        self.log: list[dict] = []
        # Index configs by "everything except one design knob" for O(1) neighbour lookup.
        self.groups: dict[tuple, list[CacheConfig]] = {}
        for c in space:
            for g in range(len(KNOBS)):
                self.groups.setdefault(self._key(c, g), []).append(c)

    @staticmethod
    def _key(c: CacheConfig, knob: int) -> tuple:
        return (knob, *(getattr(c, f) for f in c.__dataclass_fields__ if f not in KNOBS[knob]))

    def _neighbours(self, c: CacheConfig) -> list[CacheConfig]:
        """Configs that differ from ``c`` in exactly one design knob (e.g. only the LLC)."""
        return [o for g in range(len(KNOBS)) for o in self.groups[self._key(c, g)] if o != c]

    def propose(self, known: dict[str, float], n_random: int = 150) -> list[CacheConfig]:
        ids = list(known)
        area = np.array([self.area[i] for i in ids])
        amat = np.array([known[i] for i in ids])
        front = [ids[i] for i in np.flatnonzero(pareto_mask(area, amat))]
        cands = {n.id for f in front for n in self._neighbours(self.by_id[f])}
        rand = self.rng.choice(len(self.space), size=min(n_random, len(self.space)), replace=False)
        cands |= {self.space[i].id for i in rand}
        return [
            self.by_id[i] for i in sorted(cands) if i not in known and self.area[i] <= self.budget
        ]

    def select(self, cands: list[CacheConfig], mu: np.ndarray, sd: np.ndarray, known: dict, k: int):
        """Best optimistic estimate in each of k equal-width area bands."""
        lcb = mu - sd
        areas = np.array([self.area[c.id] for c in cands])
        k_area = np.array([self.area[i] for i in known])
        k_amat = np.array(list(known.values()))
        lo = areas.min()
        edges = np.linspace(lo, self.budget, k + 1)
        picks: list[int] = []
        for b in range(k):
            in_band = np.flatnonzero((areas >= edges[b]) & (areas <= edges[b + 1]))
            in_band = [i for i in in_band if i not in picks]
            if not in_band:
                continue
            i = min(in_band, key=lambda j: lcb[j])
            # Only worth simulating if it could beat every verified design of no larger area.
            incumbent = k_amat[k_area <= areas[i]].min(initial=np.inf)
            if lcb[i] < incumbent:
                picks.append(i)
        for i in np.argsort(lcb):  # fill remaining slots with the globally most promising
            if len(picks) >= k:
                break
            if i not in picks:
                picks.append(int(i))
        return [cands[i] for i in picks]

    def run(
        self, initial: list[CacheConfig], rounds: int, per_round: int, verbose: bool = True
    ) -> dict:
        res = self.sim.run(initial)
        known = dict(zip(res.index, res["amat"], strict=True))
        self.log.append(
            {"round": 0, "tool": "simulate", "n": len(initial), "reason": "initial dataset"}
        )
        surrogate = None
        for r in range(1, rounds + 1):
            cfgs = [self.by_id[i] for i in known]
            amat_w = self.sim.run(cfgs, count=False)[self.sim.workloads].to_numpy()
            surrogate = Surrogate().fit(cfgs, amat_w, seed=self.seed + r)
            self.log.append({"round": r, "tool": "surrogate.fit", "n": len(cfgs)})
            cands = self.propose(known)
            self.log.append({"round": r, "tool": "area", "candidates_within_budget": len(cands)})
            if not cands:
                break
            mu, sd = surrogate.predict(cands)
            self.log.append({"round": r, "tool": "surrogate.predict", "n": len(cands)})
            picks = self.select(cands, mu, sd, known, per_round)
            pred = dict(zip([c.id for c in cands], mu, strict=True))
            out = self.sim.run(picks)
            best_before = min(
                (v for i, v in known.items() if self.area[i] <= self.budget), default=np.inf
            )
            for c in picks:
                known[c.id] = float(out.loc[c.id, "amat"])
            best_after = min(v for i, v in known.items() if self.area[i] <= self.budget)
            self.log.append(
                {
                    "round": r,
                    "tool": "simulate",
                    "verified": [
                        {
                            "config": c.id,
                            "area_kb": round(self.area[c.id], 2),
                            "predicted_amat": round(float(pred[c.id]), 3),
                            "simulated_amat": round(known[c.id], 3),
                        }
                        for c in picks
                    ],
                    "best_amat_within_budget": round(best_after, 3),
                    "improved": bool(best_after < best_before - 1e-9),
                }
            )
            if verbose:
                print(
                    f"  round {r}: {len(cands)} candidates, verified {len(picks)},"
                    f" best AMAT {best_after:.3f}"
                )
        return {"known": known, "surrogate": surrogate}


def best_within(
    known: dict[str, float], area: dict[str, float], budget: float
) -> tuple[str, float]:
    inside = {i: v for i, v in known.items() if area[i] <= budget}
    best = min(inside, key=inside.get)
    return best, inside[best]


# ---------------------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------------------


def run(exhaustive: bool = True) -> dict:
    torch.set_num_threads(1)  # tiny networks: one thread is fastest and fully deterministic
    exp = config.load()
    paths.ensure_dirs()
    space = design_space()
    sim = Simulator(list(exp.test))
    area = {c.id: area_kb(c) for c in space}
    budget = area[DEFAULT.id]
    rng = np.random.default_rng(SEED)
    print(
        f"design space: {len(space)} configs; area budget = default hierarchy = {budget:.1f} KB-eq"
    )

    # 1) ground truth (scoring only) ----------------------------------------------------------
    t0 = time.perf_counter()
    truth = sim.run(space, count=False) if exhaustive else None
    sweep_s = time.perf_counter() - t0
    if truth is not None:
        print(
            f"ground-truth sweep: {len(space)} configs x {len(sim.workloads)} workloads"
            f" in {sweep_s:.1f}s"
        )
        table = pd.DataFrame(
            [{"config": c.id, **asdict(c), "levels": c.levels_spec()} for c in space]
        )
        table["area_kb"] = table["config"].map(area)
        table = table.join(truth, on="config")
        table.to_csv(paths.RESULTS / "dse_configs.csv", index=False, float_format="%.5g")

    # 2) surrogate on N_TRAIN_CONFIGS random configs -----------------------------------------
    train_idx = rng.choice(len(space), size=N_TRAIN_CONFIGS, replace=False)
    train_cfg = [space[i] for i in train_idx]
    train_res = sim.run(train_cfg, count=False)
    t0 = time.perf_counter()
    surrogate = Surrogate().fit(train_cfg, train_res[sim.workloads].to_numpy())
    fit_s = time.perf_counter() - t0
    summary: dict = {
        "design_space": len(space),
        "workloads": sim.workloads,
        "area_budget_kb": budget,
    }
    if truth is not None:
        test_cfg = [c for i, c in enumerate(space) if i not in set(train_idx)]
        t0 = time.perf_counter()
        mu, sd = surrogate.predict(test_cfg)
        pred_s = time.perf_counter() - t0
        actual = truth.loc[[c.id for c in test_cfg], "amat"].to_numpy()
        err = np.abs(mu - actual) / actual
        rank = pd.Series(mu).rank().corr(pd.Series(actual).rank())
        sim_s_per_cfg = float(truth["sim_seconds"].mean())
        surr_s_per_cfg = pred_s / len(test_cfg)
        summary["surrogate"] = {
            "train_configs": N_TRAIN_CONFIGS,
            "test_configs": len(test_cfg),
            "ensemble_members": ENSEMBLE,
            "mape_pct": 100 * float(err.mean()),
            "median_ape_pct": 100 * float(np.median(err)),
            "p90_ape_pct": 100 * float(np.quantile(err, 0.9)),
            "r2": float(1 - np.sum((mu - actual) ** 2) / np.sum((actual - actual.mean()) ** 2)),
            "spearman": float(rank),
            "fit_seconds": fit_s,
            "simulator_cpu_seconds_per_config": sim_s_per_cfg,
            "surrogate_seconds_per_config": surr_s_per_cfg,
            "speedup": sim_s_per_cfg / surr_s_per_cfg,
        }
        pd.DataFrame(
            {
                "config": [c.id for c in test_cfg],
                "policy": [c.policy for c in test_cfg],
                "actual_amat": actual,
                "predicted_amat": mu,
                "predicted_std": sd,
            }
        ).to_csv(paths.RESULTS / "surrogate_predictions.csv", index=False, float_format="%.5g")
        s = summary["surrogate"]
        print(
            f"surrogate on {len(test_cfg)} unseen configs: MAPE {s['mape_pct']:.2f}%"
            f"  R2 {s['r2']:.3f}  Spearman {s['spearman']:.3f}  speed-up {s['speedup']:.0f}x"
        )

    # 3) agent (starts from the surrogate's training set) ------------------------------------
    rounds, per_round = 5, 8
    sim.calls = 0
    agent = DseAgent(space, sim, budget, seed=SEED)
    print(f"agent: {N_TRAIN_CONFIGS} initial configs + {rounds} rounds x {per_round} verifications")
    out = agent.run(train_cfg, rounds, per_round)
    agent_known = out["known"]
    agent_calls = sim.calls
    with open(paths.RESULTS / "dse_agent_log.jsonl", "w") as f:
        for entry in agent.log:
            f.write(json.dumps(entry) + "\n")

    # Random search with the same budget: the same initial dataset plus as many extra
    # simulations, drawn uniformly from the not-yet-simulated configs within the area budget
    # (the area model is analytic, so a random searcher can filter by it too).
    within = [c for c in space if area[c.id] <= budget]
    seen0 = {c.id for c in train_cfg}
    pool = [c for c in within if c.id not in seen0]
    extra = min(agent_calls - N_TRAIN_CONFIGS, len(pool))
    rand_idx = np.random.default_rng(SEED + 1).choice(len(pool), size=extra, replace=False)
    rand_res = sim.run(train_cfg + [pool[i] for i in rand_idx], count=False)
    rand_known = dict(zip(rand_res.index, rand_res["amat"], strict=True))
    init_best = best_within(
        {c.id: float(train_res.loc[c.id, "amat"]) for c in train_cfg}, area, budget
    )

    # surrogate only: trust the initial surrogate's pick without verification
    mu_all, _ = surrogate.predict(within)
    surr_pick = within[int(np.argmin(mu_all))]

    methods = {"agent": agent_known, "random_search": rand_known}
    default_amat = float(sim.run([DEFAULT], count=False)["amat"].iloc[0])
    summary["default_config"] = {"config": DEFAULT.id, "amat": default_amat, "area_kb": budget}
    summary["agent"] = {"rounds": rounds, "per_round": per_round, "simulator_calls": agent_calls}
    summary["initial_dataset"] = {
        "configs": N_TRAIN_CONFIGS,
        "within_budget": sum(area[c.id] <= budget for c in train_cfg),
        "best_config": init_best[0],
        "best_amat": init_best[1],
    }
    for name, known in methods.items():
        cid, amat = best_within(known, area, budget)
        summary[name] = {
            **summary.get(name, {}),
            "best_config": cid,
            "best_amat": amat,
            "best_area_kb": area[cid],
            "simulator_calls": len(known),
            "amat_reduction_vs_default_pct": 100 * (1 - amat / default_amat),
        }
    surr_true = float(sim.run([surr_pick], count=False)["amat"].iloc[0])
    summary["surrogate_only"] = {
        "config": surr_pick.id,
        "predicted_amat": float(mu_all.min()),
        "simulated_amat": surr_true,
        "simulator_calls": N_TRAIN_CONFIGS,
    }

    fronts = []
    if truth is not None:
        t_area = np.array([area[i] for i in truth.index])
        t_amat = truth["amat"].to_numpy()
        inside = t_area <= budget
        opt_i = np.flatnonzero(inside)[np.argmin(t_amat[inside])]
        ref = (budget, float(t_amat[inside].max()))
        hv_true = hypervolume(t_area, t_amat, ref)
        summary["optimum"] = {
            "config": truth.index[opt_i],
            "amat": float(t_amat[opt_i]),
            "area_kb": float(t_area[opt_i]),
            "simulator_calls": len(space),
        }
        for name, known in [
            *methods.items(),
            ("exhaustive", dict(zip(truth.index, t_amat, strict=True))),
        ]:
            ids = [i for i in known if area[i] <= budget]
            a = np.array([area[i] for i in ids])
            t = np.array([known[i] for i in ids])
            m = pareto_mask(a, t)
            for i in np.flatnonzero(m):
                fronts.append({"method": name, "config": ids[i], "area_kb": a[i], "amat": t[i]})
            if name in summary:
                summary[name]["hypervolume_ratio"] = hypervolume(a, t, ref) / hv_true
                summary[name]["regret_pct"] = 100 * (
                    summary[name]["best_amat"] / float(t_amat[opt_i]) - 1
                )
        summary["surrogate_only"]["regret_pct"] = 100 * (surr_true / float(t_amat[opt_i]) - 1)
        pd.DataFrame(fronts).to_csv(
            paths.RESULTS / "dse_pareto.csv", index=False, float_format="%.5g"
        )

        # 4) sample efficiency: small initial sets, agent vs random, several seeds -------------
        summary["efficiency"] = efficiency_study(space, sim, area, budget, float(t_amat[opt_i]))

    (paths.RESULTS / "dse_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(
        json.dumps(
            {k: summary[k] for k in ("agent", "random_search", "surrogate_only")},
            indent=2,
            default=float,
        )
    )
    explain(summary)
    return summary


def efficiency_study(
    space, sim, area, budget, optimum, seeds=(0, 1, 2, 3, 4), init=40, rounds=8, per_round=10
) -> dict:
    """Best AMAT found under the budget vs. number of simulations, agent vs random search."""
    rows = []
    within = [c for c in space if area[c.id] <= budget]
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        initial = [within[i] for i in rng.choice(len(within), size=init, replace=False)]
        agent = DseAgent(space, sim, budget, seed=1000 + s)
        agent.run(initial, rounds, per_round, verbose=False)
        # Replay the agent's verification order to get its best-so-far curve.
        seen = [c.id for c in initial]
        for entry in agent.log:
            if entry["tool"] == "simulate" and "verified" in entry:
                seen += [v["config"] for v in entry["verified"]]
        # Random search: same first `init` configs, then uniform draws within the budget.
        rest = [c.id for c in within if c.id not in set(seen[:init])]
        order = np.random.default_rng(2000 + s).permutation(len(rest))
        rand_seen = seen[:init] + [rest[i] for i in order[: len(seen) - init]]
        for method, ids in (("agent", seen), ("random_search", rand_seen)):
            amat = sim.run([agent.by_id[i] for i in ids], count=False)["amat"]
            best = np.inf
            for n, i in enumerate(ids, start=1):
                if area[i] <= budget:
                    best = min(best, float(amat.loc[i]))
                if n >= init and (n - init) % per_round == 0:
                    rows.append(
                        {
                            "seed": s,
                            "method": method,
                            "simulations": n,
                            "best_amat": best,
                            "regret_pct": 100 * (best / optimum - 1),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "dse_efficiency.csv", index=False, float_format="%.5g")
    final = df[df["simulations"] == df["simulations"].max()].groupby("method")["regret_pct"]
    return {
        "seeds": len(seeds),
        "initial": init,
        "rounds": rounds,
        "per_round": per_round,
        "simulations": int(df["simulations"].max()),
        "mean_final_regret_pct": final.mean().to_dict(),
        "found_optimum": df[df["simulations"] == df["simulations"].max()]
        .assign(hit=lambda d: d["regret_pct"] < 1e-6)
        .groupby("method")["hit"]
        .sum()
        .astype(int)
        .to_dict(),
    }


def explain(summary: dict) -> None:
    """Optional natural-language explanation of the result by an LLM; off by default."""
    if os.environ.get("BELADYNET_LLM_EXPLAIN") != "1":
        return
    from .llm import explain_dse

    text = explain_dse(summary)
    if text:
        out = DSE_DIR / "explanation.md"
        out.write_text(text)
        print(f"\nLLM explanation ({out}):\n{text}")


if __name__ == "__main__":
    run()
