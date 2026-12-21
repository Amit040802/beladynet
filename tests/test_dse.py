"""Design-space exploration: space, latency/area models, Pareto utilities, agent helpers."""

from __future__ import annotations

import numpy as np
import pytest

from beladynet import dse
from beladynet.dse import DEFAULT, CacheConfig, hypervolume, latency, pareto_mask


def test_latency_model_is_anchored_at_default_hierarchy() -> None:
    assert latency("L1", 16, 4) == 4
    assert latency("L2", 64, 8) == 12
    assert latency("LLC", 256, 16) == 40
    assert latency("LLC", 1024, 16) > latency("LLC", 256, 16) > latency("LLC", 128, 16)
    assert DEFAULT.levels_spec() == "L1:16K:4:4,L2:64K:8:12,L3:256K:16:40"


def test_design_space_is_valid_and_contains_default() -> None:
    space = dse.design_space()
    assert len(space) == len({c.id for c in space}) == 1728
    assert DEFAULT in space
    for c in space:
        assert c.llc_kb > max(c.l1_kb, c.l2_kb)
    two_level = CacheConfig(16, 4, 0, 0, 512, 16, "srrip", True)
    assert two_level.levels_spec() == "L1:16K:4:4,L2:512K:16:57"


def test_pareto_mask_and_hypervolume() -> None:
    area = np.array([1.0, 2.0, 3.0, 2.5, 4.0])
    amat = np.array([10.0, 6.0, 5.0, 7.0, 5.0])
    assert pareto_mask(area, amat).tolist() == [True, True, True, False, False]
    # Front (1,10) (2,6) (3,5) w.r.t. ref (4, 11): 1*1 + 1*5 + 1*6 = 12.
    assert hypervolume(area, amat, (4.0, 11.0)) == pytest.approx(12.0)


def test_one_knob_neighbours() -> None:
    space = dse.design_space()
    agent = dse.DseAgent.__new__(dse.DseAgent)  # only the neighbour index is needed
    agent.groups = {}
    for c in space:
        for g in range(len(dse.KNOBS)):
            agent.groups.setdefault(agent._key(c, g), []).append(c)
    nbrs = agent._neighbours(DEFAULT)
    assert DEFAULT not in nbrs
    for n in nbrs:
        changed = [f for f in DEFAULT.__dataclass_fields__ if getattr(n, f) != getattr(DEFAULT, f)]
        assert any(set(changed) <= set(k) for k in dse.KNOBS)
    assert any(n.policy == "srrip" and n.llc_kb == DEFAULT.llc_kb for n in nbrs)


def test_surrogate_learns_a_smooth_function() -> None:
    space = dse.design_space()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(space), 200, replace=False)
    cfgs = [space[i] for i in idx]
    x = dse.encode(cfgs)
    target = (20 + 5 * x[:, 5] - 2 * x[:, 6] + 3 * x[:, 7])[:, None]  # (n, 1) "AMAT"
    s = dse.Surrogate(members=2, epochs=600).fit(cfgs, target)
    mu, sd = s.predict(cfgs)
    assert np.mean(np.abs(mu - target[:, 0]) / target[:, 0]) < 0.05
    assert (sd >= 0).all()
