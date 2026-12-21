"""The Python hardware-cost model must mirror the C++ feature hardware it describes."""

from __future__ import annotations

import re

from beladynet import hwcost, paths
from beladynet.dataset import HISTORY

HEADER = paths.ROOT / "cpp" / "include" / "beladynet" / "features.hpp"


def test_feature_params_match_cpp_header() -> None:
    text = HEADER.read_text()
    body = text[text.index("struct FeatureParams") :]
    body = body[: body.index("};")]
    cpp = {m[1]: int(m[2]) for m in re.finditer(r"\b(\w+)\s*=\s*(\d+);", body)}
    for name, value in hwcost.FEATURE_PARAMS.items():
        assert cpp[name] == value, name


def test_field_cardinalities_match_cpp_header() -> None:
    m = re.search(r"kFieldCard\s*=\s*\{([^}]*)\}", HEADER.read_text())
    assert m is not None
    assert [int(v) for v in m[1].split(",")] == hwcost.FIELD_CARDS
    assert hwcost.HISTORY == HISTORY


def test_perceptron_storage_scales_with_bits() -> None:
    kb = {b: hwcost.predictor_storage(f"perceptron_{b}bit", 289)["predictor_kb"] for b in (8, 6, 4)}
    assert kb[8] > kb[6] > kb[4] > 0
    assert kb[8] < 1.0  # a few hundred bytes: fits next to the LLC tag array
