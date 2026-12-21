"""Model shapes, parameter counts and quantisation behaviour."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from beladynet.models import PerceptronNet, build, count_params
from beladynet.quantize import quantize_mlp, quantize_perceptron

CARDS = [9, 5, 7, 7, 5, 3]
K = 8


def _windows(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, c, size=(n, K)) for c in CARDS], axis=-1).astype(np.uint8)


@pytest.mark.parametrize("kind", ["mlp", "lstm", "perceptron", "mlp_rawpc"])
def test_one_logit_per_sample(kind: str) -> None:
    torch.manual_seed(0)
    model = build(kind, CARDS, K)
    x = torch.from_numpy(_windows(5)).long()
    out = model(x, torch.arange(5))
    assert out.shape == (5,) and out.dtype == torch.float32


def test_parameter_counts_are_tiny() -> None:
    # Embeddings: sum(cards) * 4 = 144; MLP: 192*32+32 + 32*16+16 + 16+1.
    assert count_params(build("mlp", CARDS, K)) == 144 + 6176 + 528 + 17
    assert count_params(build("perceptron", CARDS, K)) == K * sum(CARDS) + 1
    assert count_params(build("lstm", CARDS, K)) < 10_000


def test_perceptron_table_matches_forward() -> None:
    torch.manual_seed(0)
    model = PerceptronNet(CARDS, K)
    torch.nn.init.normal_(model.weights.weight)
    table = model.table().numpy()
    assert table.shape == (K, len(CARDS), max(CARDS))
    w = _windows(64)
    manual = table[np.arange(K)[None, :, None], np.arange(len(CARDS))[None, None, :], w].sum(
        axis=(1, 2)
    )
    expected = model(torch.from_numpy(w).long()).detach().numpy() - model.bias.item()
    np.testing.assert_allclose(manual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_perceptron_quantisation_range(bits: int) -> None:
    torch.manual_seed(0)
    model = PerceptronNet(CARDS, K)
    torch.nn.init.normal_(model.weights.weight)
    q = quantize_perceptron(model, bits)
    assert np.abs(q.table_q).max() <= 2 ** (bits - 1) - 1
    w = _windows(2000)
    ref = model(torch.from_numpy(w).long()).detach().numpy()
    agree = np.mean((q.logits(w) >= 0) == (ref >= 0))
    assert agree > (0.97 if bits >= 6 else 0.85)


def test_int8_mlp_tracks_float_model() -> None:
    torch.manual_seed(0)
    model = build("mlp", CARDS, K)
    w = _windows(4000)
    q = quantize_mlp(model, w[:1000])
    ref = model(torch.from_numpy(w).long()).detach().numpy()
    assert np.corrcoef(q.logits(w), ref)[0, 1] > 0.98
