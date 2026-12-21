"""Hardware-oriented compression of the predictors.

* ``quantize_mlp``: static post-training int8 quantisation of Model A. int8 embeddings,
  int8 weights with per-output-channel scales, int8 activations with static (calibrated)
  scales, int32 accumulation, float rescale + bias. ``QuantizedMLP.logits`` is the bit-exact
  reference of the C++ engine (same float32 expression, round-half-to-even).
* ``quantize_perceptron``: n-bit signed integer weights for the perceptron table.
* ``torch_dynamic_int8``: PyTorch's built-in dynamic quantisation (accuracy comparison only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .models import MLPPolicyNet, PerceptronNet

Q8 = 127


@dataclass
class QuantLayer:
    w_q: np.ndarray  # (out, in) int8 values
    w_scale: np.ndarray  # (out,) float32
    bias: np.ndarray  # (out,) float32
    in_scale: np.float32  # scale of this layer's int8 input activations


@dataclass
class QuantizedMLP:
    cards: list[int]
    history: int
    emb_q: list[np.ndarray]  # per field: (card, dim) int8 values
    emb_scale: np.float32
    layers: list[QuantLayer]

    def first_layer_input(self, windows: np.ndarray) -> np.ndarray:
        """int8 embedding lookup, laid out exactly like FieldEmbedding + flatten."""
        n, k, f = windows.shape
        parts = [self.emb_q[i][windows[:, :, i]] for i in range(f)]  # each (n, k, dim)
        return np.concatenate(parts, axis=2).reshape(n, -1).astype(np.int64)

    def logits(self, windows: np.ndarray, batch: int = 65536) -> np.ndarray:
        out = [self._logits(windows[s : s + batch]) for s in range(0, len(windows), batch)]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _logits(self, windows: np.ndarray) -> np.ndarray:
        a = self.first_layer_input(windows)
        y = None
        for i, layer in enumerate(self.layers):
            acc = a @ layer.w_q.astype(np.int64).T  # int32 range in practice
            y = acc.astype(np.float32) * (layer.w_scale * layer.in_scale) + layer.bias
            if i + 1 < len(self.layers):
                nxt = self.layers[i + 1].in_scale
                a = np.minimum(np.rint(np.maximum(y, np.float32(0)) / nxt), Q8).astype(np.int64)
        return y[:, 0]


def _sym_quant(x: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    return np.clip(np.rint(x / scale), -Q8, Q8).astype(np.int8)


def quantize_mlp(model: MLPPolicyNet, calib_windows: np.ndarray) -> QuantizedMLP:
    """Post-training static quantisation. Activation scales are calibrated layer by layer on
    ``calib_windows`` using the already-quantised upstream layers (so errors do not hide)."""
    model.eval()
    tables = [t.weight.detach().numpy().astype(np.float32) for t in model.emb.tables]
    emb_scale = np.float32(max(np.abs(t).max() for t in tables) / Q8)
    emb_q = [_sym_quant(t, emb_scale) for t in tables]
    linears = [m for m in model.mlp if isinstance(m, nn.Linear)]

    q = QuantizedMLP(model.cards, model.history, emb_q, emb_scale, [])
    in_scale = emb_scale
    a = q.first_layer_input(calib_windows)
    for i, lin in enumerate(linears):
        w = lin.weight.detach().numpy().astype(np.float32)
        w_scale = (np.abs(w).max(axis=1) / Q8).astype(np.float32)
        w_scale[w_scale == 0] = 1.0
        layer = QuantLayer(
            _sym_quant(w, w_scale[:, None]),
            w_scale,
            lin.bias.detach().numpy().astype(np.float32),
            np.float32(in_scale),
        )
        q.layers.append(layer)
        y = (a @ layer.w_q.astype(np.int64).T).astype(np.float32) * (
            layer.w_scale * layer.in_scale
        ) + layer.bias
        if i + 1 < len(linears):
            relu = np.maximum(y, 0)
            in_scale = np.float32(max(float(relu.max()), 1e-6) / Q8)
            a = np.minimum(np.rint(relu / in_scale), Q8).astype(np.int64)
    return q


@dataclass
class QuantizedPerceptron:
    cards: list[int]
    history: int
    table_q: np.ndarray  # (k, F, max_card) small signed integers
    bias_q: int
    bits: int

    def logits(self, windows: np.ndarray) -> np.ndarray:
        k, f = windows.shape[1], windows.shape[2]
        pos = np.arange(k)[None, :, None]
        fld = np.arange(f)[None, None, :]
        return (self.table_q[pos, fld, windows].sum(axis=(1, 2)) + self.bias_q).astype(np.float32)


def quantize_perceptron(model: PerceptronNet, bits: int) -> QuantizedPerceptron:
    """Symmetric n-bit quantisation of the weight table. Only the sign of the sum matters,
    so the scale itself never has to be stored in hardware. The bias is one register and is
    kept at 2*bits of precision."""
    table = model.table().numpy()
    bias = float(model.bias.detach())
    qmax = 2 ** (bits - 1) - 1
    scale = float(np.abs(table).max()) / qmax or 1.0
    table_q = np.clip(np.rint(table / scale), -qmax, qmax).astype(np.int32)
    bias_q = int(np.clip(np.rint(bias / scale), -(2 ** (2 * bits - 1)), 2 ** (2 * bits - 1) - 1))
    return QuantizedPerceptron(model.cards, model.history, table_q, bias_q, bits)


def torch_dynamic_int8(model: nn.Module) -> nn.Module:
    """PyTorch dynamic quantisation (int8 weights, activations quantised on the fly)."""
    torch.backends.quantized.engine = (
        "qnnpack"
        if "qnnpack" in torch.backends.quantized.supported_engines
        else torch.backends.quantized.engine
    )
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.LSTM}, dtype=torch.qint8)
