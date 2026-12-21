"""Cache-friendliness predictors.

All models take a LongTensor of history windows ``x`` with shape (batch, k, F): k LLC
accesses (oldest first, current last) times F categorical feature fields. They return one
logit per sample; logit >= 0 means "cache-friendly".

Raw PC ids are deliberately *not* an input of the main models: a PC in one program says
nothing about a PC in another, so on held-out workloads an embedding of raw PCs can only
memorise. The main models embed per-PC *behavioural* signatures (the OPTgen counter) instead;
``RawPCMLP`` exists only for the ablation that demonstrates this.
"""

from __future__ import annotations

import torch
from torch import nn


class FieldEmbedding(nn.Module):
    """One embedding table per categorical field, shared across history positions.

    Output (B, k, F*dim) is laid out field-major within each position, which the C++
    inference code reproduces exactly."""

    def __init__(self, cards: list[int], dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.tables = nn.ModuleList(nn.Embedding(c, dim) for c in cards)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([t(x[..., i]) for i, t in enumerate(self.tables)], dim=-1)


class MLPPolicyNet(nn.Module):
    """Model A: field embeddings of the whole history window, flattened, then a small MLP."""

    kind = "mlp"

    def __init__(
        self,
        cards: list[int],
        history: int = 8,
        emb_dim: int = 4,
        hidden: tuple[int, ...] = (32, 16),
    ) -> None:
        super().__init__()
        self.cards, self.history, self.hidden = list(cards), history, tuple(hidden)
        self.emb = FieldEmbedding(cards, emb_dim)
        layers: list[nn.Module] = []
        d = history * len(cards) * emb_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x).flatten(1)

    def forward(self, x: torch.Tensor, pcs: torch.Tensor | None = None) -> torch.Tensor:
        return self.mlp(self.features(x)).squeeze(-1)


class LSTMPolicyNet(nn.Module):
    """Model B: per-step field embeddings fed through a single-layer LSTM over the history;
    the last hidden state is mapped to the logit."""

    kind = "lstm"

    def __init__(
        self, cards: list[int], history: int = 8, emb_dim: int = 4, hidden: int = 32
    ) -> None:
        super().__init__()
        self.cards, self.history, self.hidden = list(cards), history, hidden
        self.emb = FieldEmbedding(cards, emb_dim)
        self.lstm = nn.LSTM(len(cards) * emb_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, pcs: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.lstm(self.emb(x))
        return self.out(h[:, -1]).squeeze(-1)


class PerceptronNet(nn.Module):
    """Hashed-perceptron style linear predictor (hardware variant).

    One scalar weight per (history position, field, value): the prediction is a sum of k*F
    table lookups plus a bias. After training the weights are quantised to small signed
    integers (see ``quantize.py``), so hardware needs only SRAM tables and an adder tree."""

    kind = "perceptron"

    def __init__(self, cards: list[int], history: int = 8) -> None:
        super().__init__()
        self.cards, self.history = list(cards), history
        total = sum(cards)
        field_off = torch.tensor([0, *torch.tensor(cards).cumsum(0)[:-1].tolist()])
        pos_off = torch.arange(history).unsqueeze(1) * total
        self.register_buffer("offset", pos_off + field_off.unsqueeze(0))  # (k, F)
        self.weights = nn.Embedding(history * total, 1)
        nn.init.zeros_(self.weights.weight)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, pcs: torch.Tensor | None = None) -> torch.Tensor:
        return self.weights(x + self.offset).sum(dim=(1, 2, 3)) + self.bias

    def table(self) -> torch.Tensor:
        """Weights as a (k, F, max_card) table, zero where a value does not exist."""
        k, total = self.history, sum(self.cards)
        flat = self.weights.weight.detach().view(k, total)
        out = torch.zeros(k, len(self.cards), max(self.cards))
        start = 0
        for f, c in enumerate(self.cards):
            out[:, f, :c] = flat[:, start : start + c]
            start += c
        return out


class RawPCMLP(MLPPolicyNet):
    """Ablation only: Model A plus an embedding of the (hashed) raw PC of the current access."""

    kind = "mlp_rawpc"

    def __init__(self, cards: list[int], history: int = 8, pc_buckets: int = 256, pc_dim: int = 8):
        super().__init__(cards, history)
        self.pc_buckets = pc_buckets
        self.pc_emb = nn.Embedding(pc_buckets, pc_dim)
        first = self.mlp[0]
        self.mlp[0] = nn.Linear(first.in_features + pc_dim, first.out_features)

    def forward(self, x: torch.Tensor, pcs: torch.Tensor | None = None) -> torch.Tensor:
        assert pcs is not None
        bucket = ((pcs * 2654435761) % (1 << 32)) >> 24  # 8-bit multiplicative hash
        z = torch.cat([self.features(x), self.pc_emb(bucket % self.pc_buckets)], dim=1)
        return self.mlp(z).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build(kind: str, cards: list[int], history: int = 8) -> nn.Module:
    if kind == "mlp":
        return MLPPolicyNet(cards, history)
    if kind == "lstm":
        return LSTMPolicyNet(cards, history)
    if kind == "perceptron":
        return PerceptronNet(cards, history)
    if kind == "mlp_rawpc":
        return RawPCMLP(cards, history)
    raise ValueError(f"unknown model kind {kind!r}")
