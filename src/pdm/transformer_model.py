"""PyTorch Transformer encoder for Remaining Useful Life (RUL) from a window of sensor cycles.

    sensors (B, T=30, 14) ─► linear projection ─► + learned positional embedding
        ─► N x [ self-attention (multi-head) ─► feed-forward ]   (pre-norm, residual)
        ─► attention pooling over the 30 cycles (a learned query scores every cycle)
        ─► MLP head ─► RUL

Unlike the LSTM, which reads the cycles one after another, self-attention lets every cycle look
at every other cycle directly. The pooling weights show which recent cycles the model relied on,
which the dashboard uses as a per-engine explanation.
"""
from __future__ import annotations

import torch
from torch import nn


class RULTransformer(nn.Module):
    def __init__(self, n_features: int, window: int = 30, d_model: int = 64, heads: int = 4,
                 layers: int = 2, ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, 1)          # attention pooling: one score per cycle
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(32, 1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pooled vector (B, d), attention over cycles (B, T))."""
        h = self.proj(x) + self.pos[:, -x.size(1):]
        h = self.norm(self.encoder(h))
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return (w.unsqueeze(-1) * h).sum(1), w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.encode(x)
        return self.head(pooled).squeeze(-1)

    @torch.no_grad()
    def cycle_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Weight (sums to 1) the model gave each cycle of the window."""
        return self.encode(x)[1]
