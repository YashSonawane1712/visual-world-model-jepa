"""Backbone A temporal module: GRU over per-frame embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUTemporal(nn.Module):
    def __init__(self, in_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # [B,T,D] -> [B,D]
        out, _ = self.gru(h)
        return out[:, -1]
