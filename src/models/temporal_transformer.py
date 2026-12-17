"""Backbone B temporal module: Transformer encoder over frame tokens (last-token output)."""
from __future__ import annotations

import torch
import torch.nn as nn


class TransformerTemporal(nn.Module):
    def __init__(self, in_dim=128, width=128, depth=2, heads=4, context_frames=4, mlp_ratio=2.0):
        super().__init__()
        self.inp = nn.Linear(in_dim, width) if in_dim != width else nn.Identity()
        self.time = nn.Parameter(torch.zeros(1, context_frames, width))
        nn.init.trunc_normal_(self.time, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, int(width * mlp_ratio), dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # [B,T,D] -> [B,width]
        x = self.inp(h) + self.time[:, : h.size(1)]
        return self.norm(self.enc(x)[:, -1])
