"""Backbone B/C frame encoder: small Vision Transformer (8x8 patches -> 64 tokens + CLS)."""
from __future__ import annotations

import torch
import torch.nn as nn


class ViTFrameEncoder(nn.Module):
    def __init__(self, out_dim=128, image_size=64, patch=8, depth=4, heads=4, width=128, mlp_ratio=2.0):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, width, patch, patch)
        n = (image_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, int(width * mlp_ratio), dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, out_dim) if width != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,3,H,W]
        x = (x - 0.5) / 0.5
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        tok = torch.cat([self.cls.expand(tok.size(0), -1, -1), tok], 1) + self.pos
        tok = self.norm(self.blocks(tok))
        return self.proj(tok[:, 0])  # CLS token
