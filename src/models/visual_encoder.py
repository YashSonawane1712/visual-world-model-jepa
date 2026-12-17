"""Backbone A frame encoder: small CNN (GroupNorm, so EMA copies need no BN buffers)."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNFrameEncoder(nn.Module):
    def __init__(self, out_dim: int = 128, widths=(32, 64, 128, 128), image_size: int = 64):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 4, 2, 1), nn.GroupNorm(8, w), nn.GELU()]
            c_in = w
        self.conv = nn.Sequential(*layers)
        final = image_size // (2 ** len(widths))
        self.fc = nn.Linear(c_in * final * final, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [N,3,H,W] in [0,1]
        x = (x - 0.5) / 0.5
        return self.fc(self.conv(x).flatten(1))
