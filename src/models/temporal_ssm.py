"""OPTIONAL backbone C temporal module: small diagonal state-space (S4D-style) blocks.

Pure PyTorch, no extra libraries. This is a simple linear diagonal SSM (not the selective-scan
Mamba kernel); describe it as "S4D-style diagonal SSM" in the paper.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _DiagSSMBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.log_dt = nn.Parameter(torch.empty(d_model).uniform_(math.log(1e-2), math.log(1e-1)))
        self.log_A = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_model, 1))
        self.B = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.C = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.D = nn.Parameter(torch.ones(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 2 * d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B,T,d]
        dt = torch.exp(self.log_dt).unsqueeze(-1)              # [d,1]
        decay = torch.exp(-dt * torch.exp(self.log_A))         # [d,N] in (0,1)
        inp = dt * self.B                                      # [d,N]
        s = x.new_zeros(x.size(0), x.size(2), self.B.size(1))
        ys = []
        for t in range(x.size(1)):
            s = decay * s + inp * x[:, t].unsqueeze(-1)
            ys.append((s * self.C).sum(-1) + self.D * x[:, t])
        y = torch.stack(ys, 1)
        a, b = self.out(torch.nn.functional.gelu(y)).chunk(2, dim=-1)
        return self.norm(x + a * torch.sigmoid(b))


class SSMTemporal(nn.Module):
    def __init__(self, in_dim=128, width=128, depth=2, d_state=16):
        super().__init__()
        self.inp = nn.Linear(in_dim, width) if in_dim != width else nn.Identity()
        self.blocks = nn.ModuleList([_DiagSSMBlock(width, d_state) for _ in range(depth)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.inp(h)
        for b in self.blocks:
            x = b(x)
        return x[:, -1]
