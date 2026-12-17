"""EMA target-encoder utilities (stop-gradient target branch)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


def build_ema_copy(module: nn.Module) -> nn.Module:
    """Copy of the online encoder; weights initialised from online, gradients frozen."""
    target = copy.deepcopy(module)
    for p in target.parameters():
        p.requires_grad_(False)
    return target


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """theta_bar <- tau * theta_bar + (1 - tau) * theta (call AFTER optimizer.step())."""
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(tau).add_(po.detach(), alpha=1.0 - tau)
    for bt, bo in zip(target.buffers(), online.buffers()):
        bt.copy_(bo)
