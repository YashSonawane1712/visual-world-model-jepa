"""Observation corruptions applied to the CONTEXT frames only (targets stay clean)."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F


def gaussian_noise(x: torch.Tensor, sigma: float, gen: torch.Generator) -> torch.Tensor:
    if sigma <= 0:
        return x
    eps = torch.randn(x.shape, generator=gen).to(x.device) * sigma   # CPU generator -> deterministic
    return (x + eps).clamp(0, 1)


def brightness(x: torch.Tensor, alpha: float, b: float) -> torch.Tensor:
    return (alpha * x + b).clamp(0, 1)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on [..., 3, H, W]; kernel radius = ceil(3 sigma)."""
    if sigma <= 0:
        return x
    r = math.ceil(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    shape = x.shape
    y = x.reshape(-1, 3, shape[-2], shape[-1])
    kh, kv = k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), kh, groups=3)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), kv, groups=3)
    return y.reshape(shape)


def build_conditions(eval_cfg: dict, seed: int) -> list[dict]:
    """List of {family, name, severity, fn}. fn(context[B,ctx,3,H,W]) -> corrupted context."""
    conds = [{"family": "clean", "name": "clean", "severity": 0.0, "fn": None}]
    for s in eval_cfg["noise_sigmas"]:
        # one fresh CPU generator per condition, advanced across batches -> deterministic evaluation
        gen = torch.Generator().manual_seed(seed + int(round(s * 1000)))
        conds.append({"family": "noise", "name": f"noise_sigma_{s:.2f}", "severity": float(s),
                      "fn": (lambda x, s=s, gen=gen: gaussian_noise(x, s, gen))})
    for a, b in eval_cfg["brightness"]:
        conds.append({"family": "brightness", "name": f"brightness_a{a}_b{b}", "severity": float(abs(a - 1) + abs(b)),
                      "fn": (lambda x, a=a, b=b: brightness(x, a, b)), "alpha": a, "b": b})
    for level, s in eval_cfg["blur_sigmas"].items():
        conds.append({"family": "blur", "name": f"blur_{level}", "severity": float(s),
                      "fn": (lambda x, s=s: gaussian_blur(x, s))})
    return conds
