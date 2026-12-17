"""Gaussian NLL / MSE multi-step objective and the variance-floor anti-collapse regulariser."""
from __future__ import annotations

import torch


def gaussian_nll_per_horizon(mu, logvar, target):
    """(1/2D) sum_j [exp(-l_j)(z*_j-mu_j)^2 + l_j], averaged over batch -> [K]."""
    return (0.5 * (torch.exp(-logvar) * (target - mu) ** 2 + logvar)).mean(dim=(0, 2))


def mse_per_horizon(mu, target):
    return ((target - mu) ** 2).mean(dim=(0, 2))


def variance_floor_loss(z: torch.Tensor, gamma: float, eps: float = 1e-4) -> torch.Tensor:
    """L_var = mean_j max(0, gamma - std_j)^2, std over the batch dimension."""
    if z.size(0) < 2:
        return z.new_zeros(())
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.relu(gamma - std).pow(2).mean()


def compute_loss(out: dict, train_cfg: dict) -> dict:
    mu, lv = out["mu"], out["logvar"]
    tgt = out["z_target"][:, 1:].detach()          # horizons 1..K (window 0 is the current context)
    K = mu.size(1)
    per_h = gaussian_nll_per_horizon(mu, lv, tgt) if lv is not None else mse_per_horizon(mu, tgt)
    lam = torch.full((K,), 1.0 / K, device=mu.device)          # lambda_k = 1/K
    loss_multi = (lam * per_h).sum()
    z = out["z_context"]
    l_var = variance_floor_loss(z, train_cfg["var_gamma"])
    total = loss_multi + (train_cfg["var_beta"] * l_var if train_cfg["use_var_reg"] else 0.0)
    return {"loss_total": total, "loss_multi": loss_multi, "loss_var": l_var,
            "per_horizon": per_h.detach(), "latent_std": z.detach().std(dim=0, unbiased=False).mean(),
            "mean_pred_var": (torch.exp(lv).mean().detach() if lv is not None else torch.zeros((), device=mu.device))}
