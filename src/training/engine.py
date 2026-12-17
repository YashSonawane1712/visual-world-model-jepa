"""One-epoch train / validation loops."""
from __future__ import annotations

import math

import torch
from tqdm import tqdm

from src.losses.objectives import compute_loss


class NonFiniteLossError(RuntimeError):
    pass


def _to(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    # Only images and actions are ever moved to the model: no evaluation labels here.
    return batch["frames"].to(device, non_blocking=True), batch["actions"].to(device, non_blocking=True)


def _mean(acc: dict, n: int) -> dict:
    return {k: v / max(n, 1) for k, v in acc.items()}


def train_one_epoch(model, loader, optimizer, cfg, device, epoch: int) -> dict:
    tc = cfg["train"]
    model.train()
    acc, n = {"loss_total": 0.0, "loss_multi": 0.0, "loss_var": 0.0, "latent_std": 0.0, "mean_pred_var": 0.0}, 0
    max_steps = tc.get("max_steps_per_epoch")
    bar = tqdm(loader, desc=f"epoch {epoch}", leave=False, disable=not tc.get("progress", True))
    for step, batch in enumerate(bar):
        if max_steps and step >= max_steps:
            break
        frames, actions = _to(batch, device)
        out = model(frames, actions)
        losses = compute_loss(out, tc)
        if not math.isfinite(losses["loss_total"].item()):
            raise NonFiniteLossError(f"non-finite loss at epoch {epoch} step {step}")
        optimizer.zero_grad(set_to_none=True)
        losses["loss_total"].backward()
        if tc.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), tc["grad_clip"])
        optimizer.step()
        model.ema_update(tc["ema_tau"])               # EMA update AFTER the optimizer step
        for k in acc:
            acc[k] += float(losses[k].detach())
        n += 1
        bar.set_postfix(loss=f"{losses['loss_multi'].item():.4f}")
    return _mean(acc, n)


@torch.no_grad()
def evaluate_epoch(model, loader, cfg, device) -> dict:
    tc = cfg["train"]
    model.eval()
    acc, n = {"loss_total": 0.0, "loss_multi": 0.0, "loss_var": 0.0, "latent_std": 0.0, "mean_pred_var": 0.0}, 0
    for batch in loader:
        frames, actions = _to(batch, device)
        losses = compute_loss(model(frames, actions), tc)
        for k in acc:
            acc[k] += float(losses[k].detach())
        n += 1
    return _mean(acc, n)
