"""Collect recursive-rollout predictions on a loader (optionally with corrupted context)."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def collect_predictions(model, loader, device, corrupt_fn=None) -> dict:
    """Returns numpy arrays: mu [N,K,D], logvar [N,K,D] or None, z_target [N,K+1,D]."""
    model.eval()
    mus, lvs, zts = [], [], []
    for batch in loader:
        frames, actions = batch["frames"].to(device), batch["actions"].to(device)
        ctx = None
        if corrupt_fn is not None:
            ctx = corrupt_fn(frames[:, : model.context_frames])
        out = model(frames, actions, context_frames=ctx)
        mus.append(out["mu"].cpu().numpy())
        zts.append(out["z_target"].cpu().numpy())
        if out["logvar"] is not None:
            lvs.append(out["logvar"].cpu().numpy())
    return {"mu": np.concatenate(mus), "logvar": np.concatenate(lvs) if lvs else None,
            "z_target": np.concatenate(zts)}
