"""Linear probe: is physical state linearly readable from the (frozen) latents?

Probe is fit on TRAIN target-latents of the context window (k=0) -> [cos th, sin th, th_dot], then applied
to held-out test target latents z*_k and to predicted latents z_hat_k at horizon k.
Labels are evaluation-only and never enter the world model.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .metrics import circular_angle_error


def _labels(state: np.ndarray) -> np.ndarray:  # [..., 2] (theta, theta_dot)
    th, thd = state[..., 0], state[..., 1]
    return np.stack([np.cos(th), np.sin(th), thd], -1)


@torch.no_grad()
def _collect(model, loader, device):
    zt, mu, st = [], [], []
    model.eval()
    for batch in loader:
        out = model(batch["frames"].to(device), batch["actions"].to(device))
        zt.append(out["z_target"].cpu().numpy())
        mu.append(out["mu"].cpu().numpy())
        st.append(batch["eval_state"].numpy())
    return np.concatenate(zt), np.concatenate(mu), np.concatenate(st)


def run_linear_probe(model, train_loader, test_loader, device, horizons, alpha: float = 1.0) -> list[dict]:
    ztr, _, str_ = _collect(model, train_loader, device)
    zte, mute, ste = _collect(model, test_loader, device)
    sc = StandardScaler().fit(ztr[:, 0])
    reg = Ridge(alpha=alpha).fit(sc.transform(ztr[:, 0]), _labels(str_[:, 0]))
    rows = []

    def score(lat, state):
        p = reg.predict(sc.transform(lat))
        th_hat = np.arctan2(p[:, 1], p[:, 0])
        return (float(circular_angle_error(th_hat, state[:, 0]).mean()),
                float(np.abs(p[:, 2] - state[:, 1]).mean()))

    for h in [0] + list(horizons):
        a, v = score(zte[:, h], ste[:, h])
        rows.append({"source": "target_latent", "horizon": h, "angle_mae_rad": a, "ang_vel_mae_rad_s": v})
        if h > 0:
            a, v = score(mute[:, h - 1], ste[:, h])
            rows.append({"source": "predicted_latent", "horizon": h, "angle_mae_rad": a, "ang_vel_mae_rad_s": v})
    # reference: always predicting the train-mean label
    mean_lab = _labels(str_[:, 0]).mean(0)
    th0 = np.arctan2(mean_lab[1], mean_lab[0])
    rows.append({"source": "constant_mean_baseline", "horizon": 0,
                 "angle_mae_rad": float(circular_angle_error(np.full(len(ste), th0), ste[:, 0, 0]).mean()),
                 "ang_vel_mae_rad_s": float(np.abs(mean_lab[2] - ste[:, 0, 1]).mean())})
    return rows
