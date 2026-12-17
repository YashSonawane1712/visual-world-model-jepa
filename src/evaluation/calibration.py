"""Uncertainty calibration: bin predictions by predicted variance, compare with empirical error."""
from __future__ import annotations

import numpy as np


def binned_calibration(mu, logvar, z, horizons, n_bins: int = 10) -> list[dict]:
    """Quantile bins over per-window mean predicted variance. A calibrated model has
    mean_pred_var ~= mean_sq_resid in every bin (ratio ~ 1)."""
    if logvar is None:
        return []
    rows = []
    for h in horizons:
        sq = ((z[:, h] - mu[:, h - 1]) ** 2).mean(-1)
        unc = np.exp(logvar[:, h - 1]).mean(-1)
        order = np.argsort(unc)
        gap, N = 0.0, len(order)
        for b, idx in enumerate(np.array_split(order, min(n_bins, N))):
            pv, ev = float(unc[idx].mean()), float(sq[idx].mean())
            gap += len(idx) * abs(np.log((pv + 1e-12) / (ev + 1e-12)))
            rows.append({"horizon": h, "bin": b, "n": int(len(idx)), "mean_pred_var": pv,
                         "mean_sq_resid": ev, "ratio": pv / (ev + 1e-12)})
        for r in rows[-min(n_bins, N):]:
            r["calibration_gap_abs_log_ratio"] = gap / N
    return rows
