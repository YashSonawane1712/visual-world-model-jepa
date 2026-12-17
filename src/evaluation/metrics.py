"""Numpy metrics computed from collected predictions (mu, logvar, z_target)."""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats


def circular_angle_error(theta_hat: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """|atan2(sin(d), cos(d))| with d = theta_hat - theta (handles +-pi wrap)."""
    d = theta_hat - theta
    return np.abs(np.arctan2(np.sin(d), np.cos(d)))


def _corr(fn, a, b) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(fn(a, b)[0])


def fit_variance_scale(mu, logvar, z, horizons) -> dict[int, float]:
    """Scalar variance rescaling s_h = mean(resid^2 / sigma^2), meant to be fit on VALIDATION data."""
    if logvar is None:
        return {}
    return {h: float(np.mean((z[:, h] - mu[:, h - 1]) ** 2 / np.exp(logvar[:, h - 1]))) for h in horizons}


def horizon_metrics(mu, logvar, z, horizons, var_scale: dict | None = None) -> list[dict]:
    """mu, logvar: [N,K,D]; z: [N,K+1,D] (index k = target window k). Metrics per horizon."""
    rows = []
    for h in horizons:
        m, t = mu[:, h - 1], z[:, h]
        r = t - m
        sq = r ** 2
        mse = float(sq.mean())
        t_var = float(t.var(axis=0).mean()) + 1e-12
        persist = float(((t - z[:, 0]) ** 2).mean())
        cos = (m * t).sum(-1) / (np.linalg.norm(m, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-8)
        row = {"horizon": h, "n_windows": int(len(m)), "latent_mse": mse,
               "latent_mae": float(np.abs(r).mean()), "cosine": float(cos.mean()),
               "nmse": mse / t_var, "persistence_mse": persist, "persistence_nmse": persist / t_var,
               "nll": np.nan, "nll_scaled": np.nan, "spearman_unc_err": np.nan,
               "pearson_unc_err": np.nan, "var_ratio": np.nan, "mean_pred_var": np.nan}
        if logvar is not None:
            lv = logvar[:, h - 1]
            var = np.exp(lv)
            unc, err = var.mean(-1), sq.mean(-1)
            row.update(nll=float((0.5 * (sq / var + lv)).mean()),
                       spearman_unc_err=_corr(stats.spearmanr, unc, err),
                       pearson_unc_err=_corr(stats.pearsonr, unc, err),
                       var_ratio=float((sq / var).mean()), mean_pred_var=float(var.mean()))
            if var_scale and h in var_scale:
                s = var_scale[h]
                row["nll_scaled"] = float((0.5 * (sq / (s * var) + lv + np.log(s))).mean())
        rows.append(row)
    return rows
