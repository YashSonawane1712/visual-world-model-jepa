"""Collect per-run metric files into wide tables (mean/std over seeds)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["latent_mse", "nmse", "nll", "nll_scaled", "spearman_unc_err", "var_ratio", "cosine"]


def base_name(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def run_row(mdir: Path, horizons=(1, 3, 5, 10)) -> dict | None:
    hp = mdir / "horizon_metrics.csv"
    if not hp.exists():
        return None
    hm = pd.read_csv(hp).set_index("horizon")
    row = {"run": mdir.name, "group": base_name(mdir.name)}
    for h in horizons:
        if h in hm.index:
            for k in KEY + ["persistence_nmse", "calibration_gap"]:
                if k in hm.columns:
                    row[f"{k}@{h}"] = hm.loc[h, k]
    tj = mdir / "test_metrics.json"
    if tj.exists():
        j = json.loads(tj.read_text())
        row["params_trainable"] = j["params"]["trainable"]
        row["latency_ms_b1"] = j["latency"].get("batch_1", {}).get("ms_mean")
    pp = mdir / "probe_metrics.csv"
    if pp.exists():
        p = pd.read_csv(pp)
        for h in horizons:
            q = p[(p.source == "predicted_latent") & (p.horizon == h)]
            if len(q):
                row[f"probe_angle_mae@{h}"] = float(q.angle_mae_rad.iloc[0])
    return row


def aggregate_runs(results_dir: Path, run_names: list[str] | None = None) -> pd.DataFrame:
    mroot = Path(results_dir) / "metrics"
    dirs = [mroot / r for r in run_names] if run_names else sorted(d for d in mroot.iterdir() if d.is_dir())
    rows = [r for r in (run_row(d) for d in dirs if d.is_dir()) if r]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number]).columns
    g = df.groupby("group")
    mean, std, cnt = g[num].mean(), g[num].std(ddof=1).fillna(0.0), g.size().rename("n_seeds")  # sample std; 0 for single runs
    out = mean.add_suffix("_mean").join(std.add_suffix("_std")).join(cnt)
    return out.reset_index()
