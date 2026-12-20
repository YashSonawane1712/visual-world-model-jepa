import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 6: tables + figures from ACTUAL metric files only (missing inputs are skipped, never faked).

Collapsed runs (e.g. the no-variance-regulariser ablation) are listed in the tables but excluded
from the comparison plots, because their error scale is meaningless (targets are near-constant).
"""
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.aggregate import aggregate_runs, base_name
from src.utils.config import get_dir, load_config


def _read(p):
    return pd.read_csv(p) if p.exists() else None


def _meta(log_dir, run):
    p = log_dir / run / "run_metadata.json"
    if not p.exists():
        return {}
    j = json.loads(p.read_text())
    return {"stop": str(j.get("stop_reason", "")),
            "prob": j.get("config", {}).get("model", {}).get("predictor", {}).get("probabilistic", True)}


def main(cfg, main_run: str):
    res, log = get_dir(cfg, "results_dir"), get_dir(cfg, "log_dir")
    fig_dir, tab_dir, met = res / "figures", res / "tables", res / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True); tab_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted(d.name for d in met.iterdir() if d.is_dir() and (d / "horizon_metrics.csv").exists()) if met.exists() else []
    if not runs:
        print("No evaluated runs found; run scripts/04_evaluate.py first."); return
    seed_runs = [r for r in runs if re.search(r"_s\d+$", r)]   # e.g. default_s43: repeats of a configuration
    runs = [r for r in runs if r not in seed_runs]            # per-run plots show one curve per configuration
    meta = {r: _meta(log, r) for r in runs}
    collapsed = [r for r in runs if meta[r].get("stop", "").startswith("collapsed")]
    shown = [r for r in runs if r not in collapsed]
    cmap = plt.get_cmap("tab10")
    color = {r: cmap(i % 10) for i, r in enumerate(runs)}      # one fixed colour per run, in every figure
    if collapsed:
        print("Excluded from comparison plots (collapsed latents):", collapsed)

    agg = aggregate_runs(res)
    agg.to_csv(tab_dir / "table_ablation.csv", index=False)
    agg.to_csv(met / "ablation_metrics.csv", index=False)
    spec_cols = {"model": "group", "latent_mse@1": "latent_mse@1_mean", "latent_mse@5": "latent_mse@5_mean",
                 "latent_mse@10": "latent_mse@10_mean", "nmse@5": "nmse@5_mean", "nll@5": "nll@5_mean",
                 "uncertainty_error_rho@5": "spearman_unc_err@5_mean", "n_seeds": "n_seeds"}
    main_tab = agg[[c for c in spec_cols.values() if c in agg.columns]].rename(columns={v: k for k, v in spec_cols.items()})
    main_tab.to_csv(tab_dir / "table_main_results.csv", index=False)

    # Fig 2: sample frames (context window + future) from the first training episode
    try:
        import numpy as _np
        man = pd.read_csv(get_dir(cfg, "data_dir") / "manifests" / "episode_manifest.csv")
        row = man[man.split == "train"].iloc[0]
        z = _np.load(get_dir(cfg, "data_dir") / "raw" / row.file)
        t0 = 20
        idx = list(range(t0, t0 + 8))
        fig, ax = plt.subplots(1, 8, figsize=(12, 2.0))
        for a, i in zip(ax, idx):
            a.imshow(z["frames"][i]); a.axis("off")
            rel = i - t0 - 3
            a.set_title("o_t" if rel == 0 else f"o_t{rel:+d}", fontsize=8)
        for k, a in enumerate(ax[3:7]):
            a.text(0.5, -0.12, f"a={z['actions'][idx[3 + k]][0]:+.2f}", transform=a.transAxes, ha="center", fontsize=7)
        ax[0].set_ylabel("")
        fig.suptitle("Pendulum-v1 frames (64x64): context o_{t-3..t} then future frames; a = torque applied after each frame", fontsize=8)
        plt.tight_layout(); plt.savefig(fig_dir / "sample_frames.png", dpi=200); plt.close()
    except Exception as e:
        print("sample_frames skipped:", e)

    # Fig 3: training curves (two panels: NLL objective vs MSE objective; same colour per run, val solid / train dashed)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in runs:
        t, v = _read(log / r / "train_log.csv"), _read(log / r / "validation_log.csv")
        if t is None or v is None:
            continue
        a = ax[0] if meta[r].get("prob", True) else ax[1]
        lab = r + (" (collapsed)" if r in collapsed else "")
        a.plot(t.epoch, t.loss_multi, "--", color=color[r], alpha=.6)
        a.plot(v.epoch, v.loss_multi, "-", color=color[r], label=lab)
    ax[0].set_title("Probabilistic models: multi-step Gaussian NLL"); ax[1].set_title("Deterministic model: multi-step MSE")
    for a in ax:
        a.set_xlabel("epoch"); a.set_ylabel("loss (validation solid / train dashed)")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(fig_dir / "training_curves.png", dpi=200); plt.close()

    # Fig 4: horizon error (collapsed runs excluded)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for r in shown:
        h = pd.read_csv(met / r / "horizon_metrics.csv")
        ax[0].plot(h.horizon, h.nmse, marker="o", color=color[r], label=r)
        ax[1].plot(h.horizon, h.latent_mse, marker="o", color=color[r], label=r)
    h0 = pd.read_csv(met / (main_run if main_run in shown else shown[0]) / "horizon_metrics.csv")
    ax[0].plot(h0.horizon, h0.persistence_nmse, "k--", marker="x", label="persistence (predict z_t)")
    ax[0].set_ylabel("normalised latent MSE (MSE / target variance)"); ax[1].set_ylabel("latent MSE (model's own latent space)")
    for a in ax:
        a.set_xlabel("rollout horizon"); a.set_yscale("log"); a.set_xticks([1, 3, 5, 10])
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(fig_dir / "horizon_error.png", dpi=200); plt.close()

    # Fig 5: calibration (main run)
    cal = _read(met / main_run / "calibration_metrics.csv")
    if cal is not None and len(cal):
        plt.figure(figsize=(5, 5))
        for h, g in cal.groupby("horizon"):
            plt.loglog(g.mean_pred_var, g.mean_sq_resid, marker="o", label=f"h={h}")
        lim = [cal.mean_pred_var.min(), cal.mean_pred_var.max()]
        plt.plot(lim, lim, "k--", label="perfect calibration")
        plt.xlabel("mean predicted variance (bin)"); plt.ylabel("mean squared residual (bin)"); plt.legend(); plt.tight_layout()
        plt.savefig(fig_dir / "uncertainty_calibration.png", dpi=200); plt.close()

    # Fig 6: robustness (main run)
    rob = _read(met / main_run / "robustness_metrics.csv")
    if rob is not None:
        rob.to_csv(tab_dir / "table_robustness.csv", index=False)
        for fam in ("noise", "brightness", "blur"):
            sub = rob[(rob.family.isin([fam, "clean"])) & (rob.horizon.isin([1, 5])) & (rob.condition != "noise_sigma_0.00")]
            if sub.empty:
                continue
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            for h, g in sub.groupby("horizon"):
                g = g.sort_values("severity", kind="stable")
                ax[0].plot(range(len(g)), g.nmse, marker="o", label=f"h={h}")
                if g.spearman_unc_err.notna().any():
                    ax[1].plot(range(len(g)), g.spearman_unc_err, marker="o", label=f"h={h}")
            lab = list(g.condition)
            for a in ax:
                a.set_xticks(range(len(lab))); a.set_xticklabels(lab, rotation=45, ha="right", fontsize=7); a.legend()
            ax[0].set_ylabel("normalised latent MSE"); ax[1].set_ylabel("Spearman(pred. variance, error)")
            plt.tight_layout(); plt.savefig(fig_dir / f"robustness_{fam}.png", dpi=200); plt.close()

    # Fig 7: ablation comparison at h=5 (collapsed runs excluded, annotated values)
    col = "nmse@5_mean"
    if col in agg.columns:
        keep = agg[~agg.group.isin({base_name(r) for r in collapsed})].reset_index(drop=True)
        plt.figure(figsize=(7, 4))
        bars = plt.bar(keep.group, keep[col], yerr=keep.get("nmse@5_std"), color=[color.get(g, "gray") for g in keep.group], capsize=3)
        for b, v in zip(bars, keep[col]):
            plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        pers = keep.get("persistence_nmse@5_mean")
        if pers is not None and len(pers):
            plt.axhline(float(pers.iloc[0]), color="k", ls="--", lw=1, label="persistence baseline")
            plt.yscale("log"); plt.legend(fontsize=8)
        plt.xticks(rotation=45, ha="right"); plt.ylabel("normalised latent MSE @ h=5 (lower is better)")
        if collapsed:
            plt.title("collapsed runs excluded: " + ", ".join(collapsed), fontsize=8)
        plt.tight_layout(); plt.savefig(fig_dir / "ablation_comparison.png", dpi=200); plt.close()

    # Fig 8: probe
    pr = _read(met / main_run / "probe_metrics.csv")
    if pr is not None:
        plt.figure(figsize=(5, 4))
        for s, g in pr[pr.source != "constant_mean_baseline"].groupby("source"):
            plt.plot(g.horizon, g.angle_mae_rad, marker="o", label=s)
        const = pr[pr.source == "constant_mean_baseline"].angle_mae_rad
        if len(const):
            plt.axhline(float(const.iloc[0]), ls="--", c="k", label="constant baseline")
        plt.xlabel("horizon"); plt.ylabel("angle MAE (rad)"); plt.legend(); plt.tight_layout()
        plt.savefig(fig_dir / "latent_probe.png", dpi=200); plt.close()
    # Fig 9 + table: seed variation of the main configuration (seeds = main run + <main>_sNN runs)
    group = [main_run] + sorted(r for r in seed_runs if r.startswith(main_run + "_s"))
    if len(group) > 1:
        seed_of = lambda r: int(r.rsplit("_s", 1)[1]) if r != main_run else int(cfg["seed"])
        HM = {r: pd.read_csv(met / r / "horizon_metrics.csv").set_index("horizon") for r in group}
        hz = [h for h in (1, 3, 5, 10) if all(h in HM[r].index for r in group)]
        cols = ["nmse", "nll", "spearman_unc_err", "var_ratio"]
        rows = []
        for r in group:
            row = {"seed": seed_of(r)}
            for h in hz:
                for c in cols:
                    row[f"{c}@{h}"] = float(HM[r].loc[h, c])
            rows.append(row)
        tab = pd.DataFrame(rows)
        stats = pd.DataFrame([tab.drop(columns="seed").mean().rename("mean"), tab.drop(columns="seed").std(ddof=1).rename("std")]).reset_index().rename(columns={"index": "seed"})
        pd.concat([tab, stats], ignore_index=True).to_csv(tab_dir / "table_seeds.csv", index=False)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for k, (col, lab) in enumerate([("nmse", "normalised latent MSE"), ("var_ratio", "variance ratio r_h (ideal 1)")]):
            vals = np.array([[HM[r].loc[h, col] for h in hz] for r in group])
            for r, v in zip(group, vals):
                ax[k].plot(hz, v, marker="o", alpha=.55, label=f"seed {seed_of(r)}")
            ax[k].errorbar(hz, vals.mean(0), yerr=vals.std(0, ddof=1), color="k", marker="s", capsize=3, lw=1.5, label="mean +- sd")
            ax[k].set(xlabel="rollout horizon h", ylabel=lab, yscale="log", xticks=hz); ax[k].legend(fontsize=7)
        ax[1].axhline(1, color="k", ls="--", lw=.8)
        plt.tight_layout(); plt.savefig(fig_dir / "seed_variation.png", dpi=200); plt.close()
        print("seed table/figure written for runs:", group)
    print("figures ->", fig_dir, "| tables ->", tab_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--main-run", default=None, help="run name used for calibration/robustness/probe figures")
    a = ap.parse_args()
    c = load_config(a.config, a.set)
    main(c, a.main_run or c["run_name"])
