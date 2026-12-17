"""Full evaluation of one checkpoint: horizons, calibration, robustness, probe, cost.

Model selection / variance rescaling use VALIDATION data only; the chosen split (default: test)
is evaluated once with no tuning.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import PendulumWindowDataset
from src.evaluation.calibration import binned_calibration
from src.evaluation.linear_probe import run_linear_probe
from src.evaluation.metrics import fit_variance_scale, horizon_metrics
from src.evaluation.robustness import build_conditions
from src.evaluation.rollout import collect_predictions
from src.utils.checkpoint import load_model_from_checkpoint, pick_device, sha256_file
from src.utils.config import get_dir
from src.utils.logging import collect_env_info, get_logger, write_json


@torch.no_grad()
def measure_latency(model, device, cfg: dict, K: int = 5) -> dict:
    lc, ctx, S = cfg["eval"]["latency"], model.context_frames, cfg["data"]["image_size"]
    res = {}
    model.eval()
    for bs in lc["batch_sizes"]:
        x = torch.rand(bs, ctx, 3, S, S, device=device)
        a = torch.zeros(bs, K, 1, device=device)

        def once():
            z = model.encode_context(x)
            model.rollout(z, a)
            if device.type == "cuda":
                torch.cuda.synchronize()
        for _ in range(lc["warmup"]):
            once()
        ts = []
        for _ in range(lc["reps"]):
            t0 = time.perf_counter()
            once()
            ts.append((time.perf_counter() - t0) * 1000)
        res[f"batch_{bs}"] = {"ms_mean": float(np.mean(ts)), "ms_std": float(np.std(ts)),
                              "warmup": lc["warmup"], "reps": lc["reps"]}
    res["hardware"] = (torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    res["rollout_K"] = K
    return res


def evaluate_checkpoint(checkpoint: str | Path, split: str = "test", device: str | None = None,
                        out_dir: str | Path | None = None, robustness: bool = True,
                        probe: bool | None = None, overrides_eval: dict | None = None) -> dict:
    log = get_logger()
    dev = pick_device(device)
    model, cfg, ckpt = load_model_from_checkpoint(checkpoint, dev)
    if overrides_eval:
        cfg["eval"].update(overrides_eval)
    ev, name = cfg["eval"], cfg["run_name"]
    out = Path(out_dir) if out_dir else get_dir(cfg, "results_dir") / "metrics" / name
    out.mkdir(parents=True, exist_ok=True)
    Kmax, hs, bs = ev["max_horizon"], ev["horizons"], ev["batch_size"]
    stride = cfg["data"]["window_stride_eval"]

    def loader(sp, return_eval=False):
        ds = PendulumWindowDataset(cfg, sp, Kmax, stride, return_eval)
        return DataLoader(ds, bs, shuffle=False, num_workers=0)

    log.info(f"[{name}] collecting clean predictions (val for variance scale, {split} for reporting)")
    val = collect_predictions(model, loader("val"), dev)
    tst = collect_predictions(model, loader(split), dev)
    scale = fit_variance_scale(val["mu"], val["logvar"], val["z_target"], hs)

    hm = pd.DataFrame(horizon_metrics(tst["mu"], tst["logvar"], tst["z_target"], hs, scale))
    cal_rows = binned_calibration(tst["mu"], tst["logvar"], tst["z_target"], hs, ev["calibration_bins"])
    cal = pd.DataFrame(cal_rows)
    if len(cal):
        gap = cal.groupby("horizon")["calibration_gap_abs_log_ratio"].first()
        hm["calibration_gap"] = hm["horizon"].map(gap)
    hm.insert(0, "run", name)
    hm.to_csv(out / "horizon_metrics.csv", index=False)
    cal.to_csv(out / "calibration_metrics.csv", index=False)

    if robustness:
        rows = []
        for c in build_conditions(ev, cfg["seed"]):
            pr = collect_predictions(model, loader(split), dev, c["fn"])
            for r in horizon_metrics(pr["mu"], pr["logvar"], pr["z_target"], hs, scale):
                rows.append({"run": name, "family": c["family"], "condition": c["name"],
                             "severity": c["severity"], **r})
        pd.DataFrame(rows).to_csv(out / "robustness_metrics.csv", index=False)

    do_probe = ev["probe"]["enabled"] if probe is None else probe
    if do_probe:
        pr = run_linear_probe(model, loader("train", True), loader(split, True), dev, hs, ev["probe"]["alpha"])
        pd.DataFrame(pr).assign(run=name).to_csv(out / "probe_metrics.csv", index=False)

    summary = {"run": name, "split": split, "checkpoint": str(checkpoint),
               "checkpoint_sha256": sha256_file(checkpoint), "epoch_of_checkpoint": ckpt.get("epoch"),
               "params": model.count_parameters(), "latency": measure_latency(model, dev, cfg),
               "variance_scale_fit_on_val": {str(k): v for k, v in scale.items()},
               "horizon_metrics": hm.to_dict(orient="records"), "env": collect_env_info()}
    write_json(summary, out / "test_metrics.json")
    if name == "default" and out_dir is None:  # mirror main run to the paths named in the blueprint
        import shutil
        for f in ("test_metrics.json", "horizon_metrics.csv", "robustness_metrics.csv",
                  "calibration_metrics.csv", "probe_metrics.csv"):
            if (out / f).exists():
                shutil.copy(out / f, out.parent / f)
    log.info(f"[{name}] wrote metrics to {out}")
    return summary
