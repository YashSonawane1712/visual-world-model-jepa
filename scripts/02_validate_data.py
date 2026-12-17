import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 2: validate shapes, ranges, split leakage and torque/frame alignment."""
import argparse
import sys

import numpy as np
import pandas as pd

from src.env.pendulum_env import angle_diff, pendulum_next_state
from src.utils.config import get_dir, load_config


def main(cfg) -> int:
    root = get_dir(cfg, "data_dir")
    df = pd.read_csv(root / "manifests" / "episode_manifest.csv")
    S, errs = cfg["data"]["image_size"], []
    lo, hi = cfg["data"]["action_low"], cfg["data"]["action_high"]
    # split leakage
    if df["episode_id"].duplicated().any():
        errs.append("duplicate episode ids")
    print("split counts:", df["split"].value_counts().to_dict())
    e_ok, e_bad = [], []
    for r in df.itertuples():
        with np.load(root / "raw" / r.file) as z:
            fr, ac = z["frames"], z["actions"]
        with np.load(root / "raw" / r.eval_file) as z:
            th, thd = z["theta_eval"].astype(np.float64), z["theta_dot_eval"].astype(np.float64)
        T = ac.shape[0]
        if fr.shape != (T + 1, S, S, 3) or fr.dtype != np.uint8:
            errs.append(f"{r.file}: bad frame shape/dtype {fr.shape} {fr.dtype}")
        if ac.shape != (T, 1) or ac.min() < lo - 1e-6 or ac.max() > hi + 1e-6:
            errs.append(f"{r.file}: bad action shape/range")
        # alignment: eval state at t+1 must follow from state t and action a_t (not a_{t-1}/a_{t+1})
        nth, nthd = pendulum_next_state(th[:-1], thd[:-1], ac[:, 0])
        err_ok = float(np.mean(angle_diff(nth, th[1:])) + np.mean(np.abs(nthd - thd[1:])))
        if T > 2:
            wrong = pendulum_next_state(th[:-2], thd[:-2], ac[1:, 0])  # off-by-one actions
            err_bad = float(np.mean(angle_diff(wrong[0], th[1:-1])) + np.mean(np.abs(wrong[1] - thd[1:-1])))
        else:
            err_bad = 1.0
        (e_ok if err_ok < 1e-3 else e_bad).append(r.file)
        if err_ok >= err_bad:
            errs.append(f"{r.file}: alignment check failed (ok={err_ok:.2e}, off-by-one={err_bad:.2e})")
        if (fr.std(axis=0).mean() < 1e-3):
            errs.append(f"{r.file}: frames are constant")
    print(f"alignment verified on {len(e_ok)}/{len(df)} episodes (state_(t+1) = f(state_t, a_t))")
    for e in errs:
        print("FAIL:", e)
    print("VALIDATION", "PASSED" if not errs else "FAILED")
    return 0 if not errs else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    sys.exit(main(load_config(a.config, a.set)))
