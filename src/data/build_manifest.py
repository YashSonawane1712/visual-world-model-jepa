"""Episode-level train/val/test split + manifests."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.utils.config import get_dir
from src.utils.logging import write_json


def build_manifest(cfg: dict) -> pd.DataFrame:
    root = get_dir(cfg, "data_dir")
    raw = root / "raw"
    files = sorted(p for p in raw.glob("episode_*.npz") if not p.stem.endswith("_eval"))
    if not files:
        raise FileNotFoundError(f"No episodes in {raw}. Run scripts/01_collect_data.py first.")
    rows = []
    for p in files:
        with np.load(p) as z:
            rows.append({"episode_id": int(p.stem.split("_")[1]), "seed": int(z["seed"]),
                         "n_steps": int(z["n_steps"]), "file": p.name,
                         "eval_file": p.stem + "_eval.npz"})
    df = pd.DataFrame(rows).sort_values("episode_id").reset_index(drop=True)

    fr = cfg["data"]["split"]
    n = len(df)
    n_train, n_val = int(round(fr[0] * n)), int(round(fr[1] * n))
    perm = np.random.default_rng(cfg["seed"]).permutation(df["episode_id"].to_numpy())
    split_of = {}
    for i, e in enumerate(perm):
        split_of[int(e)] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    df["split"] = df["episode_id"].map(split_of)

    man = root / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    csv_path = man / "episode_manifest.csv"
    df.to_csv(csv_path, index=False)
    write_json({
        "global_seed": cfg["seed"], "fractions": fr, "n_episodes": n,
        "counts": df["split"].value_counts().to_dict(),
        "splits": {s: sorted(df.loc[df.split == s, "episode_id"].tolist()) for s in ("train", "val", "test")},
        "episode_manifest_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }, man / "split_manifest.json")
    return df
