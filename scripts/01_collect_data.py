import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 1: generate the Pendulum-v1 RGB dataset + episode-level split manifest."""
import argparse

from src.data.collect_episodes import collect_dataset
from src.utils.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.n_episodes=20")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    print("data written to", collect_dataset(cfg, overwrite=a.overwrite))
