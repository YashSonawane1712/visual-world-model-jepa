import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 3: train a model (any config)."""
import argparse

from src.training.train import train
from src.utils.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=2 seed=1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    print(train(load_config(a.config, a.set), resume=a.resume, device=a.device))
