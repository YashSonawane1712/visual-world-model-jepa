import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 4: evaluate a checkpoint on the held-out TEST split (run once, after model selection)."""
import argparse

from src.evaluation.evaluate import evaluate_checkpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    from src.utils.config import resolve_path
    s = evaluate_checkpoint(resolve_path(a.checkpoint), a.split, a.device, a.out_dir,
                            robustness=not a.no_robustness)
    for r in s["horizon_metrics"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("horizon", "latent_mse", "nmse", "nll", "spearman_unc_err", "var_ratio")})
