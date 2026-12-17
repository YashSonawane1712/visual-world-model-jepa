import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""One-command smoke test: tiny data -> train -> evaluate -> figures. NOT for reporting results."""
import subprocess
import sys

from src.utils.config import PROJECT_ROOT

STEPS = [
    ["scripts/01_collect_data.py", "--config", "configs/smoke.yaml", "--overwrite"],
    ["scripts/02_validate_data.py", "--config", "configs/smoke.yaml"],
    ["scripts/03_train.py", "--config", "configs/smoke.yaml"],
    ["scripts/04_evaluate.py", "--checkpoint", "checkpoints_smoke/smoke/best_model.pt", "--out-dir", "results_smoke/metrics/smoke"],
    ["scripts/06_make_figures.py", "--config", "configs/smoke.yaml"],
]

if __name__ == "__main__":
    for s in STEPS:
        print("\n>>", " ".join(s), flush=True)
        if subprocess.run([sys.executable, *s], cwd=PROJECT_ROOT).returncode != 0:
            print("SMOKE TEST FAILED at:", s[0]); sys.exit(1)
    print("\nSMOKE TEST PASSED (outputs in *_smoke folders; delete them freely).")
