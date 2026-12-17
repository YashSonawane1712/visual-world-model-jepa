import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Step 5: matched ablation / backbone runs (train + evaluate), then aggregate tables.

Default set: default, no_action, deterministic, one_step, no_var_reg, vit_tf.
--include-optional adds single_frame and vit_ssm. --seeds runs repeats (model init/batch order
change; dataset stays fixed).
"""
import argparse

from src.evaluation.aggregate import aggregate_runs
from src.evaluation.evaluate import evaluate_checkpoint
from src.training.train import run_dirs, train
from src.utils.config import get_dir, load_config

RUNS = {"default": "configs/default.yaml", "no_action": "configs/ablation_no_action.yaml",
        "deterministic": "configs/deterministic.yaml", "one_step": "configs/one_step.yaml",
        "no_var_reg": "configs/ablation_no_var_reg.yaml", "vit_tf": "configs/vit_transformer.yaml"}
OPTIONAL = {"single_frame": "configs/ablation_single_frame.yaml", "vit_ssm": "configs/vit_ssm.yaml"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml", help="reference config (for paths/seed)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to every run")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    ref = load_config(a.config, a.set)
    runs = dict(RUNS, **(OPTIONAL if a.include_optional else {}))
    if a.only:
        runs = {k: v for k, v in (dict(RUNS, **OPTIONAL)).items() if k in a.only}
    seeds = a.seeds or [ref["seed"]]
    names = []
    for key, path in runs.items():
        for sd in seeds:
            cfg = load_config(path, a.set)
            cfg["paths"], cfg["seed"] = ref["paths"], sd
            cfg["run_name"] = key if sd == ref["seed"] else f"{key}_s{sd}"
            names.append(cfg["run_name"])
            ckpt = run_dirs(cfg)[0] / "best_model.pt"
            if not (a.skip_existing and ckpt.exists()):
                print(f"\n=== training {cfg['run_name']} ===")
                print(train(cfg, device=a.device)["stop_reason"])
            print(f"=== evaluating {cfg['run_name']} ===")
            evaluate_checkpoint(ckpt, "test", a.device, robustness=not a.no_robustness)

    res = get_dir(ref, "results_dir")
    df = aggregate_runs(res, names)
    (res / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "metrics" / "ablation_metrics.csv", index=False)
    df.to_csv(res / "tables" / "table_ablation.csv", index=False)
    print("\nwrote", res / "metrics" / "ablation_metrics.csv")
