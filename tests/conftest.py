"""Shared fixtures: a tiny dataset (6 episodes x 30 steps) and a tiny config in a temp dir."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.collect_episodes import collect_dataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("proj")
    cfg = load_config("configs/default.yaml")
    cfg["paths"] = {k: str(d / k) for k in ("data_dir", "ckpt_dir", "log_dir", "results_dir")}
    cfg["data"].update(n_episodes=6, max_steps=30)
    cfg["train"].update(epochs=1, batch_size=8, max_steps_per_epoch=3, progress=False)
    cfg["run_name"] = "pytest"
    collect_dataset(cfg)
    return cfg
