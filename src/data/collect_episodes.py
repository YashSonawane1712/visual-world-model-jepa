"""Collect random-torque episodes from Pendulum-v1 (RGB frames + actions; eval labels separate)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.env.pendulum_env import PendulumVisualEnv
from src.utils.config import get_dir
from src.utils.seed import episode_seed


def collect_episode(env: PendulumVisualEnv, seed: int, max_steps: int, low: float, high: float) -> dict:
    """Alignment rule: actions[t] is applied between frames[t] and frames[t+1]."""
    rng = np.random.default_rng(seed)
    frames = [env.reset(seed)]
    states = [env.eval_state()]
    actions, rewards, terms, truncs = [], [], [], []
    for _ in range(max_steps):
        a = rng.uniform(low, high, size=(1,)).astype(np.float32)
        frame, r, term, trunc = env.step(a)
        frames.append(frame)
        states.append(env.eval_state())
        actions.append(a)
        rewards.append(r)
        terms.append(term)
        truncs.append(trunc)
        if term or trunc:
            break
    states = np.asarray(states, dtype=np.float32)
    return {
        "frames": np.stack(frames).astype(np.uint8),           # [T+1, H, W, 3]
        "actions": np.stack(actions).astype(np.float32),       # [T, 1]
        "rewards": np.asarray(rewards, dtype=np.float32),      # [T]  (never a model input)
        "terminated": np.asarray(terms, dtype=bool),
        "truncated": np.asarray(truncs, dtype=bool),
        "seed": np.int64(seed),
        "n_steps": np.int64(len(actions)),
        "theta_eval": states[:, 0], "theta_dot_eval": states[:, 1],  # EVAL-ONLY
    }


def collect_dataset(cfg: dict, overwrite: bool = False, n_episodes: int | None = None) -> Path:
    dcfg = cfg["data"]
    raw = get_dir(cfg, "data_dir") / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    n = n_episodes or dcfg["n_episodes"]
    env = PendulumVisualEnv(dcfg["image_size"], dcfg.get("interpolation", "area"))
    try:
        for i in tqdm(range(n), desc="collecting episodes"):
            f = raw / f"episode_{i:04d}.npz"
            if f.exists() and not overwrite:
                continue
            ep = collect_episode(env, episode_seed(cfg["seed"], i), dcfg["max_steps"],
                                 dcfg["action_low"], dcfg["action_high"])
            ev = {k: ep.pop(k) for k in ("theta_eval", "theta_dot_eval")}
            np.savez_compressed(f, **ep)                                   # model-facing file
            np.savez_compressed(raw / f"episode_{i:04d}_eval.npz", **ev)   # evaluation-only file
    finally:
        env.close()
    from src.data.build_manifest import build_manifest
    build_manifest(cfg)
    return raw
