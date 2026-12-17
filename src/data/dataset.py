"""Sliding-window dataset over whole episodes of a split.

Each item with last-context index t returns (model-facing only):
  frames  [ctx+K, 3, H, W]  float in [0,1] = o_{t-ctx+1} ... o_{t+K}   (o_t is index ctx-1)
  actions [K, 1]            raw torque = a_t ... a_{t+K-1}             (a_t maps o_t -> o_{t+1})
Evaluation labels are returned ONLY when return_eval=True (key 'eval_state' = [K+1, 2] for t..t+K).
No padding is used: the first window ends at t = ctx-1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.config import get_dir


class PendulumWindowDataset(Dataset):
    def __init__(self, cfg: dict, split: str, horizon: int, stride: int = 1, return_eval: bool = False):
        assert split in ("train", "val", "test")
        self.ctx = int(cfg["data"]["context_frames"])
        self.K = int(horizon)
        self.return_eval = return_eval
        root = get_dir(cfg, "data_dir")
        df = pd.read_csv(root / "manifests" / "episode_manifest.csv")
        df = df[df["split"] == split].sort_values("episode_id")
        self.episode_ids = df["episode_id"].tolist()
        self.frames, self.actions, self.states, self.index = [], [], [], []
        for e, row in enumerate(df.itertuples()):
            with np.load(root / "raw" / row.file) as z:
                self.frames.append(z["frames"])
                self.actions.append(z["actions"])
            if return_eval:
                with np.load(root / "raw" / row.eval_file) as z:
                    self.states.append(np.stack([z["theta_eval"], z["theta_dot_eval"]], -1))
            T = self.actions[-1].shape[0]
            for t in range(self.ctx - 1, T - self.K + 1, max(1, stride)):
                self.index.append((e, t))
        if not self.index:
            raise ValueError(f"No windows for split={split}, K={horizon}; episodes too short?")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        e, t = self.index[i]
        fr = self.frames[e][t - self.ctx + 1: t + self.K + 1]
        out = {
            "frames": torch.from_numpy(fr).permute(0, 3, 1, 2).float().div_(255.0),
            "actions": torch.from_numpy(self.actions[e][t: t + self.K]).float(),
        }
        if self.return_eval:
            out["eval_state"] = torch.from_numpy(self.states[e][t: t + self.K + 1]).float()
        return out
