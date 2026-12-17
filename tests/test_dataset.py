import json

import numpy as np
import pandas as pd

from src.data.build_manifest import build_manifest
from src.data.dataset import PendulumWindowDataset
from src.utils.config import get_dir


def test_split_is_by_episode_and_disjoint(tiny_cfg):
    sp = json.loads((get_dir(tiny_cfg, "data_dir") / "manifests" / "split_manifest.json").read_text())["splits"]
    ids = [e for s in sp.values() for e in s]
    assert len(ids) == len(set(ids)) == 6
    assert all(len(v) >= 1 for v in sp.values())


def test_manifest_reproducible(tiny_cfg):
    p = get_dir(tiny_cfg, "data_dir") / "manifests" / "episode_manifest.csv"
    a = pd.read_csv(p)
    b = build_manifest(tiny_cfg)
    pd.testing.assert_frame_equal(a, b.reset_index(drop=True))


def test_window_alignment_and_keys(tiny_cfg):
    ds = PendulumWindowDataset(tiny_cfg, "train", horizon=5)
    item = ds[0]
    assert set(item.keys()) == {"frames", "actions"}          # no evaluation labels by default
    assert item["frames"].shape == (4 + 5, 3, 64, 64) and item["actions"].shape == (5, 1)
    ds_e = PendulumWindowDataset(tiny_cfg, "train", horizon=5, return_eval=True)
    assert ds_e[0]["eval_state"].shape == (6, 2)
    e, t = ds.index[0]
    raw = ds.frames[e]
    np.testing.assert_allclose(item["frames"][3].numpy() * 255, raw[t].transpose(2, 0, 1), atol=1e-3)  # o_t
    np.testing.assert_allclose(item["actions"].numpy(), ds.actions[e][t:t + 5])                         # a_t..
