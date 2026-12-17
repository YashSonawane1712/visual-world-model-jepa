import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import PendulumWindowDataset
from src.evaluation.rollout import collect_predictions
from src.losses.objectives import variance_floor_loss
from src.models.world_model import WorldModel
from src.training.engine import train_one_epoch
from src.training.train import train
from src.utils.checkpoint import load_model_from_checkpoint


def test_ema_updates_after_step_and_stays_frozen(tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    m = WorldModel(cfg)
    before = [p.clone() for p in m.target_encoder.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, m.encoder.parameters()))  # initialised from online
    dl = DataLoader(PendulumWindowDataset(cfg, "train", 5), batch_size=8, shuffle=True)
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-3)
    train_one_epoch(m, dl, opt, cfg, torch.device("cpu"), 1)
    changed = any(not torch.equal(a, b) for a, b in zip(before, m.target_encoder.parameters()))
    assert changed and all(not p.requires_grad for p in m.target_encoder.parameters())


def test_variance_floor_detects_collapse():
    assert variance_floor_loss(torch.zeros(16, 8), 1.0) > 0.9
    assert variance_floor_loss(torch.randn(256, 8) * 2, 1.0) < 1e-6


def test_train_checkpoint_reload_and_determinism(tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    summ = train(cfg)
    assert summ["epochs_completed"] == 1 and np.isfinite(summ["best_val"])
    ck = summ["best_checkpoint"]
    m1, _, _ = load_model_from_checkpoint(ck)
    m2, _, _ = load_model_from_checkpoint(ck)
    dl = DataLoader(PendulumWindowDataset(cfg, "val", 5), batch_size=8)
    a = collect_predictions(m1, dl, torch.device("cpu"))
    b = collect_predictions(m2, dl, torch.device("cpu"))
    np.testing.assert_allclose(a["mu"], b["mu"], atol=1e-6)
    np.testing.assert_allclose(a["logvar"], b["logvar"], atol=1e-6)
    assert a["z_target"][..., :].std(axis=0).mean() > 0  # latents not constant
