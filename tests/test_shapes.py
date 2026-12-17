import copy

import pytest
import torch

from src.losses.objectives import compute_loss
from src.models.world_model import WorldModel
from src.utils.config import load_config


def _cfg(enc="cnn_gru", **pred):
    c = load_config("configs/default.yaml")
    c["model"]["encoder"] = enc
    c["model"]["predictor"].update(pred)
    return c


@pytest.mark.parametrize("enc", ["cnn_gru", "vit_tf", "vit_ssm"])
def test_shapes_and_finite_loss(enc):
    cfg = _cfg(enc)
    m = WorldModel(cfg)
    frames, actions = torch.rand(2, 4 + 5, 3, 64, 64), torch.rand(2, 5, 1) * 4 - 2
    assert m.encode_context(frames[:, :4]).shape == (2, 128)
    out = m(frames, actions)
    assert out["mu"].shape == out["logvar"].shape == (2, 5, 128) and out["z_target"].shape == (2, 6, 128)
    l = compute_loss(out, cfg["train"])
    assert torch.isfinite(l["loss_total"]) and l["loss_total"].requires_grad
    l["loss_total"].backward()
    assert all(not p.requires_grad for p in m.target_encoder.parameters())
    assert all(p.grad is None for p in m.target_encoder.parameters())   # stop-gradient


def test_deterministic_and_no_action_variants():
    for kw in ({"probabilistic": False}, {"use_action": False}):
        cfg = _cfg(**kw)
        m = WorldModel(cfg)
        out = m(torch.rand(2, 9, 3, 64, 64), torch.rand(2, 5, 1))
        assert torch.isfinite(compute_loss(out, cfg["train"])["loss_total"])
        assert (out["logvar"] is None) == (not cfg["model"]["predictor"]["probabilistic"])


def test_no_action_ignores_torque():
    m = WorldModel(_cfg(use_action=False)).eval()
    f = torch.rand(1, 9, 3, 64, 64)
    a = m(f, torch.zeros(1, 5, 1))["mu"]
    b = m(f, torch.ones(1, 5, 1) * 2)["mu"]
    assert torch.allclose(a, b)


def test_action_changes_prediction():
    m = WorldModel(_cfg()).eval()
    for p in m.predictor.mean_head.parameters():
        torch.nn.init.normal_(p, std=0.1)
    f = torch.rand(1, 9, 3, 64, 64)
    assert not torch.allclose(m(f, torch.zeros(1, 5, 1))["mu"], m(f, torch.ones(1, 5, 1) * 2)["mu"])
