"""JEPA-inspired visual world model: online encoder + EMA target encoder + latent predictor.

The forward path accepts ONLY RGB frames and torque actions (no simulator state).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .dynamics_predictor import DynamicsPredictor
from .target_encoder import build_ema_copy, ema_update
from .temporal_encoder import GRUTemporal
from .temporal_ssm import SSMTemporal
from .temporal_transformer import TransformerTemporal
from .visual_encoder import CNNFrameEncoder
from .visual_encoder_vit import ViTFrameEncoder


class VisualTemporalEncoder(nn.Module):
    """Per-frame encoder followed by a temporal module -> one latent per context window."""

    def __init__(self, frame_enc: nn.Module, temporal: nn.Module):
        super().__init__()
        self.frame_enc, self.temporal = frame_enc, temporal

    def embed_frames(self, frames: torch.Tensor) -> torch.Tensor:  # [B,T,3,H,W] -> [B,T,D]
        B, T = frames.shape[:2]
        return self.frame_enc(frames.flatten(0, 1)).view(B, T, -1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.temporal(self.embed_frames(frames))


def build_encoder(model_cfg: dict, context_frames: int, image_size: int) -> VisualTemporalEncoder:
    kind, D, F = model_cfg["encoder"], model_cfg["latent_dim"], model_cfg["frame_dim"]
    if kind == "cnn_gru":
        return VisualTemporalEncoder(CNNFrameEncoder(F, tuple(model_cfg["cnn_widths"]), image_size),
                                     GRUTemporal(F, D))
    v = model_cfg["vit"]
    frame = ViTFrameEncoder(F, image_size, v["patch"], v["depth"], v["heads"], v["width"], v["mlp_ratio"])
    if kind == "vit_tf":
        t = model_cfg["tf_temporal"]
        return VisualTemporalEncoder(frame, TransformerTemporal(F, t["width"], t["depth"], t["heads"],
                                                                context_frames, t["mlp_ratio"]))
    if kind == "vit_ssm":
        s = model_cfg["ssm_temporal"]
        return VisualTemporalEncoder(frame, SSMTemporal(F, D, s["depth"], s["d_state"]))
    raise ValueError(f"Unknown encoder: {kind}")


class WorldModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m, d = cfg["model"], cfg["data"]
        self.context_frames = int(d["context_frames"])
        self.action_scale = float(max(abs(d["action_low"]), abs(d["action_high"])))
        self.encoder = build_encoder(m, self.context_frames, d["image_size"])
        self.target_encoder = build_ema_copy(self.encoder)
        p = m["predictor"]
        self.predictor = DynamicsPredictor(
            m["latent_dim"], p["hidden"], p["num_layers"], 1, p["action_embed_dim"], p["use_action"],
            p["probabilistic"], p["residual"], p["input_norm"], p["logvar_min"], p["logvar_max"])

    # ---- encoding -------------------------------------------------------------------------
    def encode_context(self, context: torch.Tensor) -> torch.Tensor:  # [B,ctx,3,H,W] -> [B,D]
        return self.encoder(context)

    @torch.no_grad()
    def encode_target_windows(self, frames: torch.Tensor, num_windows: int, start: int = 0) -> torch.Tensor:
        """EMA-target latents z*_{t+k} for windows k=start..start+num_windows-1 (stop-gradient).

        Window k covers frames[:, k : k+ctx], i.e. o_{t+k-ctx+1} ... o_{t+k}.
        """
        h = self.target_encoder.embed_frames(frames)                      # [B,T,D]
        win = h.unfold(1, self.context_frames, 1)[:, start:start + num_windows]  # [B,W,D,ctx]
        B, W, D, C = win.shape
        z = self.target_encoder.temporal(win.permute(0, 1, 3, 2).reshape(B * W, C, D))
        return z.view(B, W, -1)

    # ---- dynamics -------------------------------------------------------------------------
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor):
        """Recursive rollout using predicted means (no teacher forcing). actions: [B,K,1] raw torque."""
        a = actions / self.action_scale
        mus, lvs, z = [], [], z0
        for k in range(a.size(1)):
            mu, lv = self.predictor(z, a[:, k])
            mus.append(mu)
            lvs.append(lv)
            z = mu
        return torch.stack(mus, 1), (torch.stack(lvs, 1) if lvs[0] is not None else None)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor,
                context_frames: torch.Tensor | None = None, compute_targets: bool = True) -> dict:
        """frames: [B, ctx+K, 3, H, W]; actions: [B, K, 1].

        `context_frames` optionally replaces the observed context (used for corruption tests);
        targets are always encoded from the clean `frames`.
        """
        K = actions.size(1)
        ctx = frames[:, : self.context_frames] if context_frames is None else context_frames
        z0 = self.encode_context(ctx)
        mu, lv = self.rollout(z0, actions)
        out = {"z_context": z0, "mu": mu, "logvar": lv}
        if compute_targets:
            out["z_target"] = self.encode_target_windows(frames, K + 1, 0)  # [B,K+1,D], index k = window k
        return out

    # ---- utilities ------------------------------------------------------------------------
    @torch.no_grad()
    def ema_update(self, tau: float) -> None:
        ema_update(self.target_encoder, self.encoder, tau)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self) -> dict:
        tr = sum(p.numel() for p in self.trainable_parameters())
        return {"trainable": tr, "encoder": sum(p.numel() for p in self.encoder.parameters()),
                "predictor": sum(p.numel() for p in self.predictor.parameters()),
                "total_incl_ema_target": sum(p.numel() for p in self.parameters())}
