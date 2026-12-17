"""Action-conditioned latent dynamics predictor with Gaussian mean / log-variance heads."""
from __future__ import annotations

import torch
import torch.nn as nn


class DynamicsPredictor(nn.Module):
    def __init__(self, latent_dim=128, hidden=256, num_layers=2, action_dim=1, action_embed_dim=32,
                 use_action=True, probabilistic=True, residual=True, input_norm=True,
                 logvar_min=-8.0, logvar_max=4.0):
        super().__init__()
        self.use_action, self.probabilistic, self.residual = use_action, probabilistic, residual
        self.logvar_min, self.logvar_max = logvar_min, logvar_max
        self.norm = nn.LayerNorm(latent_dim) if input_norm else nn.Identity()
        self.action_mlp = (nn.Sequential(nn.Linear(action_dim, action_embed_dim), nn.GELU())
                           if use_action else None)
        d_in = latent_dim + (action_embed_dim if use_action else 0)
        layers = []
        for i in range(num_layers):
            layers += [nn.Linear(d_in if i == 0 else hidden, hidden), nn.GELU()]
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(hidden, latent_dim)
        self.logvar_head = nn.Linear(hidden, latent_dim) if probabilistic else None
        if residual:  # start close to identity (persistence) for stable rollouts
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor):
        """z: [B,D]; a: [B,A] already normalised to [-1,1]. Returns (mu, logvar|None)."""
        x = self.norm(z)
        if self.use_action:
            x = torch.cat([x, self.action_mlp(a)], dim=-1)
        h = self.trunk(x)
        mu = self.mean_head(h)
        if self.residual:
            mu = z + mu
        if not self.probabilistic:
            return mu, None
        lv = torch.clamp(self.logvar_head(h), self.logvar_min, self.logvar_max)
        return mu, lv
