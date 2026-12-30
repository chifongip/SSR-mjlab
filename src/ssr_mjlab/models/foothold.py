"""Foothold Imagination Model predicting prospective 2D Gaussian contact distributions (Eq. 1)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssr_mjlab.robots.x2_ultra.config import NUM_ACTIONS


class FootholdImaginationModel(nn.Module):
    """MLP[256, 128] (ELU) mapping (s_t, a_t) -> (mu_R, mu_L, sigma_R, sigma_L)."""

    def __init__(
        self,
        state_dim: int = 375,
        action_dim: int = NUM_ACTIONS,
        sigma_min: float = 0.01,
        sigma_max: float = 0.30,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 6),  # [mu_R(2), mu_L(2), logit_sigma_R(1), logit_sigma_L(1)]
        )
        # Initialize sigma ~ 0.063 m inside (sigma_min, sigma_max) with active gradients
        with torch.no_grad():
            self.net[-1].bias[4:6].fill_(-1.5)

    def forward(
        self, privileged_state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([privileged_state, action], dim=-1)
        for layer in self.net[:-1]:
            h = layer(h)
        if torch.is_autocast_enabled("cuda"):
            with torch.amp.autocast("cuda", enabled=False):
                out = self.net[-1](h.float())
                mu = out[..., 0:4].reshape(*out.shape[:-1], 2, 2)  # [..., 2, 2]
                sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
                    out[..., 4:6]
                )
                return mu, sigma
        out = self.net[-1](h)
        mu = out[..., 0:4].reshape(*out.shape[:-1], 2, 2)  # [..., 2, 2]
        raw_sigma = out[..., 4:6]
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
            raw_sigma
        )
        return mu, sigma


def gaussian_nll_loss(
    mu: torch.Tensor,  # [B, 2, 2]
    sigma: torch.Tensor,  # [B, 2]
    target_xy: torch.Tensor,  # [B, 2, 2]
    valid_mask: torch.Tensor,  # [B, 2] bool
) -> torch.Tensor:
    """Exact SSR Eq. (1): sum_i (||p*_i - mu_i||^2 / (2 sigma_i^2) + 2 log sigma_i) masked."""
    sq_err = ((target_xy - mu) ** 2).sum(dim=-1)  # [B, 2]
    nll = sq_err / (2.0 * (sigma ** 2)) + 2.0 * torch.log(sigma)
    masked_nll = torch.where(valid_mask, nll, torch.zeros_like(nll))
    return masked_nll.sum() / valid_mask.sum().clamp(min=1)
