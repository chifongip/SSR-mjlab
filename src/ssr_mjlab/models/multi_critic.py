"""Multi-Critic architecture for locomotion, foothold guidance, and AMP style value estimation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _make_critic(in_dim: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 1),
    )
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for idx, lin in enumerate(linears):
        gain = 1.0 if idx == len(linears) - 1 else math.sqrt(2.0)
        nn.init.orthogonal_(lin.weight, gain=gain)
        nn.init.zeros_(lin.bias)
    return net


def _forward_critic_fp32_head(net: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Run hidden layers under ambient autocast and keep scalar value head in FP32."""
    for layer in net[:-1]:
        x = layer(x)
    if torch.is_autocast_enabled("cuda"):
        with torch.amp.autocast("cuda", enabled=False):
            return net[-1](x.float())
    return net[-1](x)


class MultiCritic(nn.Module):
    """Three separate value heads (V_l, V_f, V_s) over 375-dim privileged state s_t (Table 8)."""

    def __init__(self, state_dim: int = 375):
        super().__init__()
        self.critic_locomotion = _make_critic(state_dim)
        self.critic_foothold = _make_critic(state_dim)
        self.critic_style = _make_critic(state_dim)

    def forward(
        self, privileged_state: torch.Tensor, *, include_style: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_l = _forward_critic_fp32_head(self.critic_locomotion, privileged_state).squeeze(-1)
        v_f = _forward_critic_fp32_head(self.critic_foothold, privileged_state).squeeze(-1)
        if include_style:
            v_s = _forward_critic_fp32_head(self.critic_style, privileged_state).squeeze(-1)
        else:
            v_s = v_l.new_zeros(v_l.shape)
        return v_l, v_f, v_s
