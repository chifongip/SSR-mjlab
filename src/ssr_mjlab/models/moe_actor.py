"""Mixture-of-Experts (MoE) Actor with 5 experts [1024, 512, 128] and Gate [128] (Table 8 & 9)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from ssr_mjlab.robots.x2_ultra.config import NUM_ACTIONS


def _init_mlp(seq: nn.Sequential, *, out_gain: float = 0.01) -> nn.Sequential:
    """Orthogonal initialization with small output gain to prevent Iter-1 KL spikes."""
    linears = [m for m in seq if isinstance(m, nn.Linear)]
    for idx, lin in enumerate(linears):
        gain = out_gain if idx == len(linears) - 1 else math.sqrt(2.0)
        nn.init.orthogonal_(lin.weight, gain=gain)
        nn.init.zeros_(lin.bias)
    return seq


def _make_expert(in_dim: int, out_dim: int) -> nn.Sequential:
    return _init_mlp(
        nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ELU(),
            nn.Linear(1024, 512),
            nn.ELU(),
            nn.Linear(512, 128),
            nn.ELU(),
            nn.Linear(128, out_dim),
        ),
        out_gain=0.01,
    )


def _forward_seq_fp32_head(net: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Run hidden layers under ambient autocast and keep output projection in FP32."""
    for layer in net[:-1]:
        x = layer(x)
    if torch.is_autocast_enabled("cuda"):
        with torch.amp.autocast("cuda", enabled=False):
            return net[-1](x.float())
    return net[-1](x)


class MoEActor(nn.Module):
    """Gated 5-expert Gaussian policy mapping o^a_t (123) -> action a_t (21)."""

    def __init__(
        self,
        obs_dim: int = 123,  # o^p(72) + v_hat(3) + z_hat(48)
        action_dim: int = NUM_ACTIONS,
        num_experts: int = 5,
        init_std: float = 1.0,
        min_std: float = 0.2,  # Table 9
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_experts = num_experts
        self.min_std = min_std

        self.experts = nn.ModuleList(
            [_make_expert(obs_dim, action_dim) for _ in range(num_experts)]
        )
        self.gate = _init_mlp(
            nn.Sequential(
                nn.Linear(obs_dim, 128),
                nn.ELU(),
                nn.Linear(128, num_experts),
            ),
            out_gain=0.01,
        )
        init_delta = max(float(init_std) - float(min_std), 1e-4)
        init_raw = math.log(math.expm1(init_delta))
        self.raw_std = nn.Parameter(torch.full((action_dim,), init_raw))

    def get_std(self) -> torch.Tensor:
        return self.min_std + F.softplus(self.raw_std)

    @property
    def std(self) -> torch.Tensor:
        return self.get_std()

    def forward_mean(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = F.softmax(_forward_seq_fp32_head(self.gate, obs), dim=-1)  # [B, E]
        expert_outs = torch.stack(
            [_forward_seq_fp32_head(e, obs) for e in self.experts], dim=-2
        )  # [B, E, A]
        mean = (weights.unsqueeze(-1) * expert_outs).sum(dim=-2)  # [B, A]
        return mean, weights

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_mean(obs)
        return mean

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, _ = self.forward_mean(obs)
        mean_f = mean.float()
        std_f = self.get_std().float().expand_as(mean_f)
        dist = Normal(mean_f, std_f)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean_f

    def evaluate_with_gate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, weights = self.forward_mean(obs)
        mean_f = mean.float()
        std_f = self.get_std().float().expand_as(mean_f)
        dist = Normal(mean_f, std_f)
        log_prob = dist.log_prob(actions.float()).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, mean_f, std_f, weights.float()

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_prob, entropy, mean, std, _ = self.evaluate_with_gate(obs, actions)
        return log_prob, entropy, mean, std
