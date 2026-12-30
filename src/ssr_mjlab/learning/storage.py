"""Rollout buffer with 3-critic GAE and backward future-contact foothold labeling."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.distributed as dist
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from ssr_mjlab.robots.x2_ultra.config import NUM_ACTIONS


class RolloutStorage:
    """Stores rollout transitions, multi-critic returns, and backward future foothold labels."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        device: torch.device | str,
        *,
        proprio_history_len: int = 5,
        amp_history_len: int = 5,
        depth_shape: tuple[int, int, int] = (1, 36, 36),
        gru_hidden_dim: int = 256,
    ):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        t, n = num_steps, num_envs

        # Observations & latent inputs
        self.proprio = torch.zeros(t, n, 72, device=self.device)
        self.next_proprio = torch.zeros(t, n, 72, device=self.device)
        self.proprio_history = torch.zeros(t, n, proprio_history_len, 72, device=self.device)
        self.depth = torch.zeros(t, n, *depth_shape, device=self.device)
        self.privileged = torch.zeros(t, n, 375, device=self.device)
        self.actor_obs = torch.zeros(t, n, 123, device=self.device)
        self.init_gru_h = torch.zeros(n, gru_hidden_dim, device=self.device)

        # Policy outputs
        self.actions = torch.zeros(t, n, NUM_ACTIONS, device=self.device)
        self.old_log_probs = torch.zeros(t, n, device=self.device)
        self.old_means = torch.zeros(t, n, NUM_ACTIONS, device=self.device)
        self.old_stds = torch.zeros(t, n, NUM_ACTIONS, device=self.device)

        # Multi-critic values & 3 reward streams
        self.values_l = torch.zeros(t, n, device=self.device)
        self.values_f = torch.zeros(t, n, device=self.device)
        self.values_s = torch.zeros(t, n, device=self.device)
        self.boot_values_l = torch.zeros(t, n, device=self.device)
        self.boot_values_f = torch.zeros(t, n, device=self.device)
        self.boot_values_s = torch.zeros(t, n, device=self.device)
        self.rewards_l = torch.zeros(t, n, device=self.device)
        self.rewards_f = torch.zeros(t, n, device=self.device)
        self.rewards_s = torch.zeros(t, n, device=self.device)

        self.dones = torch.zeros(t, n, dtype=torch.bool, device=self.device)
        self.time_outs = torch.zeros(t, n, dtype=torch.bool, device=self.device)

        # Returns & combined advantage
        self.returns_l = torch.zeros(t, n, device=self.device)
        self.returns_f = torch.zeros(t, n, device=self.device)
        self.returns_s = torch.zeros(t, n, device=self.device)
        self.advantages = torch.zeros(t, n, device=self.device)

        # Foothold backward labeling + AMP metadata
        self.root_pos_w = torch.zeros(t, n, 3, device=self.device)
        self.root_quat_w = torch.zeros(t, n, 4, device=self.device)
        self.foot_sole_pos_w = torch.zeros(t, n, 2, 3, device=self.device)
        self.foot_contacts = torch.zeros(t, n, 2, dtype=torch.bool, device=self.device)
        self.foothold_targets = torch.zeros(t, n, 2, 2, device=self.device)
        self.foothold_valid = torch.zeros(t, n, 2, dtype=torch.bool, device=self.device)

        self.amp_obs = torch.zeros(t, n, 63 * amp_history_len, device=self.device)
        self.terrain_types = torch.zeros(t, n, dtype=torch.long, device=self.device)
        self.step_idx = 0

    def clear(self, init_gru_h: torch.Tensor) -> None:
        self.step_idx = 0
        self.init_gru_h.copy_(init_gru_h)

    def add(
        self,
        *,
        proprio: torch.Tensor,
        next_proprio: torch.Tensor,
        proprio_history: torch.Tensor,
        depth: torch.Tensor,
        privileged: torch.Tensor,
        actor_obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_means: torch.Tensor,
        old_stds: torch.Tensor,
        values_l: torch.Tensor,
        values_f: torch.Tensor,
        values_s: torch.Tensor,
        rewards_l: torch.Tensor,
        rewards_f: torch.Tensor,
        rewards_s: torch.Tensor,
        dones: torch.Tensor,
        time_outs: torch.Tensor,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        foot_sole_pos_w: torch.Tensor,
        foot_contacts: torch.Tensor,
        amp_obs: torch.Tensor,
        terrain_types: torch.Tensor,
        boot_values_l: torch.Tensor | None = None,
        boot_values_f: torch.Tensor | None = None,
        boot_values_s: torch.Tensor | None = None,
    ) -> None:
        s = self.step_idx
        if s >= self.num_steps:
            raise IndexError("RolloutStorage overflowed num_steps")
        self.proprio[s].copy_(proprio)
        self.next_proprio[s].copy_(next_proprio)
        self.proprio_history[s].copy_(proprio_history)
        self.depth[s].copy_(depth)
        self.privileged[s].copy_(privileged)
        self.actor_obs[s].copy_(actor_obs)
        self.actions[s].copy_(actions)
        self.old_log_probs[s].copy_(old_log_probs)
        self.old_means[s].copy_(old_means)
        self.old_stds[s].copy_(old_stds)
        self.values_l[s].copy_(values_l)
        self.values_f[s].copy_(values_f)
        self.values_s[s].copy_(values_s)
        self.boot_values_l[s].copy_(values_l if boot_values_l is None else boot_values_l)
        self.boot_values_f[s].copy_(values_f if boot_values_f is None else boot_values_f)
        self.boot_values_s[s].copy_(values_s if boot_values_s is None else boot_values_s)
        self.rewards_l[s].copy_(rewards_l)
        self.rewards_f[s].copy_(rewards_f)
        self.rewards_s[s].copy_(rewards_s)
        self.dones[s].copy_(dones)
        self.time_outs[s].copy_(time_outs)
        self.root_pos_w[s].copy_(root_pos_w)
        self.root_quat_w[s].copy_(root_quat_w)
        self.foot_sole_pos_w[s].copy_(foot_sole_pos_w)
        self.foot_contacts[s].copy_(foot_contacts)
        self.amp_obs[s].copy_(amp_obs)
        self.terrain_types[s].copy_(terrain_types)
        self.step_idx += 1

    def compute_future_foothold_targets(self) -> None:
        """Backward scan computing first valid future contact location p*_{i,t} for swing frames."""
        self.foothold_targets.zero_()
        self.foothold_valid.zero_()

        next_contact_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        has_future = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)

        for t in range(self.num_steps - 1, -1, -1):
            # Episodes end cleanly at t if dones[t] is True (do not propagate future across episodes)
            alive = (~self.dones[t]).unsqueeze(-1)
            has_future = has_future & alive

            c_after = self.foot_contacts[t]  # [N, 2] contact after action a_t (at t+1)
            next_contact_w = torch.where(
                c_after.unsqueeze(-1), self.foot_sole_pos_w[t], next_contact_w
            )
            has_future = has_future | c_after

            # Supervise swing & liftoff frames (exclude stationary stance c_t=1 & c_{t+1}=1)
            # so every frame where rewards.py evaluates rho_swing (c_{t+1} == 0) is in-distribution
            # without letting stationary stance identity copy collapse sigma.
            c_start = self.privileged[t, :, 81:83] > 0.5
            swing_valid = ((~c_start) | (~c_after)) & has_future

            # Express p*_{i,t} in step t's yaw-aligned horizontal base frame
            diff_w = next_contact_w - self.root_pos_w[t].unsqueeze(1)
            q_rep = yaw_quat(self.root_quat_w[t]).unsqueeze(1).expand(-1, 2, -1)
            local_p = quat_apply_inverse(q_rep, diff_w)
            self.foothold_targets[t] = torch.where(
                swing_valid.unsqueeze(-1), local_p[:, :, :2], self.foothold_targets[t]
            )
            self.foothold_valid[t] = swing_valid

    @staticmethod
    def _gae(
        rewards: torch.Tensor,
        values: torch.Tensor,
        boot_values: torch.Tensor,
        last_values: torch.Tensor,
        dones: torch.Tensor,
        time_outs: torch.Tensor,
        gamma: float,
        lam: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_steps, n_envs = rewards.shape
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(n_envs, device=rewards.device)

        for step in range(t_steps - 1, -1, -1):
            next_v = last_values if step == t_steps - 1 else values[step + 1]
            not_done = (~dones[step]).to(torch.float32)
            # Bootstrap timeout transitions using final next-state value V(s_{t+1}^{final})
            rew_boot = (
                rewards[step] + gamma * boot_values[step] * time_outs[step].to(torch.float32)
            )
            delta = rew_boot + gamma * next_v * not_done - values[step]
            gae = delta + gamma * lam * not_done * gae
            returns[step] = gae + values[step]
            advantages[step] = gae
        return advantages, returns

    def compute_returns_and_advantages(
        self,
        last_v_l: torch.Tensor,
        last_v_f: torch.Tensor,
        last_v_s: torch.Tensor,
        *,
        gamma: float,
        gae_lambda: float,
        w_l: float,
        w_f: float,
        w_s: float,
        compute_style: bool | None = None,
    ) -> None:
        adv_l, ret_l = self._gae(
            self.rewards_l,
            self.values_l,
            self.boot_values_l,
            last_v_l,
            self.dones,
            self.time_outs,
            gamma,
            gae_lambda,
        )
        adv_f, ret_f = self._gae(
            self.rewards_f,
            self.values_f,
            self.boot_values_f,
            last_v_f,
            self.dones,
            self.time_outs,
            gamma,
            gae_lambda,
        )
        self.returns_l.copy_(ret_l)
        self.returns_f.copy_(ret_f)
        need_style = (w_s > 0.0) if compute_style is None else bool(compute_style)
        if need_style:
            adv_s, ret_s = self._gae(
                self.rewards_s,
                self.values_s,
                self.boot_values_s,
                last_v_s,
                self.dones,
                self.time_outs,
                gamma,
                gae_lambda,
            )
            self.returns_s.copy_(ret_s)
        else:
            adv_s = None
            self.returns_s.zero_()

        def _norm(x: torch.Tensor) -> torch.Tensor:
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                total_cnt = torch.tensor(
                    [float(x.numel())], device=x.device, dtype=torch.float64
                )
                dist.all_reduce(total_cnt, op=dist.ReduceOp.SUM)
                local_sum = x.sum().to(torch.float64)
                dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
                mean = (local_sum / total_cnt.clamp(min=1.0)).to(x.dtype)
                local_var_sum = ((x - mean) ** 2).sum().to(torch.float64)
                dist.all_reduce(local_var_sum, op=dist.ReduceOp.SUM)
                denom = (total_cnt - 1.0).clamp(min=1.0)
                std = torch.sqrt(local_var_sum / denom).to(x.dtype)
                if float(std.item()) < 1e-5:
                    return torch.zeros_like(x)
                return (x - mean) / (std + 1e-8)
            std = x.std()
            if float(std.item()) < 1e-5:
                return torch.zeros_like(x)
            return (x - x.mean()) / (std + 1e-8)

        combined = w_l * _norm(adv_l)
        if w_f > 0.0:
            combined = combined + w_f * _norm(adv_f)
        if w_s > 0.0 and adv_s is not None:
            combined = combined + w_s * _norm(adv_s)
        self.advantages.copy_(combined)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        total = self.num_steps * self.num_envs
        flat = {
            "actor_obs": self.actor_obs.reshape(total, -1),
            "privileged": self.privileged.reshape(total, -1),
            "actions": self.actions.reshape(total, -1),
            "old_log_probs": self.old_log_probs.reshape(total),
            "old_means": self.old_means.reshape(total, -1),
            "old_stds": self.old_stds.reshape(total, -1),
            "advantages": self.advantages.reshape(total),
            "returns_l": self.returns_l.reshape(total),
            "returns_f": self.returns_f.reshape(total),
            "returns_s": self.returns_s.reshape(total),
            "values_l": self.values_l.reshape(total),
            "values_f": self.values_f.reshape(total),
            "values_s": self.values_s.reshape(total),
            "foothold_targets": self.foothold_targets.reshape(total, 2, 2),
            "foothold_valid": self.foothold_valid.reshape(total, 2),
            "amp_obs": self.amp_obs.reshape(total, -1),
            "terrain_types": self.terrain_types.reshape(total),
        }
        for _ in range(num_epochs):
            perm = torch.randperm(total, device=self.device)
            for idx in torch.tensor_split(perm, num_mini_batches):
                if len(idx) == 0:
                    continue
                yield {k: v[idx] for k, v in flat.items()}

    def sequence_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 1
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield environment-sliced [T, B_env, ...] sequences for recurrent Encoder BPTT."""
        for _ in range(num_epochs):
            perm = torch.randperm(self.num_envs, device=self.device)
            for eidx in torch.tensor_split(perm, num_mini_batches):
                if len(eidx) == 0:
                    continue
                yield {
                    "proprio_history": self.proprio_history[:, eidx],
                    "depth": self.depth[:, eidx],
                    "dones": self.dones[:, eidx],
                    "init_gru_h": self.init_gru_h[eidx],
                    "privileged": self.privileged[:, eidx],
                    "next_proprio": self.next_proprio[:, eidx],
                }
