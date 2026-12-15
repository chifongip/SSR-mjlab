"""SSR evaluation metrics (Table 1, Table 2, Figs. 5-6): SR, SFR, MSR, AP, PFCF."""

from __future__ import annotations

import torch

from ssr_mjlab.tasks.rewards import SUPPORT_EPS_H
from ssr_mjlab.terrains.config import TERRAIN_TYPES
from ssr_mjlab.terrains.heights import _quat_yaw

# Paper Sec. 4.2: Safe Foothold Rate (SFR) requires support ratio (1 - rho) > 75% (rho < 0.25).
SAFE_FOOTHOLD_RHO_THRESHOLD: float = 0.25


class EvalMetricsAccumulator:
    """Accumulates episode-level and per-step SSR benchmark metrics across terrains."""

    def __init__(self, num_envs: int, device: torch.device | str):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.episode_peak_force = torch.zeros(num_envs, device=self.device)
        self.completed: list[dict[str, float | int]] = []

        self._safe_stance_count = 0
        self._support_ratio_sum = 0.0
        self._total_stance_count = 0
        self._power_sum = 0.0
        self._power_steps = 0

        num_terrains = len(TERRAIN_TYPES)
        self._terrain_safe_stance = [0] * num_terrains
        self._terrain_support_sum = [0.0] * num_terrains
        self._terrain_total_stance = [0] * num_terrains
        self._terrain_power_sum = [0.0] * num_terrains
        self._terrain_power_samples = [0] * num_terrains

    def record_step(
        self,
        *,
        env,
        torques: torch.Tensor,  # [N, 21]
        dof_vel: torch.Tensor,  # [N, 21]
        dones: torch.Tensor,  # [N] bool
        terminated: torch.Tensor,  # [N] bool
        time_outs: torch.Tensor,  # [N] bool
        terrain_types: torch.Tensor,  # [N]
        foot_pos_w: torch.Tensor | None = None,
        foot_quat_w: torch.Tensor | None = None,
        foot_contacts: torch.Tensor | None = None,
        foot_forces_w: torch.Tensor | None = None,
    ) -> None:
        # 1. Safe Foothold Rate (SFR, 1 - rho > 0.75) & Mean Support Ratio (MSR, mean(1 - rho))
        foot_pos_w = env.foot_sole_pos_w if foot_pos_w is None else foot_pos_w
        foot_quat_w = (
            env.scene["robot"].data.site_quat_w[:, env.foot_site_ids, :]
            if foot_quat_w is None
            else foot_quat_w
        )
        foot_yaw = _quat_yaw(foot_quat_w)
        contacts = env.foot_contacts_binary if foot_contacts is None else foot_contacts
        foot_forces_w = env.foot_contact_forces_w if foot_forces_w is None else foot_forces_w
        if contacts.any():
            rho = env.heightfield.compute_support_deficiency(
                foot_pos_w[:, :, :2], foot_yaw, sole_z=foot_pos_w[:, :, 2], eps_h=SUPPORT_EPS_H
            )
            stance_rho = rho[contacts]
            self._safe_stance_count += int(
                (stance_rho < SAFE_FOOTHOLD_RHO_THRESHOLD).sum().item()
            )
            self._support_ratio_sum += float((1.0 - stance_rho).sum().item())
            self._total_stance_count += int(stance_rho.numel())

            for tid in range(len(TERRAIN_TYPES)):
                t_contacts = contacts & (terrain_types == tid).unsqueeze(-1)
                if t_contacts.any():
                    t_rho = rho[t_contacts]
                    self._terrain_safe_stance[tid] += int(
                        (t_rho < SAFE_FOOTHOLD_RHO_THRESHOLD).sum().item()
                    )
                    self._terrain_support_sum[tid] += float((1.0 - t_rho).sum().item())
                    self._terrain_total_stance[tid] += int(t_rho.numel())

        # 2. Average Power (AP) in Watts: mean sum_j |tau_j * dq_j|
        env_power = (torques * dof_vel).abs().sum(dim=-1)
        self._power_sum += float(env_power.mean().item())
        self._power_steps += 1
        for tid in range(len(TERRAIN_TYPES)):
            t_mask = terrain_types == tid
            if t_mask.any():
                self._terrain_power_sum[tid] += float(env_power[t_mask].sum().item())
                self._terrain_power_samples[tid] += int(t_mask.sum().item())

        # 3. Peak Foot Contact Force (PFCF) per episode
        f_z = foot_forces_w[:, :, 2].clamp(min=0.0).max(dim=-1).values
        self.episode_peak_force = torch.maximum(self.episode_peak_force, f_z)

        # Record finished episodes
        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            for idx in done_ids.tolist():
                success = bool(time_outs[idx].item() and not terminated[idx].item())
                self.completed.append(
                    {
                        "terrain_type": int(terrain_types[idx].item()),
                        "success": 1.0 if success else 0.0,
                        "peak_force_n": float(self.episode_peak_force[idx].item()),
                    }
                )
            self.episode_peak_force[done_ids] = 0.0

    def summarize(self) -> dict[str, object]:
        """Return overall and per-terrain SR, SFR, MSR, AP (W), and PFCF (N)."""
        sr = (
            sum(float(e["success"]) for e in self.completed) / len(self.completed)
            if self.completed
            else 0.0
        )
        pfcf = (
            sum(float(e["peak_force_n"]) for e in self.completed) / len(self.completed)
            if self.completed
            else float(self.episode_peak_force.mean().item())
        )
        sfr = (
            self._safe_stance_count / self._total_stance_count
            if self._total_stance_count > 0
            else 0.0
        )
        msr = (
            self._support_ratio_sum / self._total_stance_count
            if self._total_stance_count > 0
            else 0.0
        )
        ap = self._power_sum / max(self._power_steps, 1)

        per_terrain: dict[str, dict[str, float]] = {}
        for tid, tname in enumerate(TERRAIN_TYPES):
            eps = [e for e in self.completed if int(e["terrain_type"]) == tid]
            t_stance = self._terrain_total_stance[tid]
            t_samples = self._terrain_power_samples[tid]
            per_terrain[tname] = {
                "episodes": float(len(eps)),
                "SR": sum(float(e["success"]) for e in eps) / len(eps) if eps else 0.0,
                "SFR": self._terrain_safe_stance[tid] / t_stance if t_stance > 0 else 0.0,
                "MSR": self._terrain_support_sum[tid] / t_stance if t_stance > 0 else 0.0,
                "AP": self._terrain_power_sum[tid] / t_samples if t_samples > 0 else 0.0,
                "PFCF": (
                    sum(float(e["peak_force_n"]) for e in eps) / len(eps) if eps else 0.0
                ),
            }

        return {
            "overall": {
                "episodes": len(self.completed),
                "SR": sr,
                "SFR": sfr,
                "MSR": msr,
                "AP": ap,
                "PFCF": pfcf,
            },
            "per_terrain": per_terrain,
        }
