"""SSR evaluation metrics (Table 2, Figs. 5-6): SR, SFR, MSR, AP, PFCF."""

from __future__ import annotations

import torch

from ssr_mjlab.models.symmetry import mirror_action
from ssr_mjlab.tasks.rewards import SUPPORT_EPS_H
from ssr_mjlab.terrains.config import TERRAIN_TYPES
from ssr_mjlab.terrains.heights import _quat_yaw


class EvalMetricsAccumulator:
    """Accumulates episode-level and per-step SSR benchmark metrics across terrains."""

    def __init__(self, num_envs: int, device: torch.device | str):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.episode_peak_force = torch.zeros(num_envs, device=self.device)
        self.completed: list[dict[str, float | int]] = []

        self._safe_stance_count = 0
        self._total_stance_count = 0
        self._sym_scores: list[float] = []
        self._power_sum = 0.0
        self._power_steps = 0

    def record_step(
        self,
        *,
        env,
        torques: torch.Tensor,  # [N, 21]
        dof_vel: torch.Tensor,  # [N, 21]
        action_mean: torch.Tensor | None = None,  # [N, 21]
        mirrored_action_mean: torch.Tensor | None = None,  # [N, 21]
        dones: torch.Tensor,  # [N] bool
        terminated: torch.Tensor,  # [N] bool
        time_outs: torch.Tensor,  # [N] bool
        terrain_types: torch.Tensor,  # [N]
        foot_pos_w: torch.Tensor | None = None,
        foot_quat_w: torch.Tensor | None = None,
        foot_contacts: torch.Tensor | None = None,
        foot_forces_w: torch.Tensor | None = None,
    ) -> None:
        # 1. Safe Foothold Rate (SFR): fraction of stance foot-steps with rho < 0.1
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
            self._safe_stance_count += int((stance_rho < 0.1).sum().item())
            self._total_stance_count += int(stance_rho.numel())

        # 2. Motion Symmetry Ratio (MSR) in [0, 1]: cosine/normalized agreement with M_a(a_m)
        if action_mean is not None and mirrored_action_mean is not None:
            m_target = mirror_action(mirrored_action_mean)
            rel_err = (action_mean - m_target).abs().mean(dim=-1) / (
                action_mean.abs().mean(dim=-1) + mirrored_action_mean.abs().mean(dim=-1) + 1e-4
            )
            msr_batch = (1.0 - rel_err).clamp(0.0, 1.0)
            self._sym_scores.append(float(msr_batch.mean().item()))

        # 3. Average Power (AP) in Watts: mean sum_j |tau_j * dq_j|
        step_power = (torques * dof_vel).abs().sum(dim=-1).mean().item()
        self._power_sum += float(step_power)
        self._power_steps += 1

        # 4. Peak Foot Contact Force (PFCF) per episode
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
        msr = sum(self._sym_scores) / len(self._sym_scores) if self._sym_scores else 0.0
        ap = self._power_sum / max(self._power_steps, 1)

        per_terrain: dict[str, dict[str, float]] = {}
        for tid, tname in enumerate(TERRAIN_TYPES):
            eps = [e for e in self.completed if int(e["terrain_type"]) == tid]
            per_terrain[tname] = {
                "episodes": float(len(eps)),
                "SR": sum(float(e["success"]) for e in eps) / len(eps) if eps else 0.0,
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
