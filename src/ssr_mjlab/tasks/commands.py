"""Two-stage locomotion command sampling (SSR Appendix A.2, Tables 4 & 5)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from ssr_mjlab.tasks.rewards import ZERO_CMD_EPS
from ssr_mjlab.terrains.config import TERRAIN_TYPE_TO_ID

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.viewer.debug_visualizer import DebugVisualizer

_SLOPE_ID = TERRAIN_TYPE_TO_ID["slope"]
_STAIRS_ID = TERRAIN_TYPE_TO_ID["stairs"]
_DISCRETE_ID = TERRAIN_TYPE_TO_ID["discrete"]
_GAP_ID = TERRAIN_TYPE_TO_ID["gap"]
_PLATFORM_ID = TERRAIN_TYPE_TO_ID["platform"]


def _wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angles), torch.cos(angles))


def _root_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(dim=-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


class SsrCommandManager:
    """Samples Stage-1 world-frame traversal commands and Stage-2 omnidirectional commands."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        resample_interval_s: float = 10.0,
        heading_gain: float = 1.0,
        zero_cmd_prob: float = 0.05,
        debug_vis_enabled: bool = True,
        viz_z_offset: float = 1.4,
        viz_scale: float = 0.5,
        viz_width: float = 0.015,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.resample_interval_s = resample_interval_s
        self.heading_gain = heading_gain
        self.zero_cmd_prob = zero_cmd_prob
        self.debug_vis_enabled = debug_vis_enabled
        self.viz_z_offset = viz_z_offset
        self.viz_scale = viz_scale
        self.viz_width = viz_width

        self.world_fwd_speed = torch.zeros(num_envs, device=self.device)
        self.target_heading = torch.zeros(num_envs, device=self.device)
        self.omni_cmd = torch.zeros(num_envs, 3, device=self.device)
        self.omnidirectional_mask = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.commands = torch.zeros(num_envs, 3, device=self.device)  # [vx, vy, wz] in base frame
        self.timer_s = torch.zeros(num_envs, device=self.device)
        self.is_standing = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.fixed_mode: bool = False
        self.fixed_world_fwd_speed: float = 0.0
        self.fixed_target_heading: float = 0.0

    def set_fixed_command(self, fwd_speed: float, target_heading: float = 0.0) -> None:
        """Lock all environments to a deterministic Stage-1 forward speed and heading."""
        self.fixed_mode = True
        self.fixed_world_fwd_speed = float(fwd_speed)
        self.fixed_target_heading = float(target_heading)
        self.world_fwd_speed.fill_(self.fixed_world_fwd_speed)
        self.target_heading.fill_(self.fixed_target_heading)
        self.is_standing.fill_(abs(self.fixed_world_fwd_speed) < 1e-6)
        self.omni_cmd.zero_()
        self.omni_cmd[:, 0] = self.fixed_world_fwd_speed
        self.timer_s.fill_(0.0)

    def clear_fixed_command(self) -> None:
        self.fixed_mode = False

    def resample(
        self,
        env_ids: torch.Tensor,
        terrain_type_ids: torch.Tensor,
        omnidirectional_mask: torch.Tensor,
        *,
        slope_sign_lock: torch.Tensor | None = None,
    ) -> None:
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        ttypes = terrain_type_ids[env_ids]
        omni = omnidirectional_mask[env_ids]
        self.omnidirectional_mask[env_ids] = omni

        # Stage 1 (Table 4): world +X speed & target heading
        fwd = torch.zeros(k, device=self.device)
        head_deg = torch.zeros(k, device=self.device)

        slope_m = ttypes == _SLOPE_ID
        stairs_disc_m = (ttypes == _STAIRS_ID) | (ttypes == _DISCRETE_ID)
        gap_plat_m = (ttypes == _GAP_ID) | (ttypes == _PLATFORM_ID)

        if slope_m.any():
            n = int(slope_m.sum())
            mag = torch.empty(n, device=self.device).uniform_(ZERO_CMD_EPS, 1.0)
            if slope_sign_lock is not None:
                sign = torch.where(slope_sign_lock[env_ids][slope_m] < 0.0, -1.0, 1.0)
            else:
                sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            fwd[slope_m] = mag * sign
            head_deg[slope_m] = torch.empty(n, device=self.device).uniform_(-80.0, 80.0)
        if stairs_disc_m.any():
            n = int(stairs_disc_m.sum())
            fwd[stairs_disc_m] = torch.empty(n, device=self.device).uniform_(ZERO_CMD_EPS, 1.2)
            head_deg[stairs_disc_m] = torch.empty(n, device=self.device).uniform_(-30.0, 30.0)
        if gap_plat_m.any():
            n = int(gap_plat_m.sum())
            fwd[gap_plat_m] = torch.empty(n, device=self.device).uniform_(ZERO_CMD_EPS, 1.2)
            head_deg[gap_plat_m] = torch.empty(n, device=self.device).uniform_(-15.0, 15.0)

        if self.fixed_mode:
            self.world_fwd_speed[env_ids] = self.fixed_world_fwd_speed
            self.target_heading[env_ids] = self.fixed_target_heading
            self.is_standing[env_ids] = abs(self.fixed_world_fwd_speed) < 1e-6
            self.omni_cmd[env_ids] = 0.0
            self.omni_cmd[env_ids, 0] = self.fixed_world_fwd_speed
            self.timer_s[env_ids] = 0.0
            return

        # Small fraction of zero commands so stand-still & single-support stabilization fires occasionally
        stand_m = torch.rand(k, device=self.device) < self.zero_cmd_prob
        fwd[stand_m] = 0.0
        self.is_standing[env_ids] = stand_m

        self.world_fwd_speed[env_ids] = fwd
        self.target_heading[env_ids] = head_deg * (math.pi / 180.0)

        # Stage 2 (Table 5): omnidirectional commands in base frame
        omni_vx = torch.empty(k, device=self.device).uniform_(-1.0, 1.0)
        omni_vy = torch.empty(k, device=self.device).uniform_(-0.4, 0.4)
        omni_wz = torch.empty(k, device=self.device).uniform_(-1.2, 1.2)
        omni_cmd = torch.stack([omni_vx, omni_vy, omni_wz], dim=-1)
        omni_stand = stand_m | (omni_cmd.norm(dim=-1) <= ZERO_CMD_EPS)
        omni_cmd[omni_stand] = 0.0
        self.omni_cmd[env_ids] = omni_cmd
        self.timer_s[env_ids] = 0.0

    def update(
        self,
        dt: float,
        root_quat_wxyz: torch.Tensor,
        terrain_type_ids: torch.Tensor,
        omnidirectional_mask: torch.Tensor,
        *,
        slope_sign_lock: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.fixed_mode:
            self.timer_s += dt
            due = (self.timer_s >= self.resample_interval_s).nonzero(as_tuple=True)[0]
            if len(due) > 0:
                self.resample(
                    due,
                    terrain_type_ids,
                    omnidirectional_mask,
                    slope_sign_lock=slope_sign_lock,
                )

        self.omnidirectional_mask.copy_(omnidirectional_mask)
        yaw = _root_yaw(root_quat_wxyz)

        # Project Stage-1 world-X speed & heading onto current base frame
        # v_world = [v_fwd, 0] -> base frame: vx = v_fwd * cos(yaw), vy = -v_fwd * sin(yaw)
        vx_s1 = self.world_fwd_speed * torch.cos(yaw)
        vy_s1 = -self.world_fwd_speed * torch.sin(yaw)
        wz_s1 = (self.heading_gain * _wrap_to_pi(self.target_heading - yaw)).clamp(-1.0, 1.0)
        cmd_s1 = torch.stack([vx_s1, vy_s1, wz_s1], dim=-1)
        cmd_s1 = torch.where(self.is_standing.unsqueeze(-1), torch.zeros_like(cmd_s1), cmd_s1)

        self.commands.copy_(torch.where(omnidirectional_mask.unsqueeze(-1), self.omni_cmd, cmd_s1))
        return self.commands

    def update_subset(
        self,
        env_ids: torch.Tensor,
        root_quat_wxyz_sub: torch.Tensor,
        omnidirectional_mask_sub: torch.Tensor,
    ) -> None:
        """Re-project commands for a subset of freshly reset environments (dt=0, no timer advance)."""
        if len(env_ids) == 0:
            return
        self.omnidirectional_mask[env_ids] = omnidirectional_mask_sub
        yaw = _root_yaw(root_quat_wxyz_sub)
        fwd = self.world_fwd_speed[env_ids]
        vx_s1 = fwd * torch.cos(yaw)
        vy_s1 = -fwd * torch.sin(yaw)
        wz_s1 = (self.heading_gain * _wrap_to_pi(self.target_heading[env_ids] - yaw)).clamp(
            -1.0, 1.0
        )
        cmd_s1 = torch.stack([vx_s1, vy_s1, wz_s1], dim=-1)
        cmd_s1 = torch.where(
            self.is_standing[env_ids].unsqueeze(-1), torch.zeros_like(cmd_s1), cmd_s1
        )
        self.commands[env_ids] = torch.where(
            omnidirectional_mask_sub.unsqueeze(-1), self.omni_cmd[env_ids], cmd_s1
        )

    def debug_vis(self, visualizer: DebugVisualizer, robot: Entity) -> None:
        """Draw target command and actual base velocity arrows (matching MJLab/CReF convention)."""
        if not self.debug_vis_enabled:
            return
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return

        cmds = self.commands.detach().cpu().numpy()
        base_pos_ws = robot.data.root_link_pos_w.detach().cpu().numpy()
        base_mat_ws = matrix_from_quat(robot.data.root_link_quat_w).detach().cpu().numpy()
        lin_vel_bs = robot.data.root_link_lin_vel_b.detach().cpu().numpy()
        ang_vel_bs = robot.data.root_link_ang_vel_b.detach().cpu().numpy()

        scale = self.viz_scale
        origin_b = np.array([0.0, 0.0, self.viz_z_offset], dtype=np.float64) * scale

        for batch in env_indices:
            base_pos_w = base_pos_ws[batch]
            if np.linalg.norm(base_pos_w) < 1e-6:
                continue

            base_mat_w = base_mat_ws[batch]
            cmd = cmds[batch]
            lin_vel_b = lin_vel_bs[batch]
            ang_vel_b = ang_vel_bs[batch]

            origin_w = base_pos_w + base_mat_w @ origin_b
            arrows = (
                # Target linear velocity (blue) & target angular velocity (green)
                (np.array([cmd[0], cmd[1], 0.0], dtype=np.float64), (0.2, 0.2, 0.6, 0.6)),
                (np.array([0.0, 0.0, cmd[2]], dtype=np.float64), (0.2, 0.6, 0.2, 0.6)),
                # Current linear velocity (cyan) & current angular velocity (light green)
                (np.array([lin_vel_b[0], lin_vel_b[1], 0.0], dtype=np.float64), (0.0, 0.6, 1.0, 0.7)),
                (np.array([0.0, 0.0, ang_vel_b[2]], dtype=np.float64), (0.0, 1.0, 0.4, 0.7)),
            )
            for vec_b, color in arrows:
                end_w = origin_w + base_mat_w @ (vec_b * scale)
                if np.linalg.norm(end_w - origin_w) >= 1e-6:
                    visualizer.add_arrow(origin_w, end_w, color=color, width=self.viz_width)
