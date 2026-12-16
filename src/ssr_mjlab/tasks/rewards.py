"""All 20 SSR locomotion rewards (Tables 6 & 7) + Foothold guidance r^f (Eqs. 2-3) + AMP r^s."""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from ssr_mjlab.robots.x2_ultra.config import (
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    JOINT_VELOCITY_LIMITS,
    NUM_ACTIONS,
    STEP_DT,
)
from ssr_mjlab.terrains.config import TERRAIN_TYPE_TO_ID
from ssr_mjlab.terrains.heights import _quat_yaw

# Exact Table 7 variance scales & targets
SIGMA_V: float = 0.25
SIGMA_W: float = 0.25
SIGMA_G: float = 0.01
SIGMA_H: float = 0.01
SIGMA_D: float = 0.03
SIGMA_F: float = 0.0625
ZERO_CMD_EPS: float = 0.15
TARGET_BASE_HEIGHT: float = 0.64
TARGET_AIR_TIME: float = 0.4
MIN_FEET_DISTANCE_Y: float = 0.22
SUPPORT_EPS_H: float = 0.03

# Conditional No-AMP proxy guidance constants (active ONLY when use_amp=False)
BIPED_AIR_TIME_MIN: float = 0.08  # 4 control steps @ 50 Hz: filters 20-60 ms micro-shuffling
BIPED_MAX_STANCE_TIME: float = 0.50  # prevents flamingo / single-leg marching exploits
NO_AMP_FEET_AIR_TIME_WEIGHT: float = 0.30
NO_AMP_LIN_VEL_FINE_WEIGHT: float = 0.50
NO_AMP_SIGMA_V_FINE: float = 0.05

# Canonical upper-body joints: waist_yaw (12), right arm (13..16), left arm (17..20)
# Mirror pairs (13,17), (14,18), (15,19), (16,20) share identical weights for exact C2 symmetry.
UPPER_BODY_INDICES: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19, 20)
UPPER_BODY_POSE_WEIGHTS: tuple[float, ...] = (
    2.0,  # waist_yaw (stabilizes waist_yaw_link depth camera)
    0.4, 0.8, 0.8, 0.8,  # right arm: shoulder_pitch (softer for natural swing), roll, yaw, elbow
    0.4, 0.8, 0.8, 0.8,  # left arm
)
UPPER_BODY_VEL_WEIGHTS: tuple[float, ...] = (
    0.04,  # waist_yaw velocity damping (suppresses 4+ rad/s reaction-wheel oscillation)
    0.005, 0.005, 0.005, 0.005,  # right arm velocity damping
    0.005, 0.005, 0.005, 0.005,  # left arm velocity damping
)

# Exact Table 6 advantage weights across the three critics
ADVANTAGE_WEIGHTS: dict[str, float] = {
    "locomotion": 1.0,
    "foothold": 0.25,
    "style": 0.2,
}


def build_gaussian_quadrature_5x5(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic 5x5 normalized offsets in [-2, 2]^2 and Gaussian weights for E_{p~q}[rho(p)]."""
    pts = torch.tensor([-1.8, -0.9, 0.0, 0.9, 1.8], device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(pts, pts, indexing="ij")
    offsets = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [25, 2]
    # Standard normal density weighting over [-2, 2]^2
    w = torch.exp(-0.5 * (offsets ** 2).sum(dim=-1))
    w = w / w.sum()
    return offsets, w


class SsrRewardComputer:
    """Computes r^l_t (20 terms), r^f_t (support deficiency), and optional r^s_t (AMP)."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        step_dt: float = STEP_DT,
        *,
        use_amp: bool = False,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.step_dt = step_dt
        self.use_amp = bool(use_amp)

        self.q_lower = torch.tensor(JOINT_POS_LOWER, dtype=torch.float32, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, dtype=torch.float32, device=self.device)
        self.dq_max = torch.tensor(JOINT_VELOCITY_LIMITS, dtype=torch.float32, device=self.device)

        self.feet_air_time = torch.zeros(num_envs, 2, device=self.device)
        self.feet_stance_time = torch.zeros(num_envs, 2, device=self.device)
        self.prev_contacts = torch.zeros(num_envs, 2, dtype=torch.bool, device=self.device)
        self.last_rho_stance = torch.zeros(num_envs, 2, device=self.device)
        window_steps = max(1, round(0.2 / step_dt))  # 10 steps for 0.2 s
        self._single_support_hist = torch.zeros(
            num_envs, window_steps, dtype=torch.bool, device=self.device
        )

        self._upper_idx = torch.tensor(UPPER_BODY_INDICES, dtype=torch.long, device=self.device)
        self._upper_pose_w = torch.tensor(
            UPPER_BODY_POSE_WEIGHTS, dtype=torch.float32, device=self.device
        )
        self._upper_vel_w = torch.tensor(
            UPPER_BODY_VEL_WEIGHTS, dtype=torch.float32, device=self.device
        )

        self._quad_offsets, self._quad_weights = build_gaussian_quadrature_5x5(self.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.feet_air_time[env_ids] = 0.0
        self.feet_stance_time[env_ids] = 0.0
        self.prev_contacts[env_ids] = False
        self.last_rho_stance[env_ids] = 0.0
        self._single_support_hist[env_ids] = False

    def compute_locomotion(self, env) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate all 20 locomotion reward terms from SSR Tables 6 & 7 (unscaled by dt)."""
        robot = env.scene["robot"]
        jctrl = env.action_manager.get_term("joint_control")
        jids = jctrl.joint_ids

        q = robot.data.joint_pos[:, jids]
        dq = robot.data.joint_vel[:, jids]
        v_b = robot.data.root_link_lin_vel_b
        omega_b = robot.data.root_link_ang_vel_b
        g_b = robot.data.projected_gravity_b
        cmd = env.ssr_commands.commands

        root_pos_w = robot.data.root_link_pos_w
        root_quat_w = robot.data.root_link_quat_w
        foot_vel_w = robot.data.site_lin_vel_w[:, env.foot_site_ids, :]  # [N, 2, 3]
        foot_pos_w = robot.data.site_pos_w[:, env.foot_site_ids, :]  # [N, 2, 3]
        is_gap = env.ssr_curriculum.terrain_types == TERRAIN_TYPE_TO_ID["gap"]
        z_feet_ground = 0.5 * (
            env.heightfield.sample_world(foot_pos_w[:, 0, :2])
            + env.heightfield.sample_world(foot_pos_w[:, 1, :2])
        )
        z_ref = torch.where(is_gap, env.ssr_curriculum.gap_ref_z, z_feet_ground)
        h_b = root_pos_w[:, 2] - z_ref

        a_t = jctrl.clipped_actions
        a_t1 = jctrl.prev_action
        a_t2 = jctrl.prev_prev_action

        # Compute unclipped raw PD torque for dof_torque_limits (Table 6)
        target_pos = jctrl.delayed_actions * jctrl.scale + jctrl.standing_pos
        tau_raw = jctrl.motor_strength * (jctrl.kp * (target_pos - q) - jctrl.kd * dq)
        tau = jctrl.torques
        tau_max = jctrl.effort_limits

        # Foot states in canonical [right, left] order
        contacts = env.foot_contacts_binary  # bool [N, 2]
        c_float = contacts.to(torch.float32)
        first_contact = (contacts & (~self.prev_contacts)).to(torch.float32)

        foot_force_w = env.foot_contact_forces_w  # [N, 2, 3] (ground reaction on foot)

        # Lateral distance between feet in base frame
        rel_feet_w = foot_pos_w[:, 1, :] - foot_pos_w[:, 0, :]
        rel_feet_b = quat_apply_inverse(root_quat_w, rel_feet_w)
        d_y = rel_feet_b[:, 1].abs()

        # Table 6 item 15: 1[||u_t||_2 <= eps or exists t' in [t - 0.2 s, t] s.t. n_con(t') == 1]
        is_zero_cmd = cmd.norm(dim=-1) <= ZERO_CMD_EPS
        single_contact = contacts.sum(dim=-1) == 1
        self._single_support_hist[:, :-1] = self._single_support_hist[:, 1:].clone()
        self._single_support_hist[:, -1] = single_contact
        has_single_support = self._single_support_hist.any(dim=-1)

        # Compute current-step air & stance durations (preserving pre-step air_time for first_contact)
        cur_air_time = torch.where(
            contacts, torch.zeros_like(self.feet_air_time), self.feet_air_time + self.step_dt
        )
        cur_stance_time = torch.where(
            contacts,
            self.feet_stance_time + self.step_dt,
            torch.zeros_like(self.feet_stance_time),
        )

        terms: dict[str, torch.Tensor] = {}
        terms["lin_vel_tracking"] = 1.0 * torch.exp(
            -((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1) / SIGMA_V
        )
        terms["ang_vel_tracking"] = 0.8 * torch.exp(
            -((omega_b[:, 2] - cmd[:, 2]) ** 2) / SIGMA_W
        )
        terms["orientation"] = 0.5 * torch.exp(-(g_b[:, :2] ** 2).sum(dim=-1) / SIGMA_G)
        terms["ang_vel_xy"] = 0.25 * torch.exp(-(omega_b[:, :2] ** 2).sum(dim=-1) / SIGMA_W)
        terms["base_height"] = 0.4 * torch.exp(-((h_b - TARGET_BASE_HEIGHT) ** 2) / SIGMA_H)

        inv_n = 1.0 / float(NUM_ACTIONS)
        terms["action_rate"] = -0.12 * inv_n * ((a_t - a_t1) ** 2).sum(dim=-1)
        terms["smoothness"] = -0.06 * inv_n * ((a_t - 2.0 * a_t1 + a_t2) ** 2).sum(dim=-1)
        terms["dof_vel"] = -0.96 * inv_n * ((dq / self.dq_max) ** 2).sum(dim=-1)
        terms["dof_torque"] = -0.6 * inv_n * ((tau / tau_max) ** 2).sum(dim=-1)
        terms["dof_deviation"] = -1.8 * inv_n * (q - jctrl.standing_pos).abs().sum(dim=-1)

        soft_limits = robot.data.soft_joint_pos_limits[:, jids]
        q_lo = soft_limits[..., 0]
        q_hi = soft_limits[..., 1]
        out_pos = ((q < q_lo) | (q > q_hi)).to(torch.float32)
        out_vel = (dq.abs() > self.dq_max).to(torch.float32)
        out_trq = (tau_raw.abs() > tau_max).to(torch.float32)
        terms["dof_pos_limits"] = -1.5 * inv_n * out_pos.sum(dim=-1)
        terms["dof_vel_limits"] = -6.0 * inv_n * out_vel.sum(dim=-1)
        terms["dof_torque_limits"] = -6.0 * inv_n * out_trq.sum(dim=-1)

        terms["stand_still"] = (
            -0.12
            * inv_n
            * (q - jctrl.standing_pos).abs().sum(dim=-1)
            * is_zero_cmd.to(torch.float32)
        )
        terms["single_support"] = 0.2 * (is_zero_cmd | has_single_support).to(torch.float32)
        terms["impact_velocity"] = -1.3 * ((foot_vel_w[:, :, 2] ** 2) * c_float).sum(dim=-1)
        terms["contact_slippage"] = -0.2 * (
            (foot_vel_w[:, :, :2] ** 2).sum(dim=-1) * c_float
        ).sum(dim=-1)
        if self.use_amp:
            # Pure SSR Table 6: penalize overly long swing air time (> 0.4 s) at touchdown
            air_excess = (self.feet_air_time - TARGET_AIR_TIME).clamp(min=0.0) * first_contact
            terms["feet_air_time"] = -2.0 * air_excess.sum(dim=-1)
        else:
            # No-AMP positive bipedal alternating gait window: integral = w * clip(t_air - 0.08, 0, 0.32)
            # Peaks uniquely at t_air = 0.40 s while blocking shuffling, flamingo, single-leg march, and hops.
            swing_air_t = torch.where(
                ~contacts, cur_air_time, torch.zeros_like(cur_air_time)
            ).sum(dim=-1)
            stance_t = torch.where(
                contacts, cur_stance_time, torch.zeros_like(cur_stance_time)
            ).sum(dim=-1)
            valid_biped_swing = (
                single_contact
                & (~is_zero_cmd)
                & (swing_air_t > BIPED_AIR_TIME_MIN)
                & (swing_air_t < TARGET_AIR_TIME)
                & (stance_t < BIPED_MAX_STANCE_TIME)
            )
            terms["feet_air_time"] = NO_AMP_FEET_AIR_TIME_WEIGHT * valid_biped_swing.to(
                torch.float32
            )
        f_xy = foot_force_w[:, :, :2].norm(dim=-1)
        f_z = foot_force_w[:, :, 2].abs()
        terms["feet_stumble"] = -2.0 * (f_xy > 3.0 * f_z).to(torch.float32).sum(dim=-1)
        terms["feet_lateral_distance"] = 0.08 * torch.exp(
            (d_y - MIN_FEET_DISTANCE_Y).clamp(max=0.0) / SIGMA_D
        )

        if not self.use_amp:
            # Conditional No-AMP proxy guidance (strictly C2 mirror-invariant; preserves Table 14 gains)
            terms["no_amp_lin_vel_fine"] = NO_AMP_LIN_VEL_FINE_WEIGHT * torch.exp(
                -((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1) / NO_AMP_SIGMA_V_FINE
            )
            q_upper_err = q[:, self._upper_idx] - jctrl.standing_pos[self._upper_idx]
            dq_upper = dq[:, self._upper_idx]
            terms["no_amp_upper_body_pose"] = -(
                self._upper_pose_w * (q_upper_err ** 2)
            ).sum(dim=-1)
            terms["no_amp_upper_body_vel"] = -(
                self._upper_vel_w * (dq_upper ** 2)
            ).sum(dim=-1)

        # Advance per-foot air and stance timers
        self.feet_air_time = cur_air_time
        self.feet_stance_time = cur_stance_time
        self.prev_contacts.copy_(contacts)

        total_l = torch.stack(list(terms.values()), dim=0).sum(dim=0)
        return total_l, terms

    def compute_foothold(
        self,
        env,
        imagined_mu_b: torch.Tensor | None = None,
        imagined_sigma: torch.Tensor | None = None,
        imagined_root_pos_w: torch.Tensor | None = None,
        imagined_root_quat_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Eq. (3) foothold support-deficiency reward r^f_t (unscaled by dt)."""
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_link_pos_w
        root_quat_w = robot.data.root_link_quat_w
        foot_pos_w = robot.data.site_pos_w[:, env.foot_site_ids, :]  # [N, 2, 3]
        foot_quat_w = robot.data.site_quat_w[:, env.foot_site_ids, :]  # [N, 2, 4]
        contacts = env.foot_contacts_binary.to(torch.float32)  # [N, 2]

        # Extract true yaw for each foot in world frame
        foot_yaw = _quat_yaw(foot_quat_w)

        # Stance deficiency rho(p_{i,t})
        rho_stance = env.heightfield.compute_support_deficiency(
            foot_pos_w[:, :, :2], foot_yaw, sole_z=foot_pos_w[:, :, 2], eps_h=SUPPORT_EPS_H
        )  # [N, 2]
        self.last_rho_stance.copy_(rho_stance)

        if (
            env.ssr_curriculum.foothold_active
            and imagined_mu_b is not None
            and imagined_sigma is not None
        ):
            # Convert imagined foothold centers from step-t yaw-aligned horizontal base frame to world XY
            ref_root_pos = root_pos_w if imagined_root_pos_w is None else imagined_root_pos_w
            ref_root_quat = root_quat_w if imagined_root_quat_w is None else imagined_root_quat_w
            mu_3d_b = torch.zeros(
                env.num_envs, 2, 3, device=self.device, dtype=torch.float32
            )
            mu_3d_b[:, :, :2] = imagined_mu_b
            q_rep = yaw_quat(ref_root_quat).unsqueeze(1).expand(-1, 2, -1)
            mu_w = ref_root_pos[:, :2].unsqueeze(1) + quat_apply(q_rep, mu_3d_b)[:, :, :2]

            # 5x5 deterministic Gaussian quadrature over q_{i,t} = N(mu, sigma^2 I)
            # offsets: [25, 2], weights: [25]
            pts_xy = (
                mu_w.unsqueeze(2)
                + imagined_sigma.unsqueeze(-1).unsqueeze(-1)
                * self._quad_offsets.view(1, 1, 25, 2)
            )  # [N, 2, 25, 2]
            yaw_25 = foot_yaw.unsqueeze(-1).expand(-1, -1, 25)
            rho_samples = env.heightfield.compute_support_deficiency(
                pts_xy, yaw_25, sole_z=None, eps_h=SUPPORT_EPS_H
            )  # [N, 2, 25]
            rho_swing = (rho_samples * self._quad_weights.view(1, 1, 25)).sum(dim=-1)
            rho_tilde = contacts * rho_stance + (1.0 - contacts) * rho_swing
        else:
            # Before global_mean_level > 2: evaluate actual contact support only
            rho_tilde = contacts * rho_stance

        # Footnote 1 in Table 6: on continuous slopes set rho_tilde = 0 (r^f = 1)
        is_slope = env.ssr_curriculum.is_slope.unsqueeze(-1)
        rho_tilde = torch.where(is_slope, torch.zeros_like(rho_tilde), rho_tilde)

        return torch.exp(-(rho_tilde.sum(dim=-1) ** 2) / SIGMA_F)
