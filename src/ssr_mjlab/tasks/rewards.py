"""All 20 SSR locomotion rewards (Tables 6 & 7) + Foothold guidance r^f (Eqs. 2-3) + AMP r^s."""

from __future__ import annotations

import math

import torch

from ssr_mjlab.robots.x2_ultra.config import (
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    JOINT_VELOCITY_LIMITS,
    NUM_ACTIONS,
    STEP_DT,
)
from ssr_mjlab.terrains.config import TERRAIN_TYPE_TO_ID

_GAP_TERRAIN_ID: int = TERRAIN_TYPE_TO_ID["gap"]

_LOC_KEYS_AMP: tuple[str, ...] = (
    "lin_vel_tracking",
    "ang_vel_tracking",
    "orientation",
    "ang_vel_xy",
    "base_height",
    "action_rate",
    "smoothness",
    "dof_vel",
    "dof_torque",
    "dof_deviation",
    "dof_pos_limits",
    "dof_vel_limits",
    "dof_torque_limits",
    "stand_still",
    "single_support",
    "impact_velocity",
    "contact_slippage",
    "feet_air_time",
    "feet_stumble",
    "feet_lateral_distance",
)
_LOC_KEYS_AMP_GUARDED: tuple[str, ...] = (
    *_LOC_KEYS_AMP,
    "amp_lin_vel_guard",
)
_LOC_KEYS_NO_AMP: tuple[str, ...] = (
    *_LOC_KEYS_AMP,
    "no_amp_lin_vel_fine",
    "no_amp_joint_posture",
    "no_amp_upper_body_vel",
    "no_amp_foot_clearance",
)


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - q[..., 0:1] * t + torch.cross(xyz, t, dim=-1)


def _sample_grid_xy(
    grid: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
    wx: torch.Tensor,
    wy: torch.Tensor,
) -> torch.Tensor:
    ix = torch.floor((wx - origin_x) / resolution).long().clamp(0, grid.shape[0] - 1)
    iy = torch.floor((wy - origin_y) / resolution).long().clamp(0, grid.shape[1] - 1)
    return grid[ix, iy]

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

# Minimal task-alignment guardrails under use_amp=True (active when amp_guardrails=True; zero handcrafted gait terms)
AMP_LIN_VEL_FINE_WEIGHT: float = 0.30
AMP_SIGMA_V_FINE: float = 0.08
AMP_STALL_RATIO_DEADBAND: float = 0.50
AMP_STALL_PENALTY_WEIGHT: float = 0.60
AMP_STYLE_GATE_MIN: float = 0.25

# Conditional No-AMP proxy guidance constants (active ONLY when use_amp=False)
NO_AMP_AIR_TIME_MIN: float = 0.12  # rejects 0.06-0.10 s uneven bunny-hop landings & 5 Hz shuffling with zero 0+ moat
NO_AMP_AIR_TIME_PEAK: float = 0.22  # 1.75x stronger early alternating gradient than 0.12->0.32 s while staying flatter
NO_AMP_AIR_TIME_MAX: float = 0.70  # removes 0.40 s low-speed stair cliff (covers L13@0.3 0.66 s & 0.8 m gaps)
NO_AMP_STANCE_TIME_MAX: float = 1.20  # permits slow DS weight transfer (up to T_step=1.2 s) while blocking 1-leg hopping
NO_AMP_FEET_AIR_TIME_WEIGHT: float = 0.35  # breaks C2 bunny-hopping cleanly; slow stair alternating beats step-to
NO_AMP_AIR_TIME_LONG_WEIGHT: float = 2.0  # dense airborne penalty (> 0.70 s) blocks flamingo across all cmds
NO_AMP_DOUBLE_FLIGHT_PENALTY: float = 0.80  # kills C2 in-phase bunny-hopping (FL=0.30); <0.016/step on normal walking/gaps
NO_AMP_AIR_TIME_SHORT_WEIGHT: float = 2.5  # touchdown penalty for premature <0.22 s micro-shuffles; 0.0 on normal >=0.22 s strides
NO_AMP_LIN_VEL_FINE_WEIGHT: float = 0.50
NO_AMP_SIGMA_V_FINE: float = 0.08  # relaxed from 0.05 to preserve natural +/-0.12 m/s bipedal sway
NO_AMP_STALL_RATIO_DEADBAND: float = 0.60  # zero stall penalty during normal walking (v_proj >= 0.6 * cmd)
NO_AMP_STALL_PENALTY_WEIGHT: float = 0.60
NO_AMP_FEET_LATERAL_QUAD_WEIGHT: float = 25.0  # -0.01 at 20 cm, -0.12 at 15 cm, -0.30 at 11 cm
NO_AMP_TARGET_CLEARANCE_M: float = 0.05  # 5.0 cm one-sided min-sole threshold -> ~4.0-4.5 cm brisk walking equilibrium
NO_AMP_FOOT_CLEARANCE_WEIGHT: float = 0.25  # velocity-weighted one-sided mid-swing clearance (MJLab style, multi-terrain safe)
NO_AMP_CLEARANCE_VEL_CAP: float = 2.0  # m/s cap prevents penalty spikes during fast swings / gap leaps
NO_AMP_SOLE_HALF_SPAN_X: float = 0.094  # exact half-span of foot4_collision [-0.056, +0.132] relative to sole x=+0.038
NO_AMP_SOLE_CAPSULE_RADIUS: float = 0.015  # exact radius of foot sole capsules (world-Z sphere bottom = center_z - r)

# Canonical hip yaw/roll pairs merged into no_amp_joint_posture (exact C2 symmetry)
HIP_YAW_INDICES: tuple[int, int] = (2, 8)
HIP_ROLL_INDICES: tuple[int, int] = (1, 7)
NO_AMP_HIP_YAW_WEIGHT: float = 1.2
NO_AMP_HIP_ROLL_WEIGHT: float = 0.3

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


def _compute_motion_progress(
    v_b: torch.Tensor, omega_b: torch.Tensor, cmd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute C2-symmetric command-aligned linear & overall motion progress in [0, 1]."""
    cmd_lin_norm = cmd[:, :2].norm(dim=-1)
    has_lin_cmd = cmd_lin_norm > ZERO_CMD_EPS
    v_proj = (v_b[:, :2] * cmd[:, :2]).sum(dim=-1) / cmd_lin_norm.clamp(min=1e-6)
    lin_progress = (v_proj / cmd_lin_norm.clamp(min=ZERO_CMD_EPS)).clamp(0.0, 1.0)
    wz_abs = cmd[:, 2].abs()
    wz_proj = (omega_b[:, 2] * cmd[:, 2]) / wz_abs.clamp(min=1e-6)
    yaw_progress = (wz_proj / wz_abs.clamp(min=ZERO_CMD_EPS)).clamp(0.0, 1.0)
    move_progress = torch.where(has_lin_cmd, lin_progress, yaw_progress)
    return has_lin_cmd, lin_progress, move_progress


def _style_gate_core(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_subtree_com_w: torch.Tensor,
    root_cvel_w: torch.Tensor,
    cmd: torch.Tensor,
) -> torch.Tensor:
    root_lin_vel_w = root_cvel_w[:, 3:6] - torch.cross(
        root_cvel_w[:, 0:3], root_subtree_com_w - root_pos_w, dim=-1
    )
    v_b = _quat_rotate_inv(root_quat_w, root_lin_vel_w)
    omega_b = _quat_rotate_inv(root_quat_w, root_cvel_w[:, 0:3])
    is_zero_cmd = cmd.norm(dim=-1) <= ZERO_CMD_EPS
    _, _, move_progress = _compute_motion_progress(v_b, omega_b, cmd)
    return torch.where(
        is_zero_cmd,
        torch.ones_like(move_progress),
        AMP_STYLE_GATE_MIN + (1.0 - AMP_STYLE_GATE_MIN) * move_progress,
    )


def _locomotion_core_impl(
    *,
    use_amp: bool,
    amp_guardrails: bool = False,
    step_dt: float,
    q: torch.Tensor,
    dq: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_subtree_com_w: torch.Tensor,
    root_cvel_w: torch.Tensor,
    cmd: torch.Tensor,
    foot_pos_w: torch.Tensor,
    foot_xmat_w: torch.Tensor,
    foot_cvel_w: torch.Tensor,
    terrain_types: torch.Tensor,
    gap_ref_z: torch.Tensor,
    hf_grid: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
    a_t: torch.Tensor,
    a_t1: torch.Tensor,
    a_t2: torch.Tensor,
    delayed_actions: torch.Tensor,
    scale: torch.Tensor,
    standing_pos: torch.Tensor,
    motor_strength: torch.Tensor,
    kp: torch.Tensor,
    kd: torch.Tensor,
    tau: torch.Tensor,
    tau_max: torch.Tensor,
    dq_max: torch.Tensor,
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    contacts: torch.Tensor,
    prev_contacts: torch.Tensor,
    has_foot_contact: torch.Tensor,
    feet_air_time: torch.Tensor,
    feet_stance_time: torch.Tensor,
    single_contact: torch.Tensor,
    has_single_support: torch.Tensor,
    foot_force_w: torch.Tensor,
    gravity_vec: torch.Tensor,
    upper_idx: torch.Tensor,
    upper_pose_w: torch.Tensor,
    upper_vel_w: torch.Tensor,
    hip_yaw_idx: torch.Tensor,
    hip_roll_idx: torch.Tensor,
    sole_end_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    root_lin_vel_w = root_cvel_w[:, 3:6] - torch.cross(
        root_cvel_w[:, 0:3], root_subtree_com_w - root_pos_w, dim=-1
    )
    v_b = _quat_rotate_inv(root_quat_w, root_lin_vel_w)
    omega_b = _quat_rotate_inv(root_quat_w, root_cvel_w[:, 0:3])
    g_b = _quat_rotate_inv(root_quat_w, gravity_vec.expand_as(root_pos_w))

    foot_vel_w = foot_cvel_w[..., 3:6] - torch.cross(
        foot_cvel_w[..., 0:3], root_subtree_com_w.unsqueeze(1) - foot_pos_w, dim=-1
    )

    is_gap = terrain_types == _GAP_TERRAIN_ID
    z_feet = _sample_grid_xy(
        hf_grid, origin_x, origin_y, resolution, foot_pos_w[:, :, 0], foot_pos_w[:, :, 1]
    )  # [N, 2]
    z_feet_ground = 0.5 * (z_feet[:, 0] + z_feet[:, 1])
    z_ref = torch.where(is_gap, gap_ref_z, z_feet_ground)
    h_b = root_pos_w[:, 2] - z_ref

    target_pos = delayed_actions * scale + standing_pos
    tau_raw = motor_strength * (kp * (target_pos - q) - kd * dq)

    c_float = contacts.to(torch.float32)
    first_contact = (contacts & (~prev_contacts)).to(torch.float32)

    rel_feet_w = foot_pos_w[:, 1, :] - foot_pos_w[:, 0, :]
    rel_feet_b = _quat_rotate_inv(root_quat_w, rel_feet_w)
    d_y = rel_feet_b[:, 1].abs()

    is_zero_cmd = cmd.norm(dim=-1) <= ZERO_CMD_EPS
    cur_air_time = torch.where(
        contacts, torch.zeros_like(feet_air_time), feet_air_time + step_dt
    )
    cur_stance_time = torch.where(
        contacts, feet_stance_time + step_dt, torch.zeros_like(feet_stance_time)
    )

    inv_n = 1.0 / float(NUM_ACTIONS)
    t_lin_vel = 1.0 * torch.exp(-((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1) / SIGMA_V)
    t_ang_vel = 0.8 * torch.exp(-((omega_b[:, 2] - cmd[:, 2]) ** 2) / SIGMA_W)
    t_orient = 0.5 * torch.exp(-(g_b[:, :2] ** 2).sum(dim=-1) / SIGMA_G)
    t_ang_xy = 0.25 * torch.exp(-(omega_b[:, :2] ** 2).sum(dim=-1) / SIGMA_W)
    t_height = 0.4 * torch.exp(-((h_b - TARGET_BASE_HEIGHT) ** 2) / SIGMA_H)

    t_act_rate = -0.12 * inv_n * ((a_t - a_t1) ** 2).sum(dim=-1)
    t_smooth = -0.06 * inv_n * ((a_t - 2.0 * a_t1 + a_t2) ** 2).sum(dim=-1)
    t_dof_vel = -0.96 * inv_n * ((dq / dq_max) ** 2).sum(dim=-1)
    t_dof_trq = -0.6 * inv_n * ((tau / tau_max) ** 2).sum(dim=-1)
    t_dof_dev = -1.8 * inv_n * (q - standing_pos).abs().sum(dim=-1)

    out_pos = ((q < q_lo) | (q > q_hi)).to(torch.float32)
    out_vel = (dq.abs() > dq_max).to(torch.float32)
    out_trq = (tau_raw.abs() > tau_max).to(torch.float32)
    t_pos_lim = -1.5 * inv_n * out_pos.sum(dim=-1)
    t_vel_lim = -6.0 * inv_n * out_vel.sum(dim=-1)
    t_trq_lim = -6.0 * inv_n * out_trq.sum(dim=-1)

    t_stand = -0.12 * inv_n * (q - standing_pos).abs().sum(dim=-1) * is_zero_cmd.to(torch.float32)
    t_single = 0.2 * (is_zero_cmd | has_single_support).to(torch.float32)
    t_impact = -1.3 * ((foot_vel_w[:, :, 2] ** 2) * c_float).sum(dim=-1)
    t_slip = -0.2 * ((foot_vel_w[:, :, :2] ** 2).sum(dim=-1) * c_float).sum(dim=-1)

    f_xy = foot_force_w[:, :, :2].norm(dim=-1)
    f_z = foot_force_w[:, :, 2].abs()
    t_stumble = -2.0 * (f_xy > 3.0 * f_z).to(torch.float32).sum(dim=-1)
    lat_exp = torch.exp((d_y - MIN_FEET_DISTANCE_Y).clamp(max=0.0) / SIGMA_D)

    if use_amp:
        air_excess = (feet_air_time - TARGET_AIR_TIME).clamp(min=0.0) * first_contact
        t_air = -2.0 * air_excess.sum(dim=-1)
        t_lat = 0.08 * lat_exp
        if amp_guardrails:
            # Minimal task-alignment guardrail (strictly C2 mirror-invariant, zero penalty when lin_progress >= 0.50)
            has_lin_cmd, lin_progress, _ = _compute_motion_progress(v_b, omega_b, cmd)
            stall_deficit = (
                (AMP_STALL_RATIO_DEADBAND - lin_progress) / AMP_STALL_RATIO_DEADBAND
            ).clamp(min=0.0) * has_lin_cmd.to(torch.float32)
            t_amp_guard = (
                AMP_LIN_VEL_FINE_WEIGHT
                * torch.exp(-((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1) / AMP_SIGMA_V_FINE)
                - AMP_STALL_PENALTY_WEIGHT * stall_deficit
            )
            term_stack = torch.stack(
                (
                    t_lin_vel, t_ang_vel, t_orient, t_ang_xy, t_height,
                    t_act_rate, t_smooth, t_dof_vel, t_dof_trq, t_dof_dev,
                    t_pos_lim, t_vel_lim, t_trq_lim, t_stand, t_single,
                    t_impact, t_slip, t_air, t_stumble, t_lat,
                    t_amp_guard,
                ),
                dim=0,
            )
        else:
            term_stack = torch.stack(
                (
                    t_lin_vel, t_ang_vel, t_orient, t_ang_xy, t_height,
                    t_act_rate, t_smooth, t_dof_vel, t_dof_trq, t_dof_dev,
                    t_pos_lim, t_vel_lim, t_trq_lim, t_stand, t_single,
                    t_impact, t_slip, t_air, t_stumble, t_lat,
                ),
                dim=0,
            )
    else:
        has_lin_cmd, lin_progress, move_progress = _compute_motion_progress(v_b, omega_b, cmd)

        swing_air_t = torch.where(~contacts, cur_air_time, torch.zeros_like(cur_air_time)).sum(dim=-1)
        stance_t = torch.where(contacts, cur_stance_time, torch.zeros_like(cur_stance_time)).sum(dim=-1)
        air_ramp = (
            (swing_air_t - NO_AMP_AIR_TIME_MIN) / (NO_AMP_AIR_TIME_PEAK - NO_AMP_AIR_TIME_MIN)
        ).clamp(0.0, 1.0)
        valid_biped_swing = (
            single_contact
            & (~is_zero_cmd)
            & (swing_air_t > NO_AMP_AIR_TIME_MIN)
            & (swing_air_t < NO_AMP_AIR_TIME_MAX)
            & (stance_t < NO_AMP_STANCE_TIME_MAX)
        )
        swing_bonus = (
            NO_AMP_FEET_AIR_TIME_WEIGHT * air_ramp * move_progress * valid_biped_swing.to(torch.float32)
        )
        long_excess = (cur_air_time - NO_AMP_AIR_TIME_MAX).clamp(min=0.0)
        long_pen = -NO_AMP_AIR_TIME_LONG_WEIGHT * long_excess.sum(dim=-1)
        both_air = (~contacts).all(dim=-1) & has_foot_contact.any(dim=-1)
        double_flight_pen = -NO_AMP_DOUBLE_FLIGHT_PENALTY * both_air.to(torch.float32)
        short_deficit = (1.0 - feet_air_time / NO_AMP_AIR_TIME_PEAK).clamp(min=0.0)
        valid_short_td = (
            first_contact
            * (feet_air_time > 0.0).to(torch.float32)
            * has_foot_contact.to(torch.float32)
            * (~is_zero_cmd).to(torch.float32).unsqueeze(-1)
        )
        short_td_pen = -NO_AMP_AIR_TIME_SHORT_WEIGHT * ((short_deficit ** 2) * valid_short_td).sum(dim=-1)
        t_air = swing_bonus + long_pen + double_flight_pen + short_td_pen

        lat_deficit = (MIN_FEET_DISTANCE_Y - d_y).clamp(min=0.0)
        t_lat = 0.08 * lat_exp - NO_AMP_FEET_LATERAL_QUAD_WEIGHT * (lat_deficit ** 2)

        stall_deficit = (
            (NO_AMP_STALL_RATIO_DEADBAND - lin_progress) / NO_AMP_STALL_RATIO_DEADBAND
        ).clamp(min=0.0) * has_lin_cmd.to(torch.float32)
        t_vel_fine = (
            NO_AMP_LIN_VEL_FINE_WEIGHT
            * torch.exp(-((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1) / NO_AMP_SIGMA_V_FINE)
            - NO_AMP_STALL_PENALTY_WEIGHT * stall_deficit
        )

        q_upper_err = q[:, upper_idx] - standing_pos[upper_idx]
        dq_upper = dq[:, upper_idx]
        q_hip_yaw_err = q[:, hip_yaw_idx] - standing_pos[hip_yaw_idx]
        q_hip_roll_err = q[:, hip_roll_idx] - standing_pos[hip_roll_idx]
        yaw_relax = 1.0 / (1.0 + 2.0 * (cmd[:, 2] ** 2))
        t_posture = -(
            (upper_pose_w * (q_upper_err ** 2)).sum(dim=-1)
            + NO_AMP_HIP_YAW_WEIGHT * yaw_relax * (q_hip_yaw_err ** 2).sum(dim=-1)
            + NO_AMP_HIP_ROLL_WEIGHT * (q_hip_roll_err ** 2).sum(dim=-1)
        )
        t_ub_vel = -(upper_vel_w * (dq_upper ** 2)).sum(dim=-1)

        # Direct 3x3 site_xmat rotation avoids quat_from_matrix & TorchScript quat_apply (exact bit-for-bit match)
        end_pts_w = foot_pos_w.unsqueeze(2) + torch.einsum(
            "nfij,kj->nfki", foot_xmat_w, sole_end_offsets
        )
        z_end_ground = _sample_grid_xy(
            hf_grid, origin_x, origin_y, resolution, end_pts_w[..., 0], end_pts_w[..., 1]
        )
        h_ends = (end_pts_w[..., 2] - NO_AMP_SOLE_CAPSULE_RADIUS - z_end_ground).clamp(min=0.0)
        h_center = (foot_pos_w[:, :, 2] - z_feet).clamp(min=0.0)
        h_sole_min = torch.minimum(h_center, h_ends.amin(dim=-1))

        clear_deficit = (1.0 - h_sole_min / NO_AMP_TARGET_CLEARANCE_M).clamp(min=0.0)
        foot_vel_xy = foot_vel_w[:, :, :2].norm(dim=-1).clamp(max=NO_AMP_CLEARANCE_VEL_CAP)
        is_swing = (~contacts).to(torch.float32)
        is_moving = (~is_zero_cmd).to(torch.float32).unsqueeze(-1)
        t_clear = -NO_AMP_FOOT_CLEARANCE_WEIGHT * (
            (clear_deficit ** 2) * foot_vel_xy * is_swing * is_moving
        ).sum(dim=-1)

        term_stack = torch.stack(
            (
                t_lin_vel, t_ang_vel, t_orient, t_ang_xy, t_height,
                t_act_rate, t_smooth, t_dof_vel, t_dof_trq, t_dof_dev,
                t_pos_lim, t_vel_lim, t_trq_lim, t_stand, t_single,
                t_impact, t_slip, t_air, t_stumble, t_lat,
                t_vel_fine, t_posture, t_ub_vel, t_clear,
            ),
            dim=0,
        )

    total_l = term_stack.sum(dim=0)
    return total_l, term_stack, cur_air_time, cur_stance_time


def _locomotion_core_amp(*args):
    return _locomotion_core_impl(
        use_amp=True, amp_guardrails=False, **dict(zip(_LOC_ARG_NAMES, args, strict=True))
    )


def _locomotion_core_amp_guarded(*args):
    return _locomotion_core_impl(
        use_amp=True, amp_guardrails=True, **dict(zip(_LOC_ARG_NAMES, args, strict=True))
    )


def _locomotion_core_no_amp(*args):
    return _locomotion_core_impl(
        use_amp=False, amp_guardrails=False, **dict(zip(_LOC_ARG_NAMES, args, strict=True))
    )


def _foothold_core_stance(
    hf_grid: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
    foot_patch_offsets: torch.Tensor,
    foot_pos_w: torch.Tensor,
    foot_yaw: torch.Tensor,
    contacts_f: torch.Tensor,
    is_slope: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cy = torch.cos(foot_yaw).unsqueeze(-1)
    sy = torch.sin(foot_yaw).unsqueeze(-1)
    dx = foot_patch_offsets[:, 0].view(1, 1, -1)
    dy = foot_patch_offsets[:, 1].view(1, 1, -1)
    rx = cy * dx - sy * dy
    ry = sy * dx + cy * dy

    wx_s = foot_pos_w[:, :, 0:1] + rx
    wy_s = foot_pos_w[:, :, 1:2] + ry
    h_s = _sample_grid_xy(hf_grid, origin_x, origin_y, resolution, wx_s, wy_s)
    rho_stance = 1.0 - (
        (foot_pos_w[:, :, 2:3] - h_s) < SUPPORT_EPS_H
    ).to(torch.float32).mean(dim=-1)

    rho_tilde = torch.where(
        is_slope.unsqueeze(-1), torch.zeros_like(rho_stance), contacts_f * rho_stance
    )
    r_f = torch.exp(-(rho_tilde.sum(dim=-1) ** 2) / SIGMA_F)
    return r_f, rho_stance


def _foothold_core_active(
    hf_grid: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
    foot_patch_offsets: torch.Tensor,
    quad_offsets: torch.Tensor,
    quad_weights: torch.Tensor,
    foot_pos_w: torch.Tensor,
    foot_yaw: torch.Tensor,
    contacts_f: torch.Tensor,
    is_slope: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_quat: torch.Tensor,
    imagined_mu_b: torch.Tensor,
    imagined_sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cy = torch.cos(foot_yaw).unsqueeze(-1)
    sy = torch.sin(foot_yaw).unsqueeze(-1)
    dx = foot_patch_offsets[:, 0].view(1, 1, -1)
    dy = foot_patch_offsets[:, 1].view(1, 1, -1)
    rx = cy * dx - sy * dy
    ry = sy * dx + cy * dy

    # Stance deficiency rho(p_{i,t})
    wx_s = foot_pos_w[:, :, 0:1] + rx
    wy_s = foot_pos_w[:, :, 1:2] + ry
    h_s = _sample_grid_xy(hf_grid, origin_x, origin_y, resolution, wx_s, wy_s)
    rho_stance = 1.0 - (
        (foot_pos_w[:, :, 2:3] - h_s) < SUPPORT_EPS_H
    ).to(torch.float32).mean(dim=-1)

    # Rotate imagined foothold centers from step-t yaw-aligned base frame to world XY (exact yaw_quat match)
    w, x, y, z = ref_root_quat.unbind(dim=-1)
    ryaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cr = torch.cos(ryaw).unsqueeze(-1)
    sr = torch.sin(ryaw).unsqueeze(-1)
    mu_wx = ref_root_pos[:, 0:1] + cr * imagined_mu_b[:, :, 0] - sr * imagined_mu_b[:, :, 1]
    mu_wy = ref_root_pos[:, 1:2] + sr * imagined_mu_b[:, :, 0] + cr * imagined_mu_b[:, :, 1]

    # 5x5 deterministic Gaussian quadrature over q_{i,t} = N(mu, sigma^2 I)
    qx = mu_wx.unsqueeze(-1) + imagined_sigma.unsqueeze(-1) * quad_offsets[:, 0].view(1, 1, -1)
    qy = mu_wy.unsqueeze(-1) + imagined_sigma.unsqueeze(-1) * quad_offsets[:, 1].view(1, 1, -1)
    wx = qx.unsqueeze(-1) + rx.unsqueeze(2)
    wy = qy.unsqueeze(-1) + ry.unsqueeze(2)
    h_k = _sample_grid_xy(hf_grid, origin_x, origin_y, resolution, wx, wy)
    h_f = h_k.max(dim=-1, keepdim=True).values
    rho_samples = 1.0 - ((h_f - h_k) < SUPPORT_EPS_H).to(torch.float32).mean(dim=-1)
    rho_swing = (rho_samples * quad_weights.view(1, 1, -1)).sum(dim=-1)

    rho_tilde = contacts_f * rho_stance + (1.0 - contacts_f) * rho_swing
    rho_tilde = torch.where(is_slope.unsqueeze(-1), torch.zeros_like(rho_tilde), rho_tilde)
    r_f = torch.exp(-(rho_tilde.sum(dim=-1) ** 2) / SIGMA_F)
    return r_f, rho_stance


_LOC_ARG_NAMES: tuple[str, ...] = (
    "step_dt", "q", "dq", "root_pos_w", "root_quat_w", "root_subtree_com_w", "root_cvel_w",
    "cmd", "foot_pos_w", "foot_xmat_w", "foot_cvel_w", "terrain_types", "gap_ref_z",
    "hf_grid", "origin_x", "origin_y", "resolution",
    "a_t", "a_t1", "a_t2", "delayed_actions", "scale", "standing_pos",
    "motor_strength", "kp", "kd", "tau", "tau_max", "dq_max", "q_lo", "q_hi",
    "contacts", "prev_contacts", "has_foot_contact", "feet_air_time", "feet_stance_time",
    "single_contact", "has_single_support", "foot_force_w", "gravity_vec",
    "upper_idx", "upper_pose_w", "upper_vel_w", "hip_yaw_idx", "hip_roll_idx", "sole_end_offsets",
)


class SsrRewardComputer:
    """Computes r^l_t (20 terms), r^f_t (support deficiency), and optional r^s_t (AMP)."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        step_dt: float = STEP_DT,
        *,
        use_amp: bool = False,
        amp_guardrails: bool = True,
        compile_kernels: bool = False,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.step_dt = step_dt
        self.use_amp = bool(use_amp)
        self.amp_guardrails = bool(amp_guardrails)

        self.q_lower = torch.tensor(JOINT_POS_LOWER, dtype=torch.float32, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, dtype=torch.float32, device=self.device)
        self.dq_max = torch.tensor(JOINT_VELOCITY_LIMITS, dtype=torch.float32, device=self.device)
        self._gravity_vec = torch.tensor((0.0, 0.0, -1.0), dtype=torch.float32, device=self.device)

        self.feet_air_time = torch.zeros(num_envs, 2, device=self.device)
        self.feet_stance_time = torch.zeros(num_envs, 2, device=self.device)
        self.prev_contacts = torch.zeros(num_envs, 2, dtype=torch.bool, device=self.device)
        self.has_foot_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=self.device)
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
        self._hip_yaw_idx = torch.tensor(HIP_YAW_INDICES, dtype=torch.long, device=self.device)
        self._hip_roll_idx = torch.tensor(HIP_ROLL_INDICES, dtype=torch.long, device=self.device)
        self._sole_end_offsets = torch.tensor(
            [
                [-NO_AMP_SOLE_HALF_SPAN_X, 0.0, NO_AMP_SOLE_CAPSULE_RADIUS],
                [NO_AMP_SOLE_HALF_SPAN_X, 0.0, NO_AMP_SOLE_CAPSULE_RADIUS],
            ],
            dtype=torch.float32,
            device=self.device,
        )  # [2, 3]: rear (heel) and front (toe) capsule end sphere centers relative to *_foot_sole

        self._quad_offsets, self._quad_weights = build_gaussian_quadrature_5x5(self.device)

        if compile_kernels and self.device.type == "cuda":
            self._loc_amp_fn = torch.compile(_locomotion_core_amp, dynamic=False)
            self._loc_amp_guarded_fn = torch.compile(_locomotion_core_amp_guarded, dynamic=False)
            self._loc_no_amp_fn = torch.compile(_locomotion_core_no_amp, dynamic=False)
            self._fh_stance_fn = torch.compile(_foothold_core_stance, dynamic=False)
            self._fh_active_fn = torch.compile(_foothold_core_active, dynamic=False)
            self._style_gate_fn = torch.compile(_style_gate_core, dynamic=False)
        else:
            self._loc_amp_fn = _locomotion_core_amp
            self._loc_amp_guarded_fn = _locomotion_core_amp_guarded
            self._loc_no_amp_fn = _locomotion_core_no_amp
            self._fh_stance_fn = _foothold_core_stance
            self._fh_active_fn = _foothold_core_active
            self._style_gate_fn = _style_gate_core

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.feet_air_time[env_ids] = 0.0
        self.feet_stance_time[env_ids] = 0.0
        self.prev_contacts[env_ids] = False
        self.has_foot_contact[env_ids] = False
        self.last_rho_stance[env_ids] = 0.0
        self._single_support_hist[env_ids] = False

    @staticmethod
    def _compute_motion_progress(
        v_b: torch.Tensor, omega_b: torch.Tensor, cmd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute C2-symmetric command-aligned linear & overall motion progress in [0, 1]."""
        return _compute_motion_progress(v_b, omega_b, cmd)

    def compute_style_gate(self, env) -> torch.Tensor:
        """Multiplicative task-progress gate on r^s (1.0 on zero-cmd or pure Table 6 mode)."""
        cmd = env.ssr_commands.commands
        if not (self.use_amp and self.amp_guardrails):
            return torch.ones(cmd.shape[0], device=self.device, dtype=torch.float32)
        if hasattr(env, "_root_world_body_id") and hasattr(env, "sim"):
            return self._style_gate_fn(
                env.root_pos_w,
                env.root_quat_w,
                env.sim.data.subtree_com[:, env._root_world_body_id],
                env.sim.data.cvel[:, env._root_world_body_id],
                cmd,
            )
        robot = env.scene["robot"]
        is_zero_cmd = cmd.norm(dim=-1) <= ZERO_CMD_EPS
        _, _, move_progress = self._compute_motion_progress(
            robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b, cmd
        )
        return torch.where(
            is_zero_cmd,
            torch.ones_like(move_progress),
            AMP_STYLE_GATE_MIN + (1.0 - AMP_STYLE_GATE_MIN) * move_progress,
        )

    def compute_locomotion(self, env) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate all 20 locomotion reward terms from SSR Tables 6 & 7 (unscaled by dt)."""
        robot = env.scene["robot"]
        jctrl = env.action_manager.get_term("joint_control")
        jids = jctrl.joint_ids
        hf = env.heightfield

        contacts = env.foot_contacts_binary  # bool [N, 2]
        single_contact = contacts.sum(dim=-1) == 1
        self._single_support_hist[:, :-1] = self._single_support_hist[:, 1:].clone()
        self._single_support_hist[:, -1] = single_contact
        has_single_support = self._single_support_hist.any(dim=-1)

        soft_limits = robot.data.soft_joint_pos_limits[:, jids]
        if self.use_amp:
            if self.amp_guardrails:
                fn = self._loc_amp_guarded_fn
                keys = _LOC_KEYS_AMP_GUARDED
            else:
                fn = self._loc_amp_fn
                keys = _LOC_KEYS_AMP
        else:
            fn = self._loc_no_amp_fn
            keys = _LOC_KEYS_NO_AMP

        total_l, term_stack, cur_air_time, cur_stance_time = fn(
            self.step_dt,
            robot.data.joint_pos[:, jids],
            robot.data.joint_vel[:, jids],
            env.root_pos_w,
            env.root_quat_w,
            env.sim.data.subtree_com[:, env._root_world_body_id],
            env.sim.data.cvel[:, env._root_world_body_id],
            env.ssr_commands.commands,
            env.foot_sole_pos_w,
            env.foot_sole_xmat_w,
            env.sim.data.cvel[:, env._foot_world_body_ids, :],
            env.ssr_curriculum.terrain_types,
            env.ssr_curriculum.gap_ref_z,
            hf.grid,
            hf.origin_x,
            hf.origin_y,
            hf.resolution,
            jctrl.clipped_actions,
            jctrl.prev_action,
            jctrl.prev_prev_action,
            jctrl.delayed_actions,
            jctrl.scale,
            jctrl.standing_pos,
            jctrl.motor_strength,
            jctrl.kp,
            jctrl.kd,
            jctrl.torques,
            jctrl.effort_limits,
            self.dq_max,
            soft_limits[..., 0],
            soft_limits[..., 1],
            contacts,
            self.prev_contacts,
            self.has_foot_contact,
            self.feet_air_time,
            self.feet_stance_time,
            single_contact,
            has_single_support,
            env.foot_contact_forces_w,
            self._gravity_vec,
            self._upper_idx,
            self._upper_pose_w,
            self._upper_vel_w,
            self._hip_yaw_idx,
            self._hip_roll_idx,
            self._sole_end_offsets,
        )

        # Advance per-foot air, stance, and contact history trackers
        self.feet_air_time = cur_air_time
        self.feet_stance_time = cur_stance_time
        self.has_foot_contact |= contacts
        self.prev_contacts.copy_(contacts)

        terms = dict(zip(keys, term_stack.unbind(dim=0), strict=True))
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
        root_pos_w = env.root_pos_w
        root_quat_w = env.root_quat_w
        foot_pos_w = env.foot_sole_pos_w  # [N, 2, 3]
        foot_yaw = env.foot_sole_yaw  # [N, 2] direct from site_xmat (zero quat_from_matrix)
        contacts = env.foot_contacts_binary.to(torch.float32)  # [N, 2]
        is_slope = env.ssr_curriculum.is_slope
        hf = env.heightfield
        use_imagined = bool(
            env.ssr_curriculum.foothold_active
            and imagined_mu_b is not None
            and imagined_sigma is not None
        )

        if hasattr(hf, "grid") and hasattr(hf, "foot_patch_offsets"):
            if use_imagined:
                assert imagined_mu_b is not None and imagined_sigma is not None
                ref_root_pos = root_pos_w if imagined_root_pos_w is None else imagined_root_pos_w
                ref_root_quat = root_quat_w if imagined_root_quat_w is None else imagined_root_quat_w
                r_f, rho_stance = self._fh_active_fn(
                    hf.grid,
                    hf.origin_x,
                    hf.origin_y,
                    hf.resolution,
                    hf.foot_patch_offsets,
                    self._quad_offsets,
                    self._quad_weights,
                    foot_pos_w,
                    foot_yaw,
                    contacts,
                    is_slope,
                    ref_root_pos,
                    ref_root_quat,
                    imagined_mu_b,
                    imagined_sigma,
                )
            else:
                r_f, rho_stance = self._fh_stance_fn(
                    hf.grid,
                    hf.origin_x,
                    hf.origin_y,
                    hf.resolution,
                    hf.foot_patch_offsets,
                    foot_pos_w,
                    foot_yaw,
                    contacts,
                    is_slope,
                )
            self.last_rho_stance.copy_(rho_stance)
            return r_f

        # Fallback for mock heightfield stubs lacking raw grid tensors
        rho_stance = hf.compute_support_deficiency(
            foot_pos_w[:, :, :2], foot_yaw, sole_z=foot_pos_w[:, :, 2], eps_h=SUPPORT_EPS_H
        )
        self.last_rho_stance.copy_(rho_stance)

        if use_imagined:
            assert imagined_mu_b is not None and imagined_sigma is not None
            ref_root_pos = root_pos_w if imagined_root_pos_w is None else imagined_root_pos_w
            ref_root_quat = root_quat_w if imagined_root_quat_w is None else imagined_root_quat_w
            w, x, y, z = ref_root_quat.unbind(dim=-1)
            ryaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            cr = torch.cos(ryaw).unsqueeze(-1)
            sr = torch.sin(ryaw).unsqueeze(-1)
            mu_w = torch.stack(
                [
                    ref_root_pos[:, 0:1] + cr * imagined_mu_b[:, :, 0] - sr * imagined_mu_b[:, :, 1],
                    ref_root_pos[:, 1:2] + sr * imagined_mu_b[:, :, 0] + cr * imagined_mu_b[:, :, 1],
                ],
                dim=-1,
            )
            pts_xy = (
                mu_w.unsqueeze(2)
                + imagined_sigma.unsqueeze(-1).unsqueeze(-1)
                * self._quad_offsets.view(1, 1, -1, 2)
            )
            yaw_q = foot_yaw.unsqueeze(-1).expand(-1, -1, self._quad_offsets.shape[0])
            rho_samples = hf.compute_support_deficiency(
                pts_xy, yaw_q, sole_z=None, eps_h=SUPPORT_EPS_H
            )
            rho_swing = (rho_samples * self._quad_weights.view(1, 1, -1)).sum(dim=-1)
            rho_tilde = contacts * rho_stance + (1.0 - contacts) * rho_swing
        else:
            rho_tilde = contacts * rho_stance

        rho_tilde = torch.where(is_slope.unsqueeze(-1), torch.zeros_like(rho_tilde), rho_tilde)
        return torch.exp(-(rho_tilde.sum(dim=-1) ** 2) / SIGMA_F)
