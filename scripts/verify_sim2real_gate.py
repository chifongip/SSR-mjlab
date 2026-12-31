#!/usr/bin/env python3
"""Offline 31-DoF Sim2Real acceptance gate for AgiBot X2 Ultra SSR ONNX / PyTorch policies.

Verifies that a trained policy is safe for real-robot deployment BEFORE touching hardware:
  Gate 1 — Open-loop Jacobian & virtual damping bounds (catches zero-noise high-gain / negative-damping policies).
  Gate 2 — Full 31-DoF closed-loop MuJoCo stress sweep (unwelded waist/wrists/head with real PD gains,
           delays 0/10/20/30/40 ms, real X2 sensor noise, initial 8 deg tilt, standing + walking).
  Gate 3 — Optional real-robot log Tick-0 step-kick regression check against captured flight telemetry.

Usage::

    ./sim2sim-env.sh run python scripts/verify_sim2real_gate.py \
        --model runs/ssr_x2_head/<run>/policy.onnx \
        --real-log out/x2_ssr_sim2real/logs/20261231_144147_ssr_real.npz
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from typing import Any  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from ssr_mjlab.robots.x2_ultra.config import (  # noqa: E402
    ACTION_CLIP,
    ALL_EFFORT_LIMITS_NM,
    CAMERA_PRESETS,
    CANONICAL_JOINT_NAMES,
    CONTROL_DECIMATION,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    FIXED_JOINT_NAMES,
    JOINT_KD,
    JOINT_KP,
    JOINT_SCALE,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
    OBS_CLIP,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    PHYSICS_DT,
    get_camera_mount,
)
from ssr_mjlab.sim2sim.depth import CROP_SIZE, MujocoDepthCamera  # noqa: E402
from ssr_mjlab.sim2sim.policy import SsrOnnxRunner, resolve_onnx_model  # noqa: E402
from ssr_mjlab.sim2sim.scene import (  # noqa: E402
    CourseModelInfo,
    build_sim2sim_model,
    quat_rotate_inverse,
    reset_robot_to_standing,
)

# Default deploy/x2_sim2real FULL_JOINT_NAMES order when sibling metadata.json is absent.
_DEFAULT_REAL_LOG_JOINT_NAMES: tuple[str, ...] = (
    # Leg (0..11)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Waist (12..14)
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    # Right arm (15..21)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    # Left arm (22..28)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    # Head (29..30)
    "head_yaw_joint",
    "head_pitch_joint",
)


@dataclass(frozen=True)
class GateThresholds:
    """Acceptance thresholds calibrated from failing SSR log vs real-validated RoboJuDo policy."""

    # Gate 1: Open-loop Jacobian & virtual damping
    max_sigma_dq: float = 0.30
    max_sigma_omega: float = 0.65
    min_leg_kd_virt: float = -1.0  # Nm*s/rad (old failing SSR reached -4.8)

    # Gate 2A: Standing sweep across 0..40 ms delay with real noise + 8 deg tilt
    stand_min_base_z: float = 0.50
    stand_max_tilt_deg: float = 25.0
    stand_max_wy_std: float = 0.45
    stand_max_da_rms: float = 0.25
    stand_max_wp_dq: float = 1.50
    stand_max_hf_ratio: float = 0.35
    stand_hf_min_wy_std: float = 0.12  # Ignore white-noise spectrum ratio when wy_std is tiny

    # Gate 2B: Commanded walking at 20 ms delay + real noise
    walk_min_base_z: float = 0.48
    walk_max_tilt_deg: float = 30.0
    walk_min_vx_ratio: float = 0.40  # Mean vx >= 0.40 * cmd_vx
    walk_min_vy_ratio: float = 0.25  # Mean vy >= 0.25 * cmd_vy
    walk_min_wz_ratio: float = 0.30  # Mean wz >= 0.30 * cmd_wz

    # Gate 3: Real-log Tick-0 step-kick regression check
    tick0_max_a_rms: float = 0.40
    tick0_max_a_abs: float = 1.20


def _euler_rpy_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    q_xyzw = Rotation.from_euler(
        "xyz",
        [math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)],
    ).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _quat_tilt_deg(quat_wxyz: np.ndarray) -> float:
    g_b = quat_rotate_inverse(quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    cos_theta = float(np.clip(-g_b[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def _hf_power_ratio(signal: np.ndarray, sample_rate_hz: float = 50.0, f_lo: float = 8.0, f_hi: float = 20.0) -> float:
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 8:
        return 0.0
    x = x - np.mean(x)
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)
    total = float(np.sum(spec[1:]))
    if total <= 1e-12:
        return 0.0
    band = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.sum(spec[band]) / total)


def _eval_onnx_fixed_point(
    runner: SsrOnnxRunner,
    base_history: np.ndarray,
    base_gru_h: np.ndarray,
    depth_in: np.ndarray,
    proprio_last: np.ndarray,
) -> np.ndarray:
    """Evaluate action_mean (clipped) with frozen history[:-1] and frozen gru_h."""
    hist = base_history.copy()
    hist[0, -1, :] = np.clip(proprio_last, -float(OBS_CLIP), float(OBS_CLIP))
    action_mean, _ = runner.session.run(
        ["action_mean", "gru_h_out"],
        {
            "proprio_history": hist,
            "depth": depth_in,
            "gru_h_in": base_gru_h,
        },
    )
    return np.clip(action_mean[0], -float(ACTION_CLIP), float(ACTION_CLIP)).astype(np.float64)


def run_jacobian_gate(
    runner: SsrOnnxRunner,
    standing_depth: np.ndarray,
    thresholds: GateThresholds = GateThresholds(),
) -> dict[str, Any]:
    """Gate 1: Centered finite-difference Jacobian and virtual damping check at standing."""
    runner.reset()
    q_def = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
    dq_zero = np.zeros(NUM_ACTIONS, dtype=np.float32)
    quat_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    omega_zero = np.zeros(3, dtype=np.float32)
    depth_norm = np.asarray(standing_depth, dtype=np.float32).reshape(CROP_SIZE, CROP_SIZE)

    # Settle GRU and 5-frame proprio history at nominal standing.
    for _ in range(10):
        runner.infer_target_q(
            base_quat_wxyz=quat_id,
            base_ang_vel_b=omega_zero,
            cmd_vel=(0.0, 0.0, 0.0),
            q_canon=q_def,
            dq_canon=dq_zero,
            depth=depth_norm,
        )

    base_hist = runner.proprio_history.copy()
    base_gru_h = runner.gru_h.copy()
    base_p = base_hist[0, -1, :].copy()
    depth_in = depth_norm.reshape(1, 1, CROP_SIZE, CROP_SIZE)
    act_scale = np.asarray(JOINT_SCALE, dtype=np.float64)
    kp = np.asarray(JOINT_KP, dtype=np.float64)

    # Proprio layout (72): [omega*0.25 (0:3), g_b (3:6), cmd (6:9), q_rel (9:30), dq*0.05 (30:51), prev_a (51:72)]
    eps_omega = 0.05  # rad/s
    J_omega = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)
    for k in range(3):
        p_pos = base_p.copy()
        p_neg = base_p.copy()
        p_pos[k] += eps_omega * float(OBS_SCALE_ANG_VEL)
        p_neg[k] -= eps_omega * float(OBS_SCALE_ANG_VEL)
        a_pos = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_pos)
        a_neg = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_neg)
        J_omega[:, k] = act_scale * (a_pos - a_neg) / (2.0 * eps_omega)

    eps_g = 0.02
    J_g = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)
    for k in range(3):
        p_pos = base_p.copy()
        p_neg = base_p.copy()
        p_pos[3 + k] += eps_g
        p_neg[3 + k] -= eps_g
        a_pos = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_pos)
        a_neg = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_neg)
        J_g[:, k] = act_scale * (a_pos - a_neg) / (2.0 * eps_g)

    eps_dq = 0.10  # rad/s
    J_dq = np.zeros((NUM_ACTIONS, NUM_ACTIONS), dtype=np.float64)
    for k in range(NUM_ACTIONS):
        p_pos = base_p.copy()
        p_neg = base_p.copy()
        p_pos[30 + k] += eps_dq * float(OBS_SCALE_DOF_VEL)
        p_neg[30 + k] -= eps_dq * float(OBS_SCALE_DOF_VEL)
        a_pos = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_pos)
        a_neg = _eval_onnx_fixed_point(runner, base_hist, base_gru_h, depth_in, p_neg)
        J_dq[:, k] = act_scale * (a_pos - a_neg) / (2.0 * eps_dq)

    sigma_dq = float(np.linalg.svd(J_dq, compute_uv=False)[0])
    sigma_omega = float(np.linalg.svd(J_omega, compute_uv=False)[0])
    sigma_g = float(np.linalg.svd(J_g, compute_uv=False)[0])
    kd_virt = -kp * np.diag(J_dq)
    leg_kd_virt = kd_virt[:12]
    min_leg_idx = int(np.argmin(leg_kd_virt))
    min_leg_kd = float(leg_kd_virt[min_leg_idx])
    max_leg_idx = int(np.argmax(leg_kd_virt))
    max_leg_kd = float(leg_kd_virt[max_leg_idx])

    failures: list[str] = []
    if sigma_dq > thresholds.max_sigma_dq:
        failures.append(f"sigma_max(dq)={sigma_dq:.3f} > {thresholds.max_sigma_dq:.3f}")
    if sigma_omega > thresholds.max_sigma_omega:
        failures.append(f"sigma_max(omega)={sigma_omega:.3f} > {thresholds.max_sigma_omega:.3f}")
    if min_leg_kd < thresholds.min_leg_kd_virt:
        failures.append(
            f"min_leg_kd_virt={min_leg_kd:.2f} ({CANONICAL_JOINT_NAMES[min_leg_idx]}) "
            f"< {thresholds.min_leg_kd_virt:.2f}"
        )

    return {
        "passed": len(failures) == 0,
        "sigma_max_dq": sigma_dq,
        "sigma_max_omega": sigma_omega,
        "sigma_max_g": sigma_g,
        "min_leg_kd_virt": min_leg_kd,
        "min_leg_kd_virt_joint": CANONICAL_JOINT_NAMES[min_leg_idx],
        "max_leg_kd_virt": max_leg_kd,
        "max_leg_kd_virt_joint": CANONICAL_JOINT_NAMES[max_leg_idx],
        "kd_virt_by_joint": {
            CANONICAL_JOINT_NAMES[i]: round(float(kd_virt[i]), 3) for i in range(NUM_ACTIONS)
        },
        "failures": failures,
    }


def _simulate_31dof_trial(
    runner: SsrOnnxRunner,
    info: CourseModelInfo,
    depth_camera: MujocoDepthCamera,
    *,
    cmd_vel: tuple[float, float, float],
    delay_ms: int,
    duration_s: float,
    init_pitch_deg: float,
    init_roll_deg: float,
    noise_dq_std: float,
    noise_gyro_std: float,
    noise_q_std: float,
    min_base_z: float,
    max_tilt_deg: float,
    seed: int,
) -> dict[str, Any]:
    """Run one deterministic 31-DoF closed-loop trial with sub-step action delay and sensor noise."""
    mj_model = info.mj_model
    mj_data = mujoco.MjData(mj_model)
    reset_robot_to_standing(info, mj_data, DEFAULT_ROOT_POS)
    mj_data.qpos[3:7] = _euler_rpy_to_quat_wxyz(init_roll_deg, init_pitch_deg, 0.0)
    mujoco.mj_forward(mj_model, mj_data)

    runner.reset()
    rng = np.random.default_rng(seed)
    kp = np.asarray(JOINT_KP, dtype=np.float64)
    kd = np.asarray(JOINT_KD, dtype=np.float64)
    fixed_q0 = np.asarray(FIXED_DEFAULT_JOINT_POS, dtype=np.float64)
    fixed_kp = np.asarray(FIXED_JOINT_KP, dtype=np.float64)
    fixed_kd = np.asarray(FIXED_JOINT_KD, dtype=np.float64)
    effort_limit = np.asarray(ALL_EFFORT_LIMITS_NM, dtype=np.float64)
    ctrl_buf = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float64)

    substep_ms = int(round(PHYSICS_DT * 1000.0))
    delay_substeps = max(0, int(round(delay_ms / max(substep_ms, 1))))
    q_def = np.asarray(DEFAULT_JOINT_POS, dtype=np.float64)
    target_fifo: deque[np.ndarray] = deque(
        [q_def.copy() for _ in range(delay_substeps + 1)],
        maxlen=delay_substeps + 1,
    )

    control_dt = PHYSICS_DT * CONTROL_DECIMATION
    n_ticks = max(1, int(round(duration_s / control_dt)))
    wp_idx = FIXED_JOINT_NAMES.index("waist_pitch_joint")

    wy_hist: list[float] = []
    wp_dq_hist: list[float] = []
    act_hist: list[np.ndarray] = []
    vx_b_hist: list[float] = []
    vy_b_hist: list[float] = []
    wz_b_hist: list[float] = []

    fell = False
    fall_tick: int | None = None
    fall_reason = ""
    min_z = float(mj_data.qpos[2])
    max_tilt = _quat_tilt_deg(mj_data.qpos[3:7])

    for tick in range(n_ticks):
        depth_norm = depth_camera.render_normalized(mj_data)
        q_obs = mj_data.qpos[info.qpos_adr].copy()
        dq_obs = mj_data.qvel[info.dof_adr].copy()
        omega_obs = mj_data.qvel[3:6].copy()
        if noise_q_std > 0.0:
            q_obs = q_obs + rng.normal(0.0, noise_q_std, size=NUM_ACTIONS)
        if noise_dq_std > 0.0:
            dq_obs = dq_obs + rng.normal(0.0, noise_dq_std, size=NUM_ACTIONS)
        if noise_gyro_std > 0.0:
            omega_obs = omega_obs + rng.normal(0.0, noise_gyro_std, size=3)

        q_target = runner.infer_target_q(
            base_quat_wxyz=mj_data.qpos[3:7],
            base_ang_vel_b=omega_obs,
            cmd_vel=cmd_vel,
            q_canon=q_obs,
            dq_canon=dq_obs,
            depth=depth_norm,
        )
        act_hist.append(runner.last_action.copy())

        for _ in range(CONTROL_DECIMATION):
            target_fifo.append(np.asarray(q_target, dtype=np.float64))
            active_target = target_fifo[0]
            ctrl_buf[:NUM_ACTIONS] = (
                kp * (active_target - mj_data.qpos[info.qpos_adr])
                - kd * mj_data.qvel[info.dof_adr]
            )
            ctrl_buf[NUM_ACTIONS:] = (
                fixed_kp * (fixed_q0 - mj_data.qpos[info.fixed_qpos_adr])
                - fixed_kd * mj_data.qvel[info.fixed_dof_adr]
            )
            mj_data.ctrl[:NUM_TOTAL_JOINTS] = np.clip(ctrl_buf, -effort_limit, effort_limit)
            mujoco.mj_step(mj_model, mj_data)

        z = float(mj_data.qpos[2])
        tilt = _quat_tilt_deg(mj_data.qpos[3:7])
        min_z = min(min_z, z)
        max_tilt = max(max_tilt, tilt)
        wy_hist.append(float(mj_data.qvel[4]))
        wp_dq_hist.append(float(mj_data.qvel[info.fixed_dof_adr[wp_idx]]))
        v_b = quat_rotate_inverse(mj_data.qpos[3:7], mj_data.qvel[:3].astype(np.float32))
        vx_b_hist.append(float(v_b[0]))
        vy_b_hist.append(float(v_b[1]))
        wz_b_hist.append(float(mj_data.qvel[5]))

        if z < min_base_z or tilt > max_tilt_deg or not np.isfinite(z):
            fell = True
            fall_tick = tick
            fall_reason = f"z={z:.3f}m tilt={tilt:.1f}deg"
            break

    settle_idx = min(int(round(1.5 / control_dt)), max(0, len(wy_hist) - 1))
    wy_ss = np.asarray(wy_hist[settle_idx:], dtype=np.float64)
    wp_ss = np.asarray(wp_dq_hist[settle_idx:], dtype=np.float64)
    act_ss = np.asarray(act_hist[settle_idx:], dtype=np.float64)
    da_rms = (
        float(np.sqrt(np.mean(np.diff(act_ss, axis=0) ** 2)))
        if act_ss.shape[0] >= 2
        else 0.0
    )
    wy_std = float(np.std(wy_ss)) if wy_ss.size > 0 else 0.0
    wp_dq_max = float(np.max(np.abs(wp_ss))) if wp_ss.size > 0 else 0.0
    hf_ratio = _hf_power_ratio(wy_ss, sample_rate_hz=1.0 / control_dt)

    return {
        "fell": fell,
        "fall_tick": fall_tick,
        "fall_reason": fall_reason,
        "completed_ticks": len(wy_hist),
        "total_ticks": n_ticks,
        "min_base_z": round(min_z, 4),
        "max_tilt_deg": round(max_tilt, 2),
        "wy_std": round(wy_std, 4),
        "da_rms": round(da_rms, 4),
        "wp_dq_max": round(wp_dq_max, 4),
        "wy_hf_ratio": round(hf_ratio, 4),
        "mean_vx_b": round(float(np.mean(vx_b_hist[settle_idx:])) if vx_b_hist else 0.0, 4),
        "mean_vy_b": round(float(np.mean(vy_b_hist[settle_idx:])) if vy_b_hist else 0.0, 4),
        "mean_wz_b": round(float(np.mean(wz_b_hist[settle_idx:])) if wz_b_hist else 0.0, 4),
    }


def run_closed_loop_gate(
    runner: SsrOnnxRunner,
    info: CourseModelInfo,
    depth_camera: MujocoDepthCamera,
    *,
    delays_ms: tuple[int, ...] = (0, 10, 20, 30, 40),
    duration_s: float = 4.0,
    noise_dq_std: float = 0.10,
    noise_gyro_std: float = 0.03,
    noise_q_std: float = 0.002,
    init_pitch_deg: float = -8.0,
    init_roll_deg: float = 3.0,
    thresholds: GateThresholds = GateThresholds(),
    seed: int = 42,
) -> dict[str, Any]:
    """Gate 2: Full 31-DoF standing delay sweep + walking trials under realistic noise."""
    standing_trials: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    for idx, d_ms in enumerate(delays_ms):
        res = _simulate_31dof_trial(
            runner,
            info,
            depth_camera,
            cmd_vel=(0.0, 0.0, 0.0),
            delay_ms=int(d_ms),
            duration_s=duration_s,
            init_pitch_deg=init_pitch_deg,
            init_roll_deg=init_roll_deg,
            noise_dq_std=noise_dq_std,
            noise_gyro_std=noise_gyro_std,
            noise_q_std=noise_q_std,
            min_base_z=thresholds.stand_min_base_z,
            max_tilt_deg=thresholds.stand_max_tilt_deg,
            seed=seed + idx,
        )
        t_fails: list[str] = []
        if res["fell"]:
            t_fails.append(f"FELL@{res['fall_tick']} ({res['fall_reason']})")
        else:
            if res["wy_std"] > thresholds.stand_max_wy_std:
                t_fails.append(f"wy_std={res['wy_std']:.3f} > {thresholds.stand_max_wy_std}")
            if res["da_rms"] > thresholds.stand_max_da_rms:
                t_fails.append(f"da_rms={res['da_rms']:.3f} > {thresholds.stand_max_da_rms}")
            if res["wp_dq_max"] > thresholds.stand_max_wp_dq:
                t_fails.append(f"wp_dq_max={res['wp_dq_max']:.3f} > {thresholds.stand_max_wp_dq}")
            if (
                res["wy_std"] > thresholds.stand_hf_min_wy_std
                and res["wy_hf_ratio"] > thresholds.stand_max_hf_ratio
            ):
                t_fails.append(
                    f"wy_hf_ratio={res['wy_hf_ratio']:.3f} > {thresholds.stand_max_hf_ratio}"
                )
        res["passed"] = len(t_fails) == 0
        res["failures"] = t_fails
        standing_trials[f"{d_ms}ms"] = res
        for msg in t_fails:
            failures.append(f"stand[{d_ms}ms]: {msg}")

    walk_specs = (
        ("forward", (0.5, 0.0, 0.0), "mean_vx_b", 0.5 * thresholds.walk_min_vx_ratio),
        ("lateral", (0.0, 0.2, 0.0), "mean_vy_b", 0.2 * thresholds.walk_min_vy_ratio),
        ("yaw", (0.0, 0.0, 0.5), "mean_wz_b", 0.5 * thresholds.walk_min_wz_ratio),
    )
    walking_trials: dict[str, dict[str, Any]] = {}
    for w_idx, (w_name, cmd, metric_key, min_val) in enumerate(walk_specs):
        res = _simulate_31dof_trial(
            runner,
            info,
            depth_camera,
            cmd_vel=cmd,
            delay_ms=20,
            duration_s=duration_s,
            init_pitch_deg=-2.0,
            init_roll_deg=1.0,
            noise_dq_std=noise_dq_std,
            noise_gyro_std=noise_gyro_std,
            noise_q_std=noise_q_std,
            min_base_z=thresholds.walk_min_base_z,
            max_tilt_deg=thresholds.walk_max_tilt_deg,
            seed=seed + 100 + w_idx,
        )
        t_fails = []
        if res["fell"]:
            t_fails.append(f"FELL@{res['fall_tick']} ({res['fall_reason']})")
        elif res[metric_key] < min_val:
            t_fails.append(f"{metric_key}={res[metric_key]:.3f} < {min_val:.3f}")
        res["passed"] = len(t_fails) == 0
        res["failures"] = t_fails
        walking_trials[w_name] = res
        for msg in t_fails:
            failures.append(f"walk[{w_name}]: {msg}")

    return {
        "passed": len(failures) == 0,
        "standing": standing_trials,
        "walking": walking_trials,
        "failures": failures,
    }


def _resolve_real_log_joint_names(log_path: Path) -> tuple[str, ...]:
    stem = log_path.name
    if stem.endswith("_ssr_real.npz"):
        meta_path = log_path.with_name(stem.replace("_ssr_real.npz", "_metadata.json"))
    else:
        meta_path = log_path.with_suffix(".json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            names = meta.get("joint_names")
            if isinstance(names, list) and len(names) == NUM_TOTAL_JOINTS:
                return tuple(str(n) for n in names)
        except Exception:
            pass
    return _DEFAULT_REAL_LOG_JOINT_NAMES


def run_real_log_tick0_gate(
    runner: SsrOnnxRunner,
    info: CourseModelInfo,
    depth_camera: MujocoDepthCamera,
    real_log_path: Path,
    thresholds: GateThresholds = GateThresholds(),
) -> dict[str, Any]:
    """Gate 3: Replay Tick-0 RL_DEFAULT state from a real flight log and check step-kick size."""
    data = np.load(real_log_path, allow_pickle=True)
    mode_id = np.asarray(data["mode_id"])
    rl_indices = np.nonzero(mode_id == 3)[0]
    if rl_indices.size == 0:
        raise ValueError(f"No RL_DEFAULT (mode_id==3) ticks found in {real_log_path}")
    i0 = int(rl_indices[0])

    joint_names = _resolve_real_log_joint_names(real_log_path)
    name_to_log_idx = {n: idx for idx, n in enumerate(joint_names)}
    canon_idx = [name_to_log_idx[n] for n in CANONICAL_JOINT_NAMES]
    fixed_idx = [name_to_log_idx[n] for n in FIXED_JOINT_NAMES]

    quat0 = np.asarray(data["quat_wxyz"][i0], dtype=np.float64)
    omega0 = np.asarray(data["ang_vel"][i0], dtype=np.float32)
    cmd0 = tuple(float(v) for v in data["cmd_vel"][i0])
    q31_0 = np.asarray(data["q_31"][i0], dtype=np.float32)
    dq31_0 = np.asarray(data["dq_31"][i0], dtype=np.float32)
    q_canon0 = q31_0[canon_idx]
    dq_canon0 = dq31_0[canon_idx]
    q_fixed0 = q31_0[fixed_idx]

    # Render matched flat-floor depth frame at the exact Tick-0 robot pose.
    mj_data = mujoco.MjData(info.mj_model)
    reset_robot_to_standing(info, mj_data, DEFAULT_ROOT_POS)
    mj_data.qpos[3:7] = quat0
    mj_data.qpos[info.qpos_adr] = q_canon0
    mj_data.qpos[info.fixed_qpos_adr] = q_fixed0
    mujoco.mj_forward(info.mj_model, mj_data)
    depth0 = depth_camera.render_normalized(mj_data)

    runner.reset()
    runner.infer_target_q(
        base_quat_wxyz=quat0.astype(np.float32),
        base_ang_vel_b=omega0,
        cmd_vel=cmd0,
        q_canon=q_canon0,
        dq_canon=dq_canon0,
        depth=depth0,
    )
    a0 = runner.last_action.astype(np.float64)
    a0_rms = float(np.sqrt(np.mean(a0**2)))
    max_j = int(np.argmax(np.abs(a0)))
    a0_max = float(np.abs(a0[max_j]))

    failures: list[str] = []
    if a0_rms > thresholds.tick0_max_a_rms:
        failures.append(f"tick0 |a|_rms={a0_rms:.3f} > {thresholds.tick0_max_a_rms:.3f}")
    if a0_max > thresholds.tick0_max_a_abs:
        failures.append(
            f"tick0 max|a|={a0_max:.3f} ({CANONICAL_JOINT_NAMES[max_j]}={a0[max_j]:+.3f}) "
            f"> {thresholds.tick0_max_a_abs:.3f}"
        )

    return {
        "passed": len(failures) == 0,
        "log_path": str(real_log_path),
        "rl_tick0_index": i0,
        "tick0_tilt_deg": round(_quat_tilt_deg(quat0), 2),
        "a0_rms": round(a0_rms, 4),
        "a0_max_abs": round(a0_max, 4),
        "a0_max_joint": CANONICAL_JOINT_NAMES[max_j],
        "a0_max_signed": round(float(a0[max_j]), 4),
        "failures": failures,
    }


def evaluate_policy_gate(
    model_path: Path,
    *,
    camera_preset: str | None = None,
    real_log_path: Path | None = None,
    delays_ms: tuple[int, ...] = (0, 10, 20, 30, 40),
    duration_s: float = 4.0,
    with_course: bool = False,
    thresholds: GateThresholds = GateThresholds(),
    seed: int = 42,
) -> dict[str, Any]:
    """Run all configured offline Sim2Real gates and return a structured report."""
    with tempfile.TemporaryDirectory(prefix="ssr_gate_") as tmp:
        onnx_path = resolve_onnx_model(Path(model_path), Path(tmp))
        runner = SsrOnnxRunner(onnx_path, action_delay=0)
        resolved_cam = str(
            get_camera_mount(
                camera_preset or runner.camera_preset or DEFAULT_CAMERA_PRESET
            )["preset"]
        )
        cam_name = str(get_camera_mount(resolved_cam)["site_name"])

        info = build_sim2sim_model("flat", camera_preset=resolved_cam)
        depth_cam = MujocoDepthCamera(info.mj_model, cam_name)
        try:
            mj_data = mujoco.MjData(info.mj_model)
            reset_robot_to_standing(info, mj_data, DEFAULT_ROOT_POS)
            standing_depth = depth_cam.render_normalized(mj_data)

            gate1 = run_jacobian_gate(runner, standing_depth, thresholds=thresholds)
            gate2 = run_closed_loop_gate(
                runner,
                info,
                depth_cam,
                delays_ms=delays_ms,
                duration_s=duration_s,
                thresholds=thresholds,
                seed=seed,
            )
            gate3: dict[str, Any] | None = None
            if real_log_path is not None:
                gate3 = run_real_log_tick0_gate(
                    runner, info, depth_cam, real_log_path, thresholds=thresholds
                )
        finally:
            depth_cam.release()

        course_report: dict[str, Any] | None = None
        if with_course:
            from scripts.sim2sim_auto_course import build_arg_parser, run as run_course

            course_args = build_arg_parser().parse_args(
                [str(onnx_path), "--camera", resolved_cam, "--seed", str(seed)]
            )
            course_report = run_course(course_args)

    gates_passed = [gate1["passed"], gate2["passed"]]
    if gate3 is not None:
        gates_passed.append(gate3["passed"])
    if course_report is not None:
        gates_passed.append(bool(course_report.get("passed", False)))

    return {
        "model": str(model_path),
        "camera_preset": resolved_cam,
        "overall_passed": all(gates_passed),
        "thresholds": asdict(thresholds),
        "gate1_jacobian": gate1,
        "gate2_closed_loop_31dof": gate2,
        "gate3_real_log_tick0": gate3,
        "course_check": course_report,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format a compact human-readable pass/fail summary for terminal output."""
    lines = [
        f"=== Sim2Real Offline Acceptance Gate ({report['camera_preset']}) ===",
        f"Model : {report['model']}",
        f"Result: {'PASS' if report['overall_passed'] else 'FAIL'}",
        "",
    ]
    g1 = report["gate1_jacobian"]
    lines.append(
        f"[Gate 1 - Jacobian] {'PASS' if g1['passed'] else 'FAIL'} | "
        f"sigma(dq)={g1['sigma_max_dq']:.3f}, sigma(omega)={g1['sigma_max_omega']:.3f}, "
        f"sigma(g)={g1['sigma_max_g']:.3f}, "
        f"min_leg_Kd_virt={g1['min_leg_kd_virt']:+.2f} ({g1['min_leg_kd_virt_joint']})"
    )
    for f in g1["failures"]:
        lines.append(f"  - {f}")

    g2 = report["gate2_closed_loop_31dof"]
    lines.append(f"[Gate 2 - 31-DoF Closed-Loop] {'PASS' if g2['passed'] else 'FAIL'}")
    for label, tr in g2["standing"].items():
        status = "PASS" if tr["passed"] else "FAIL"
        extra = f"FELL@{tr['fall_tick']}" if tr["fell"] else (
            f"wy_std={tr['wy_std']:.3f} da_rms={tr['da_rms']:.3f} "
            f"wp_dq_max={tr['wp_dq_max']:.2f} hf={tr['wy_hf_ratio']:.2f}"
        )
        lines.append(f"  stand[{label:>4s}]: {status} | {extra}")
    for label, tr in g2["walking"].items():
        status = "PASS" if tr["passed"] else "FAIL"
        extra = f"FELL@{tr['fall_tick']}" if tr["fell"] else (
            f"vx={tr['mean_vx_b']:+.2f} vy={tr['mean_vy_b']:+.2f} wz={tr['mean_wz_b']:+.2f} "
            f"min_z={tr['min_base_z']:.2f}"
        )
        lines.append(f"  walk [{label:>7s}]: {status} | {extra}")

    g3 = report["gate3_real_log_tick0"]
    if g3 is not None:
        lines.append(
            f"[Gate 3 - Real-Log Tick 0] {'PASS' if g3['passed'] else 'FAIL'} | "
            f"tilt={g3['tick0_tilt_deg']:.1f}deg, |a0|_rms={g3['a0_rms']:.3f}, "
            f"max|a0|={g3['a0_max_abs']:.3f} ({g3['a0_max_joint']}={g3['a0_max_signed']:+.3f})"
        )
        for f in g3["failures"]:
            lines.append(f"  - {f}")

    if report["course_check"] is not None:
        cr = report["course_check"]
        lines.append(
            f"[Course - 31-DoF 5-Terrain] {'PASS' if cr.get('passed') else 'FAIL'} | "
            f"max_x={cr.get('max_x', 0.0):.2f}m"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline 31-DoF Sim2Real acceptance gate for X2 Ultra SSR policies."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to exported ONNX policy (.onnx) or PyTorch checkpoint (.pt).",
    )
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Override camera preset ('waist' or 'head'; defaults to ONNX metadata).",
    )
    parser.add_argument(
        "--real-log",
        type=Path,
        default=None,
        help="Optional real-robot flight recorder .npz for Gate 3 Tick-0 step-kick regression check.",
    )
    parser.add_argument(
        "--delays-ms",
        type=int,
        nargs="+",
        default=[0, 10, 20, 30, 40],
        help="Action delay sweep points in milliseconds (default: 0 10 20 30 40).",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=4.0,
        help="Closed-loop trial duration in seconds (default: 4.0).",
    )
    parser.add_argument(
        "--with-course",
        action="store_true",
        help="Also run the 31-DoF 5-terrain sim2sim_auto_course validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save the full JSON acceptance report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = evaluate_policy_gate(
        args.model,
        camera_preset=args.camera,
        real_log_path=args.real_log,
        delays_ms=tuple(int(d) for d in args.delays_ms),
        duration_s=float(args.duration_s),
        with_course=bool(args.with_course),
        seed=int(args.seed),
    )
    print(format_report(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
