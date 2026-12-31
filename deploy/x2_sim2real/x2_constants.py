"""Standalone AgiBot X2 Ultra 31-DoF / 21-DoF constants for real-robot SSR deployment.

Zero dependency on ``ssr_mjlab``, ``mujoco``, or ``rclpy``.
Internal 31-DoF order is organized cleanly by anatomical / AimDK HAL joint group
(Leg -> Waist -> Arm -> Head) while preserving SSR's right-first convention within
Leg and Arm so there is zero left/right reversal relative to ``CANONICAL_JOINT_NAMES``.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

# ---------------------------------------------------------------------------
# 1. Internal 31-DoF layout: grouped by Leg -> Waist -> Arm -> Head (right-first)
# ---------------------------------------------------------------------------
LEG_JOINT_NAMES: tuple[str, ...] = (
    # Right leg (0..5)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Left leg (6..11)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
)

WAIST_JOINT_NAMES: tuple[str, ...] = (
    "waist_yaw_joint",    # 12 (policy)
    "waist_pitch_joint",  # 13 (fixed 0.0)
    "waist_roll_joint",   # 14 (fixed 0.0)
)

ARM_JOINT_NAMES: tuple[str, ...] = (
    # Right arm (15..21): 4 policy + 3 fixed wrist
    "right_shoulder_pitch_joint",  # 15
    "right_shoulder_roll_joint",   # 16
    "right_shoulder_yaw_joint",    # 17
    "right_elbow_joint",           # 18
    "right_wrist_yaw_joint",       # 19 (fixed 0.0)
    "right_wrist_pitch_joint",     # 20 (fixed 0.0)
    "right_wrist_roll_joint",      # 21 (fixed 0.0)
    # Left arm (22..28): 4 policy + 3 fixed wrist
    "left_shoulder_pitch_joint",   # 22
    "left_shoulder_roll_joint",    # 23
    "left_shoulder_yaw_joint",     # 24
    "left_elbow_joint",            # 25
    "left_wrist_yaw_joint",        # 26 (fixed 0.0)
    "left_wrist_pitch_joint",      # 27 (fixed 0.0)
    "left_wrist_roll_joint",       # 28 (fixed 0.0)
)

HEAD_JOINT_NAMES: tuple[str, ...] = (
    "head_yaw_joint",    # 29 (fixed 0.0)
    "head_pitch_joint",  # 30 (fixed 0.0)
)

FULL_JOINT_NAMES: tuple[str, ...] = (
    *LEG_JOINT_NAMES,
    *WAIST_JOINT_NAMES,
    *ARM_JOINT_NAMES,
    *HEAD_JOINT_NAMES,
)
NUM_FULL_JOINTS: int = len(FULL_JOINT_NAMES)  # 31

# AimDK HAL native per-topic wire ordering (matched to FULL_JOINT_NAMES by name in C++)
HAL_LEG_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

HAL_WAIST_JOINT_NAMES: tuple[str, ...] = WAIST_JOINT_NAMES

HAL_ARM_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)

HAL_HEAD_JOINT_NAMES: tuple[str, ...] = HEAD_JOINT_NAMES

# ---------------------------------------------------------------------------
# 2. Exact SSR 21-DoF canonical policy ordering & monotonic mapping
# ---------------------------------------------------------------------------
CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    # Right leg (0..5)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Left leg (6..11)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Waist (12)
    "waist_yaw_joint",
    # Right arm (13..16)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    # Left arm (17..20)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
)
NUM_ACTIONS: int = len(CANONICAL_JOINT_NAMES)  # 21

FIXED_JOINT_NAMES: tuple[str, ...] = (
    "waist_pitch_joint",
    "waist_roll_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
)

FULL_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(FULL_JOINT_NAMES)}

# Strictly monotonic index map [0..12, 15..18, 22..25] (zero left/right reversal).
POLICY_TO_FULL_IDX: tuple[int, ...] = tuple(
    FULL_JOINT_INDEX[name] for name in CANONICAL_JOINT_NAMES
)
FIXED_TO_FULL_IDX: tuple[int, ...] = tuple(
    FULL_JOINT_INDEX[name] for name in FIXED_JOINT_NAMES
)
POLICY_TO_FULL_IDX_NP: np.ndarray = np.asarray(POLICY_TO_FULL_IDX, dtype=np.int64)
FIXED_TO_FULL_IDX_NP: np.ndarray = np.asarray(FIXED_TO_FULL_IDX, dtype=np.int64)

HEAD_YAW_IDX: int = FULL_JOINT_INDEX["head_yaw_joint"]
HEAD_PITCH_IDX: int = FULL_JOINT_INDEX["head_pitch_joint"]

# ---------------------------------------------------------------------------
# 3. Exact SSR training parameters (Table 14 PD gains, HOME_KEYFRAME, scales, limits)
# ---------------------------------------------------------------------------
DEFAULT_JOINT_POS_BY_NAME: dict[str, float] = {
    # Right leg
    "right_hip_pitch_joint": -0.10,
    "right_hip_roll_joint": 0.00,
    "right_hip_yaw_joint": 0.00,
    "right_knee_joint": 0.30,
    "right_ankle_pitch_joint": -0.20,
    "right_ankle_roll_joint": 0.00,
    # Left leg
    "left_hip_pitch_joint": -0.10,
    "left_hip_roll_joint": 0.00,
    "left_hip_yaw_joint": 0.00,
    "left_knee_joint": 0.30,
    "left_ankle_pitch_joint": -0.20,
    "left_ankle_roll_joint": 0.00,
    # Waist
    "waist_yaw_joint": 0.00,
    "waist_pitch_joint": 0.00,
    "waist_roll_joint": 0.00,
    # Right arm
    "right_shoulder_pitch_joint": 0.35,
    "right_shoulder_roll_joint": -0.10,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": -0.87,
    "right_wrist_yaw_joint": 0.00,
    "right_wrist_pitch_joint": 0.00,
    "right_wrist_roll_joint": 0.00,
    # Left arm
    "left_shoulder_pitch_joint": 0.35,
    "left_shoulder_roll_joint": 0.10,
    "left_shoulder_yaw_joint": 0.00,
    "left_elbow_joint": -0.87,
    "left_wrist_yaw_joint": 0.00,
    "left_wrist_pitch_joint": 0.00,
    "left_wrist_roll_joint": 0.00,
    # Head
    "head_yaw_joint": 0.00,
    "head_pitch_joint": 0.00,
}

# SSR Appendix D Table 14 gains for the 21 policy joints + stiff hold gains for the 10 fixed joints.
DEFAULT_GAINS_BY_NAME: dict[str, tuple[float, float]] = {
    # Right leg (Table 14)
    "right_hip_pitch_joint": (120.0, 4.0),
    "right_hip_roll_joint": (100.0, 2.0),
    "right_hip_yaw_joint": (100.0, 2.0),
    "right_knee_joint": (120.0, 4.0),
    "right_ankle_pitch_joint": (40.0, 2.0),
    "right_ankle_roll_joint": (20.0, 1.0),
    # Left leg (Table 14)
    "left_hip_pitch_joint": (120.0, 4.0),
    "left_hip_roll_joint": (100.0, 2.0),
    "left_hip_yaw_joint": (100.0, 2.0),
    "left_knee_joint": (120.0, 4.0),
    "left_ankle_pitch_joint": (40.0, 2.0),
    "left_ankle_roll_joint": (20.0, 1.0),
    # Waist (yaw: Table 14; pitch/roll: fixed 0.0 hold)
    "waist_yaw_joint": (100.0, 3.0),
    "waist_pitch_joint": (200.0, 2.0),
    "waist_roll_joint": (200.0, 2.0),
    # Right arm (shoulder/elbow: Table 14; wrists: fixed 0.0 hold)
    "right_shoulder_pitch_joint": (30.0, 1.0),
    "right_shoulder_roll_joint": (30.0, 1.0),
    "right_shoulder_yaw_joint": (30.0, 1.0),
    "right_elbow_joint": (30.0, 1.0),
    "right_wrist_yaw_joint": (20.0, 2.0),
    "right_wrist_pitch_joint": (20.0, 2.0),
    "right_wrist_roll_joint": (20.0, 2.0),
    # Left arm (shoulder/elbow: Table 14; wrists: fixed 0.0 hold)
    "left_shoulder_pitch_joint": (30.0, 1.0),
    "left_shoulder_roll_joint": (30.0, 1.0),
    "left_shoulder_yaw_joint": (30.0, 1.0),
    "left_elbow_joint": (30.0, 1.0),
    "left_wrist_yaw_joint": (20.0, 2.0),
    "left_wrist_pitch_joint": (20.0, 2.0),
    "left_wrist_roll_joint": (20.0, 2.0),
    # Head (fixed 0.0 hold)
    "head_yaw_joint": (20.0, 2.0),
    "head_pitch_joint": (20.0, 2.0),
}

# Exact SSR training position limits directly from assets/robots/x2_ultra/x2_ultra.xml & config.py.
JOINT_POS_LIMITS_BY_NAME: dict[str, tuple[float, float]] = {
    # Right leg
    "right_hip_pitch_joint": (-2.704, 2.556),
    "right_hip_roll_joint": (-2.906, 0.235),
    "right_hip_yaw_joint": (-3.6041, 1.8588),
    "right_knee_joint": (0.0, 2.4073),
    "right_ankle_pitch_joint": (-0.803, 0.453),
    "right_ankle_roll_joint": (-0.2967, 0.2967),
    # Left leg
    "left_hip_pitch_joint": (-2.704, 2.556),
    "left_hip_roll_joint": (-0.235, 2.906),
    "left_hip_yaw_joint": (-1.8588, 3.6041),
    "left_knee_joint": (0.0, 2.4073),
    "left_ankle_pitch_joint": (-0.803, 0.453),
    "left_ankle_roll_joint": (-0.2967, 0.2967),
    # Waist
    "waist_yaw_joint": (-3.43, 2.2078),
    "waist_pitch_joint": (-0.314, 0.314),
    "waist_roll_joint": (-0.488, 0.488),
    # Right arm
    "right_shoulder_pitch_joint": (-3.08, 2.04),
    "right_shoulder_roll_joint": (-3.0456, 0.061),
    "right_shoulder_yaw_joint": (-2.556, 2.556),
    "right_elbow_joint": (-2.3556, 0.0),
    "right_wrist_yaw_joint": (-2.556, 2.556),
    "right_wrist_pitch_joint": (-0.5236, 0.5236),
    "right_wrist_roll_joint": (-0.724, 1.5097),
    # Left arm
    "left_shoulder_pitch_joint": (-3.08, 2.04),
    "left_shoulder_roll_joint": (-0.061, 3.0456),
    "left_shoulder_yaw_joint": (-2.556, 2.556),
    "left_elbow_joint": (-2.3556, 0.0),
    "left_wrist_yaw_joint": (-2.556, 2.556),
    "left_wrist_pitch_joint": (-0.5236, 0.5236),
    "left_wrist_roll_joint": (-1.5097, 0.724),
    # Head
    "head_yaw_joint": (-0.349, 0.349),
    "head_pitch_joint": (-0.3838, 0.3838),
}

JOINT_SCALE_21: tuple[float, ...] = (
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25,  # right leg
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25,  # left leg
    0.20,                                # waist_yaw
    0.20, 0.20, 0.20, 0.20,              # right arm
    0.20, 0.20, 0.20, 0.20,              # left arm
)

DEFAULT_JOINT_POS_21: tuple[float, ...] = tuple(
    DEFAULT_JOINT_POS_BY_NAME[name] for name in CANONICAL_JOINT_NAMES
)
HOME_KEYFRAME_31: np.ndarray = np.asarray(
    [DEFAULT_JOINT_POS_BY_NAME[name] for name in FULL_JOINT_NAMES], dtype=np.float32
)

JOINT_KP_21: tuple[float, ...] = tuple(
    DEFAULT_GAINS_BY_NAME[name][0] for name in CANONICAL_JOINT_NAMES
)
JOINT_KD_21: tuple[float, ...] = tuple(
    DEFAULT_GAINS_BY_NAME[name][1] for name in CANONICAL_JOINT_NAMES
)
DEFAULT_KP_31: np.ndarray = np.asarray(
    [DEFAULT_GAINS_BY_NAME[name][0] for name in FULL_JOINT_NAMES], dtype=np.float64
)
DEFAULT_KD_31: np.ndarray = np.asarray(
    [DEFAULT_GAINS_BY_NAME[name][1] for name in FULL_JOINT_NAMES], dtype=np.float64
)

POS_LOWER_31: np.ndarray = np.asarray(
    [JOINT_POS_LIMITS_BY_NAME[name][0] for name in FULL_JOINT_NAMES], dtype=np.float64
)
POS_UPPER_31: np.ndarray = np.asarray(
    [JOINT_POS_LIMITS_BY_NAME[name][1] for name in FULL_JOINT_NAMES], dtype=np.float64
)

# Observation & action scaling constants (exact match to ssr_mjlab.robots.x2_ultra.config)
CONTROL_DT: float = 0.02
ACTION_CLIP: float = 10.0
OBS_CLIP: float = 20.0
OBS_SCALE_ANG_VEL: float = 0.25
OBS_SCALE_CMD: tuple[float, float, float] = (2.0, 2.0, 0.25)
OBS_SCALE_DOF_POS: float = 1.0
OBS_SCALE_DOF_VEL: float = 0.05
OBS_SCALE_PREV_ACTION: float = 1.0
ZERO_CMD_EPS: float = 0.15

DEPTH_SIZE: int = 36
DEPTH_MIN_M: float = 0.1
DEPTH_MAX_M: float = 3.0


def resolve_gains(
    *,
    kp_scale: float = 1.0,
    kd_scale: float = 1.0,
    kp_overrides: Mapping[str, float] | None = None,
    kd_overrides: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute validated 31-DoF (kp, kd) vectors with optional scaling and per-joint overrides."""
    if not np.isfinite(kp_scale) or kp_scale < 0.0:
        raise ValueError(f"kp_scale must be finite and non-negative, got {kp_scale}")
    if not np.isfinite(kd_scale) or kd_scale < 0.0:
        raise ValueError(f"kd_scale must be finite and non-negative, got {kd_scale}")

    kp = DEFAULT_KP_31 * float(kp_scale)
    kd = DEFAULT_KD_31 * float(kd_scale)

    if kp_overrides:
        for name, val in kp_overrides.items():
            if name not in FULL_JOINT_INDEX:
                raise ValueError(f"Unknown joint name in kp_overrides: {name!r}")
            fval = float(val)
            if not np.isfinite(fval) or fval < 0.0:
                raise ValueError(f"Invalid kp override for {name!r}: {val}")
            kp[FULL_JOINT_INDEX[name]] = fval

    if kd_overrides:
        for name, val in kd_overrides.items():
            if name not in FULL_JOINT_INDEX:
                raise ValueError(f"Unknown joint name in kd_overrides: {name!r}")
            fval = float(val)
            if not np.isfinite(fval) or fval < 0.0:
                raise ValueError(f"Invalid kd override for {name!r}: {val}")
            kd[FULL_JOINT_INDEX[name]] = fval

    return kp, kd
