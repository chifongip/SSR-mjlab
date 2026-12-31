"""Canonical configuration, Table 14 gains, and 31-DoF actuator settings for AgiBot X2 Ultra."""

from __future__ import annotations

import math

# Exact canonical 21-DoF order from SSR Appendix B.1:
# [leg_R (6), leg_L (6), waist_yaw (1), arm_R (4), arm_L (4)]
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

# 10 non-policy joints that remain physically articulated and actively PD-held at 0.0
# to match real AgiBot X2 Ultra deployment (waist_pitch/roll, 6 wrists, 2 head joints).
FIXED_JOINT_NAMES: tuple[str, ...] = (
    # Waist (2)
    "waist_pitch_joint",
    "waist_roll_joint",
    # Right wrist (3)
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    # Left wrist (3)
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    # Head (2)
    "head_yaw_joint",
    "head_pitch_joint",
)

NUM_FIXED_JOINTS: int = len(FIXED_JOINT_NAMES)  # 10
ALL_JOINT_NAMES: tuple[str, ...] = CANONICAL_JOINT_NAMES + FIXED_JOINT_NAMES
NUM_TOTAL_JOINTS: int = len(ALL_JOINT_NAMES)  # 31

# Backward-compatible alias for non-policy joints (now articulated and PD-held rather than welded).
EXCLUDED_JOINTS: tuple[str, ...] = FIXED_JOINT_NAMES

# Real-deployment PD hold gains and official x2_ultra.xml effort limits for the 10 fixed joints.
FIXED_JOINT_KP: tuple[float, ...] = (
    200.0, 200.0,  # waist_pitch, waist_roll
    20.0, 20.0, 20.0,  # right wrist yaw/pitch/roll
    20.0, 20.0, 20.0,  # left wrist yaw/pitch/roll
    20.0, 20.0,  # head yaw/pitch
)

FIXED_JOINT_KD: tuple[float, ...] = (
    2.0, 2.0,  # waist_pitch, waist_roll
    2.0, 2.0, 2.0,  # right wrist
    2.0, 2.0, 2.0,  # left wrist
    2.0, 2.0,  # head
)

FIXED_EFFORT_LIMITS_NM: tuple[float, ...] = (
    48.0, 48.0,  # waist_pitch, waist_roll
    24.0, 4.8, 4.8,  # right wrist yaw/pitch/roll
    24.0, 4.8, 4.8,  # left wrist yaw/pitch/roll
    2.6, 0.6,  # head yaw/pitch
)

FIXED_DEFAULT_JOINT_POS: tuple[float, ...] = (0.0,) * NUM_FIXED_JOINTS

# Exact PD gains and action scales from SSR Appendix D, Table 14 (in CANONICAL_JOINT_NAMES order)
JOINT_KP: tuple[float, ...] = (
    # right leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    120.0, 100.0, 100.0, 120.0, 40.0, 20.0,
    # left leg
    120.0, 100.0, 100.0, 120.0, 40.0, 20.0,
    # waist_yaw
    100.0,
    # right arm: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow
    30.0, 30.0, 30.0, 30.0,
    # left arm
    30.0, 30.0, 30.0, 30.0,
)

JOINT_KD: tuple[float, ...] = (
    4.0, 2.0, 2.0, 4.0, 2.0, 1.0,
    4.0, 2.0, 2.0, 4.0, 2.0, 1.0,
    3.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
)

JOINT_SCALE: tuple[float, ...] = (
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    0.2,
    0.2, 0.2, 0.2, 0.2,
    0.2, 0.2, 0.2, 0.2,
)

# Official limits from x2_ultra.xml and x2_ultra_simple_collision.urdf
JOINT_POS_LOWER: tuple[float, ...] = (
    -2.704, -2.906, -3.6041, 0.0, -0.803, -0.2967,
    -2.704, -0.235, -1.8588, 0.0, -0.803, -0.2967,
    -3.43,
    -3.08, -3.0456, -2.556, -2.3556,
    -3.08, -0.061, -2.556, -2.3556,
)

JOINT_POS_UPPER: tuple[float, ...] = (
    2.556, 0.235, 1.8588, 2.4073, 0.453, 0.2967,
    2.556, 2.906, 3.6041, 2.4073, 0.453, 0.2967,
    2.2078,
    2.04, 0.061, 2.556, 0.0,
    2.04, 3.0456, 2.556, 0.0,
)

EFFORT_LIMITS_NM: tuple[float, ...] = (
    120.0, 120.0, 120.0, 120.0, 36.0, 24.0,
    120.0, 120.0, 120.0, 120.0, 36.0, 24.0,
    120.0,
    36.0, 36.0, 24.0, 24.0,
    36.0, 36.0, 24.0, 24.0,
)
ALL_EFFORT_LIMITS_NM: tuple[float, ...] = EFFORT_LIMITS_NM + FIXED_EFFORT_LIMITS_NM

JOINT_VELOCITY_LIMITS: tuple[float, ...] = (
    11.936, 11.936, 11.936, 11.936, 13.088, 15.077,
    11.936, 11.936, 11.936, 11.936, 13.087, 15.077,
    11.936,
    13.088, 13.088, 15.077, 15.077,
    13.088, 13.088, 15.077, 15.077,
)

# Joint mirror sign rules from SSR Appendix B.1 (s_leg, s_arm, -x^waist)
MIRROR_JOINT_SIGNS: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0,
    1.0, -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0,
)

# Default standing pose (theta^def) from docs/x2_constants.py HOME_KEYFRAME
DEFAULT_JOINT_POS: tuple[float, ...] = (
    # Right leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    # Left leg
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    # Waist yaw
    0.0,
    # Right arm: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow
    0.35, -0.1, 0.0, -0.87,
    # Left arm
    0.35, 0.1, 0.0, -0.87,
)
ALL_DEFAULT_JOINT_POS: tuple[float, ...] = DEFAULT_JOINT_POS + FIXED_DEFAULT_JOINT_POS

DEFAULT_ROOT_POS: tuple[float, float, float] = (0.0, 0.0, 0.68)
DEFAULT_ROOT_QUAT_WXYZ: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

# Physics & control rate (200 Hz physics / 50 Hz policy)
PHYSICS_DT: float = 0.005
CONTROL_DECIMATION: int = 4
STEP_DT: float = PHYSICS_DT * CONTROL_DECIMATION  # 0.02 s
ACTION_CLIP: float = 10.0
OBS_CLIP: float = 20.0
JOINT_ARMATURE: float = 0.03
JOINT_FRICTIONLOSS: float = 0.02
JOINT_SOFT_LIMIT_FACTOR: float = 0.98

# Standard proprioception and heightmap observation scaling (C2-equivariant, legged_gym / DreamWaQ convention)
OBS_SCALE_ANG_VEL: float = 0.25
OBS_SCALE_CMD: tuple[float, float, float] = (2.0, 2.0, 0.25)
OBS_SCALE_DOF_POS: float = 1.0
OBS_SCALE_DOF_VEL: float = 0.05
OBS_SCALE_PREV_ACTION: float = 1.0
OBS_HEIGHT_CLIP: float = 1.0
OBS_SCALE_HEIGHT: float = 5.0

# Canonical right-first limb/site identifiers
FOOT_BODY_NAMES: tuple[str, str] = ("right_ankle_roll_link", "left_ankle_roll_link")
FOOT_SOLE_SITE_NAMES: tuple[str, str] = ("right_foot_sole", "left_foot_sole")
# Sole center on ankle_roll_link matching the 7 foot sole capsules (x in [-0.056, 0.132], r=0.015 at z=-0.0582 -> bottom -0.0732)
FOOT_SOLE_OFFSET: tuple[float, float, float] = (0.038, 0.0, -0.0732)

HAND_BODY_NAMES: tuple[str, str] = ("right_wrist_roll_link", "left_wrist_roll_link")
HAND_PALM_SITE_NAMES: tuple[str, str] = ("right_hand", "left_hand")

# Links allowed to touch terrain without triggering non-foot termination
TERMINATION_EXCLUDED_BODIES: tuple[str, ...] = (
    "right_ankle_roll_link",
    "left_ankle_roll_link",
    "right_ankle_pitch_link",
    "left_ankle_pitch_link",
)

# Waist-mounted D435i depth camera configuration (matches docs/robot_camera_mount.png & Appendix D)
# Equivalent FoV after D435i 640x360 (87 x 58 deg) -> 64x36 -> center crop 36x36:
_D435I_HFOV_RAD = math.radians(87.0)
_D435I_CROP_HFOV_DEG = math.degrees(2.0 * math.atan((36.0 / 64.0) * math.tan(0.5 * _D435I_HFOV_RAD)))

# Head-mounted Orbbec Gemini 335 depth camera configuration (60 Hz HW D2C 640x360 -> 360x360 -> 36x36).
# Intrinsics from live 60 Hz HW D2C capture (depth aligned to head_rgbd_rgb optical frame, rectified D=0);
# extrinsics from factory_calibration_params.yml (head_rgbd_rgb in base_link, mapped to head_pitch_link at
# head_pitch=0, head_yaw=0, symmetrized to y=0 / roll=0 / yaw=0 to preserve strict C2 equivariance).
_GEMINI335_FX_640 = 345.4602966308594
_GEMINI335_FY_640 = 345.59625244140625
_GEMINI335_CROP_HFOV_DEG = math.degrees(2.0 * math.atan(180.0 / _GEMINI335_FX_640))  # ~55.0430 deg
_GEMINI335_CROP_VFOV_DEG = math.degrees(2.0 * math.atan(180.0 / _GEMINI335_FY_640))  # ~55.0245 deg

DEFAULT_CAMERA_PRESET: str = "waist"
CAMERA_PRESETS: tuple[str, ...] = ("waist", "head")

WAIST_CAMERA_MOUNT: dict[str, object] = {
    "preset": "waist",
    "site_name": "waist_depth_camera",
    "parent_body": "waist_yaw_link",
    "pos": (0.12, 0.0, 0.095),
    "pitch_down_deg": 50.0,
    "nominal_hfov_deg": _D435I_CROP_HFOV_DEG,  # ~56.29 deg
    "nominal_vfov_deg": 58.0,
    "depth_min_m": 0.1,
    "depth_max_m": 3.0,
    "width": 36,
    "height": 36,
    # Table 10 randomization bounds (docs/SSR_Paper.pdf p. 17)
    "pos_noise_m": (-0.01, 0.01),
    "rot_noise_deg": (-1.0, 1.0),
    "hfov_noise_deg": (-1.0, 1.0),
    "vfov_noise_deg": (-1.0, 1.0),
    "delay_steps_range": (0, 0),
    "self_occluded_noise_std_m": 0.1,
    "exclude_occluder_bodies": (),
}

HEAD_CAMERA_MOUNT: dict[str, object] = {
    "preset": "head",
    "site_name": "head_depth_camera",
    "parent_body": "head_pitch_link",
    # Factory head_rgbd_rgb t_baselink=[+0.065958, -0.011183, +0.504998], expressed in
    # head_pitch_link (torso -> head_yaw=[0.00834773, 0, 0.309397] -> head_pitch=[0, 0, 0.0889],
    # identical to torso_link + [0.065958, 0, 0.349927] at zero angles; y=0 for strict C2 equivariance).
    "pos": (0.05761027, 0.0, -0.048370),
    "pitch_down_deg": 42.1026,
    "nominal_hfov_deg": _GEMINI335_CROP_HFOV_DEG,  # ~55.0430 deg
    "nominal_vfov_deg": _GEMINI335_CROP_VFOV_DEG,  # ~55.0245 deg
    "depth_min_m": 0.1,
    "depth_max_m": 3.0,
    "width": 36,
    "height": 36,
    # Per-axis DR covering factory lateral/angle offsets + residual calibration uncertainty + 60 Hz HW D2C latency
    "pos_noise_m": ((-0.015, 0.015), (-0.020, 0.020), (-0.015, 0.015)),
    "rot_noise_deg": ((-1.5, 1.5), (-2.0, 2.0), (-1.5, 1.5)),
    "hfov_noise_deg": (-1.0, 1.0),
    "vfov_noise_deg": (-1.0, 1.0),
    "delay_steps_range": (0, 2),
    "self_occluded_noise_std_m": 0.1,
    # Exclude camera housing (head_pitch_link), neck (head_yaw_link), and upper collar (torso_link)
    # so pos DR does not clip the camera housing/collar while keeping arms, pelvis, waist, and legs active.
    "exclude_occluder_bodies": ("head_pitch_link", "head_yaw_link", "torso_link"),
}

CAMERA_MOUNTS: dict[str, dict[str, object]] = {
    "waist": WAIST_CAMERA_MOUNT,
    "head": HEAD_CAMERA_MOUNT,
}


def get_camera_mount(preset: str = DEFAULT_CAMERA_PRESET) -> dict[str, object]:
    """Return camera mount metadata dict for a canonical preset ('waist' or 'head')."""
    key = str(preset).strip().lower()
    if key not in CAMERA_MOUNTS:
        raise ValueError(
            f"Unknown camera preset {preset!r}; expected one of {CAMERA_PRESETS}"
        )
    return CAMERA_MOUNTS[key]
