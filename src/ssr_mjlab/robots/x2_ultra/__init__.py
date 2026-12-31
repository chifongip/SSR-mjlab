"""AgiBot X2 Ultra (31 articulated DoF / 21 policy DoF) robot asset and PD controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ssr_mjlab.robots.x2_ultra.config import (
    ACTION_CLIP,
    ALL_DEFAULT_JOINT_POS,
    ALL_EFFORT_LIMITS_NM,
    ALL_JOINT_NAMES,
    CAMERA_MOUNTS,
    CAMERA_PRESETS,
    CANONICAL_JOINT_NAMES,
    CONTROL_DECIMATION,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    EFFORT_LIMITS_NM,
    EXCLUDED_JOINTS,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_EFFORT_LIMITS_NM,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    FIXED_JOINT_NAMES,
    FOOT_BODY_NAMES,
    FOOT_SOLE_OFFSET,
    FOOT_SOLE_SITE_NAMES,
    HAND_BODY_NAMES,
    HAND_PALM_SITE_NAMES,
    HEAD_CAMERA_MOUNT,
    JOINT_FRICTIONLOSS,
    JOINT_KD,
    JOINT_KP,
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    JOINT_SCALE,
    JOINT_SOFT_LIMIT_FACTOR,
    JOINT_VELOCITY_LIMITS,
    MIRROR_JOINT_SIGNS,
    NUM_ACTIONS,
    NUM_FIXED_JOINTS,
    NUM_TOTAL_JOINTS,
    OBS_CLIP,
    OBS_HEIGHT_CLIP,
    OBS_SCALE_HEIGHT,
    PHYSICS_DT,
    STEP_DT,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
    get_camera_mount,
)
from ssr_mjlab.robots.x2_ultra.model import (
    build_x2_ultra_spec,
    get_occluder_mesh_manifest,
    make_x2_ultra_cfg,
)

if TYPE_CHECKING:
    from ssr_mjlab.robots.x2_ultra.joint_control import SsrJointControl, SsrJointControlCfg

__all__ = [
    "ACTION_CLIP",
    "ALL_DEFAULT_JOINT_POS",
    "ALL_EFFORT_LIMITS_NM",
    "ALL_JOINT_NAMES",
    "CAMERA_MOUNTS",
    "CAMERA_PRESETS",
    "CANONICAL_JOINT_NAMES",
    "CONTROL_DECIMATION",
    "DEFAULT_CAMERA_PRESET",
    "DEFAULT_JOINT_POS",
    "DEFAULT_ROOT_POS",
    "DEFAULT_ROOT_QUAT_WXYZ",
    "EFFORT_LIMITS_NM",
    "EXCLUDED_JOINTS",
    "FIXED_DEFAULT_JOINT_POS",
    "FIXED_EFFORT_LIMITS_NM",
    "FIXED_JOINT_KD",
    "FIXED_JOINT_KP",
    "FIXED_JOINT_NAMES",
    "FOOT_BODY_NAMES",
    "FOOT_SOLE_OFFSET",
    "FOOT_SOLE_SITE_NAMES",
    "HAND_BODY_NAMES",
    "HAND_PALM_SITE_NAMES",
    "HEAD_CAMERA_MOUNT",
    "JOINT_FRICTIONLOSS",
    "JOINT_KD",
    "JOINT_KP",
    "JOINT_POS_LOWER",
    "JOINT_POS_UPPER",
    "JOINT_SCALE",
    "JOINT_SOFT_LIMIT_FACTOR",
    "JOINT_VELOCITY_LIMITS",
    "MIRROR_JOINT_SIGNS",
    "NUM_ACTIONS",
    "NUM_FIXED_JOINTS",
    "NUM_TOTAL_JOINTS",
    "OBS_CLIP",
    "OBS_HEIGHT_CLIP",
    "OBS_SCALE_HEIGHT",
    "PHYSICS_DT",
    "STEP_DT",
    "SsrJointControl",
    "SsrJointControlCfg",
    "TERMINATION_EXCLUDED_BODIES",
    "WAIST_CAMERA_MOUNT",
    "build_x2_ultra_spec",
    "get_camera_mount",
    "get_occluder_mesh_manifest",
    "make_x2_ultra_cfg",
]


def __getattr__(name: str):
    if name in ("SsrJointControl", "SsrJointControlCfg"):
        from ssr_mjlab.robots.x2_ultra import joint_control

        return getattr(joint_control, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
