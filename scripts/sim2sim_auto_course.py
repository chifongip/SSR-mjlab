"""Automated straight-line MuJoCo sim2sim test across all 5 SSR terrain categories.

Usage::

    ./mjlab-env.sh run python scripts/sim2sim_auto_course.py /path/to/policy.onnx
    ./mjlab-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.pt --record
    ./mjlab-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.pt --viewer --record
"""

from __future__ import annotations

import os

# Offscreen depth / video rendering uses EGL, while passive viewer uses GLFW.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from ssr_mjlab.robots.x2_ultra.config import (  # noqa: E402
    ACTION_CLIP,
    CANONICAL_JOINT_NAMES,
    CONTROL_DECIMATION,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    EFFORT_LIMITS_NM,
    FOOT_SOLE_SITE_NAMES,
    JOINT_KD,
    JOINT_KP,
    JOINT_SCALE,
    NUM_ACTIONS,
    OBS_CLIP,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    OBS_SCALE_PREV_ACTION,
    PHYSICS_DT,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
)
from ssr_mjlab.robots.x2_ultra.model import build_x2_ultra_spec  # noqa: E402
from ssr_mjlab.terrains.config import TERRAIN_GEOM_GROUP  # noqa: E402
from ssr_mjlab.terrains.generators import (  # noqa: E402
    _TERRAIN_COLORS,
    _add_box_geom,
    _build_rough_slope,
    _build_stairs,
)

# Straight-line +X 5-category SSR validation course bounds (total ~30 m).
TERRAIN_SECTIONS: tuple[tuple[str, float, float], ...] = (
    ("slope", 1.50, 7.50),
    ("stairs", 8.50, 11.80),
    ("discrete", 12.80, 16.80),
    ("gap", 17.80, 22.15),
    ("platform", 23.15, 29.15),
)

_COURSE_HALF_WIDTH: float = 2.0
_BORDER_WIDTH: float = 8.0
_COURSE_X_MIN: float = -2.0
_COURSE_X_MAX: float = 34.0
_SLAB_BOT: float = -0.35
_FLOOR_DEPTH: float = -2.0
_FRICTION: float = 1.0

_DEPTH_CAMERA_NAME: str = str(WAIST_CAMERA_MOUNT["site_name"])
_RENDER_WIDTH: int = 64
_RENDER_HEIGHT: int = 36
_CROP_SIZE: int = int(WAIST_CAMERA_MOUNT["width"])  # 36
_CROP_X0: int = (_RENDER_WIDTH - _CROP_SIZE) // 2  # 14 -> [14:50]

_IDENTITY_MAT = np.eye(3, dtype=np.float64).ravel()
_ZEROS_3 = np.zeros(3, dtype=np.float64)


class RateLimiter:
    """Real-time loop pacer for interactive MuJoCo viewer playback."""

    def __init__(self, frequency_hz: float) -> None:
        self.period = 1.0 / max(float(frequency_hz), 1e-6)
        self._next_time = time.perf_counter()

    def sleep(self) -> None:
        self._next_time += self.period
        now = time.perf_counter()
        remaining = self._next_time - now
        if remaining > 0.0:
            time.sleep(remaining)
        else:
            self._next_time = now


def quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``vec`` from world frame into body frame defined by ``quat_wxyz``."""
    w = float(quat_wxyz[0])
    q_vec = np.asarray(quat_wxyz[1:4], dtype=np.float32)
    v = np.asarray(vec, dtype=np.float32)
    a = v * (2.0 * w * w - 1.0)
    b = 2.0 * w * np.cross(q_vec, v)
    c = 2.0 * float(np.dot(q_vec, v)) * q_vec
    return (a - b + c).astype(np.float32, copy=False)


def _quat_yaw(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = (float(v) for v in quat_wxyz[:4])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _stage1_straight_line_command(
    quat_wxyz: np.ndarray,
    pos_y: float,
    speed: float,
    heading_kp: float,
    lateral_kp: float,
    max_wz: float = 1.0,
    target_y: float = 0.0,
) -> tuple[float, float, float]:
    """Compute Stage-1 base-frame ``(vx, vy, wz)`` tracking world +X along ``y = target_y``."""
    yaw = _quat_yaw(quat_wxyz)
    if heading_kp <= 0.0:
        wz = 0.0
    else:
        max_steer = math.radians(20.0)
        target_yaw = (
            float(np.clip(lateral_kp * (target_y - pos_y), -max_steer, max_steer))
            if lateral_kp > 0.0
            else 0.0
        )
        err = (target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
        wz = float(np.clip(heading_kp * err, -max_wz, max_wz))

    # Match SsrCommandManager Stage-1 projection of world [v_fwd, 0] into base frame.
    vx = float(speed * math.cos(yaw))
    vy = float(-speed * math.sin(yaw))
    return (vx, vy, wz)


def _configure_render_options(opt: mujoco.MjvOption, *, show_camera_viz: bool) -> None:
    """Show robot visuals + SSR terrain group while hiding group-3 collision capsules."""
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    opt.geomgroup[TERRAIN_GEOM_GROUP] = 1
    opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = int(show_camera_viz)


def _add_scene_line(
    scene: mujoco.MjvScene,
    p1: np.ndarray,
    p2: np.ndarray,
    width: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        _ZEROS_3,
        _ZEROS_3,
        _IDENTITY_MAT,
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, p1, p2)
    scene.ngeom += 1


def add_camera_frustum_to_scene(
    scene: mujoco.MjvScene,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    camera_name: str,
    aspect: float = 1.0,
    frustum_depth: float = 0.25,
) -> None:
    """Draw the policy-cropped camera frustum and optical axis into ``scene``."""
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0 or scene.ngeom + 9 > scene.maxgeom:
        return

    cpos = mj_data.cam_xpos[cam_id]
    cmat = mj_data.cam_xmat[cam_id].reshape(3, 3)
    half_h = frustum_depth * math.tan(math.radians(float(mj_model.cam_fovy[cam_id])) * 0.5)
    half_w = half_h * aspect
    corners = [
        cpos + cmat @ np.array((sx * half_w, sy * half_h, -frustum_depth), dtype=np.float64)
        for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    ]
    frustum_rgba = (0.2, 0.95, 0.35, 0.85)
    for idx in range(4):
        _add_scene_line(scene, cpos, corners[idx], 2.0, frustum_rgba)
        _add_scene_line(scene, corners[idx], corners[(idx + 1) % 4], 2.0, frustum_rgba)

    axis_end = cpos + cmat @ np.array((0.0, 0.0, -frustum_depth), dtype=np.float64)
    _add_scene_line(scene, cpos, axis_end, 2.5, (1.0, 0.35, 0.25, 0.9))


def depth_to_overlay_rgb(
    depth_norm: np.ndarray,
    scale: int = 4,
    velocities: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Convert normalized SSR depth ``[H, W]`` in ``[0, 1]`` to an RGB uint8 HUD overlay."""
    gray = np.round(np.clip(np.asarray(depth_norm, dtype=np.float32), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    if scale > 1:
        gray = np.repeat(np.repeat(gray, scale, axis=0), scale, axis=1)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)

    if velocities is not None:
        vx, vy, vyaw = velocities
        footer_h = 74
        footer = Image.new("RGB", (rgb.shape[1], footer_h), (24, 28, 34))
        draw = ImageDraw.Draw(footer)
        font = ImageFont.load_default()
        draw.text((8, 6), "Command Vel", fill=(150, 210, 255), font=font)
        draw.text((8, 24), f"vx  : {vx:+.2f} m/s", fill=(235, 240, 245), font=font)
        draw.text((8, 40), f"vy  : {vy:+.2f} m/s", fill=(235, 240, 245), font=font)
        draw.text((8, 56), f"vyaw: {vyaw:+.2f} r/s", fill=(235, 240, 245), font=font)
        footer_arr = np.array(footer, dtype=np.uint8)
        footer_arr[0, :, :] = 140
        rgb = np.concatenate((rgb, footer_arr), axis=0)

    rgb[0, :, :] = 200
    rgb[-1, :, :] = 200
    rgb[:, 0, :] = 200
    rgb[:, -1, :] = 200
    return rgb


def _composite_overlay(
    frame_rgb: np.ndarray,
    depth_norm: np.ndarray,
    cmd_vel: tuple[float, float, float],
) -> np.ndarray:
    out = np.array(frame_rgb, copy=True)
    ov = depth_to_overlay_rgb(depth_norm, scale=4, velocities=cmd_vel)
    oh, ow = ov.shape[:2]
    fh, fw = out.shape[:2]
    margin = 12
    if fw >= ow + margin and fh >= oh + margin:
        out[margin : margin + oh, fw - ow - margin : fw - margin] = ov
    return out


@dataclass(frozen=True)
class CourseModelInfo:
    """Compiled MuJoCo model paired with canonical joint/body/site index lookups."""

    mj_model: mujoco.MjModel
    qpos_adr: np.ndarray  # [21] indices into mj_data.qpos
    dof_adr: np.ndarray  # [21] indices into mj_data.qvel
    torso_body_id: int
    terrain_body_id: int
    foot_site_ids: tuple[int, ...]
    excluded_contact_body_ids: frozenset[int]


def build_auto_course_model(*, seed: int = 42) -> CourseModelInfo:
    """Build pure-MuJoCo 21-DoF X2 Ultra + 5-category +X SSR obstacle course."""
    spec = build_x2_ultra_spec()

    # Match MJLab MujocoCfg + SsrEnvCfg physics solver settings.
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 100
    spec.option.ls_iterations = 50
    spec.option.tolerance = 1e-8
    spec.option.impratio = 1.0

    # Ensure sufficient offscreen framebuffer & depth near/far range (0.02 m .. 100 m).
    spec.stat.extent = 2.0
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 50.0
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 1280)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 720)
    spec.visual.scale.camera = 0.02
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.specular = [0.10, 0.10, 0.10]

    # Add 21 motor actuators in exact CANONICAL_JOINT_NAMES order.
    for name, effort in zip(CANONICAL_JOINT_NAMES, EFFORT_LIMITS_NM, strict=True):
        spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-float(effort), float(effort)],
        )

    # Attach MuJoCo <camera> aligned 1-to-1 with waist_depth_camera site (+X forward -> -Z_cam).
    pitch_rad = math.radians(float(WAIST_CAMERA_MOUNT["pitch_down_deg"]))
    r_site = Rotation.from_euler("y", pitch_rad).as_matrix()
    r_cam = np.column_stack((-r_site[:, 1], r_site[:, 2], -r_site[:, 0]))
    q_xyzw = Rotation.from_matrix(r_cam).as_quat()
    quat_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    spec.body(str(WAIST_CAMERA_MOUNT["parent_body"])).add_camera(
        name=_DEPTH_CAMERA_NAME,
        pos=list(WAIST_CAMERA_MOUNT["pos"]),  # type: ignore[arg-type]
        quat=quat_wxyz,
        fovy=float(WAIST_CAMERA_MOUNT["nominal_vfov_deg"]),
    )

    # Lighting and course terrain geometry.
    spec.add_texture(
        name="ssr_skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.35, 0.52, 0.72],
        rgb2=[0.06, 0.08, 0.12],
        width=256,
        height=1536,
    )
    spec.worldbody.add_light(
        pos=[15.0, -6.0, 12.0],
        dir=[-0.2, 0.25, -1.0],
        diffuse=[0.7, 0.7, 0.7],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )

    terrain_body = spec.worldbody.add_body(name="ssr_terrain", pos=[0.0, 0.0, 0.0])
    ty0, ty1 = -_COURSE_HALF_WIDTH, _COURSE_HALF_WIDTH
    rng = np.random.default_rng(seed)
    dummy_grid = np.zeros((1, 1), dtype=np.float32)

    border_rgba = _TERRAIN_COLORS["border"]
    # Single flat surrounding ground level at z = 0.0 m on all 4 sides of the course.
    full_x0 = _COURSE_X_MIN - _BORDER_WIDTH
    full_x1 = _COURSE_X_MAX + _BORDER_WIDTH
    full_y0 = ty0 - _BORDER_WIDTH
    full_y1 = ty1 + _BORDER_WIDTH
    for bx0, bx1, by0, by1 in (
        (full_x0, _COURSE_X_MIN, full_y0, full_y1),
        (_COURSE_X_MAX, full_x1, full_y0, full_y1),
        (_COURSE_X_MIN, _COURSE_X_MAX, full_y0, ty0),
        (_COURSE_X_MIN, _COURSE_X_MAX, ty1, full_y1),
    ):
        _add_box_geom(
            terrain_body, bx0, bx1, by0, by1, _SLAB_BOT, 0.0, border_rgba, _FRICTION
        )

    # Flat pads: start (-2.00..1.50), transitions between sections, and finish (29.15..34.00).
    for px0, px1, rgba in (
        (_COURSE_X_MIN, 1.50, _TERRAIN_COLORS["slope"]),
        (7.50, 8.50, _TERRAIN_COLORS["stairs"]),
        (11.80, 12.80, _TERRAIN_COLORS["discrete"]),
        (16.80, 17.80, _TERRAIN_COLORS["gap"]),
        (22.15, 23.15, _TERRAIN_COLORS["platform"]),
        (29.15, _COURSE_X_MAX, _TERRAIN_COLORS["platform"]),
    ):
        _add_box_geom(terrain_body, px0, px1, ty0, ty1, _SLAB_BOT, 0.0, rgba, _FRICTION)

    # 1. Slope (1.50..7.50): 12 deg up/down ramp with +/- 1.5 cm continuous hfield roughness.
    _build_rough_slope(
        spec,
        terrain_body,
        dummy_grid,
        1e6,
        1e6,
        1.0,
        1.50,
        7.50,
        ty0,
        ty1,
        crest_z=2.0 * math.tan(math.radians(12.0)),
        amp=0.015,
        grid_spacing=0.05,
        noise_scale=0.10,
        edge_taper=0.15,
        rgba=_TERRAIN_COLORS["slope"],
        friction=_FRICTION,
        rng=rng,
        hfield_name="ssr_auto_course_slope",
    )

    # 2. Stairs (8.50..11.80): 4 steps up (0.15 m rise, 0.30 m tread -> 0.60 m), 0.90 m landing, 4 down.
    _build_stairs(
        terrain_body,
        dummy_grid,
        1e6,
        1e6,
        1.0,
        8.50,
        11.80,
        ty0,
        ty1,
        tread=0.30,
        rise=0.15,
        slab_bot=_SLAB_BOT,
        rgba=_TERRAIN_COLORS["stairs"],
        friction=_FRICTION,
        down_first=False,
    )

    # 3. Discrete (12.80..16.80): 0.50 m x 0.50 m blocks with +/- 6 cm (12 cm span) height variation.
    disc_rgba = _TERRAIN_COLORS["discrete"]
    for ix in range(8):
        for iy in range(8):
            bx0 = 12.80 + ix * 0.50
            by0 = ty0 + iy * 0.50
            z_top = float(rng.uniform(-0.06, 0.06))
            z_bot = min(_FLOOR_DEPTH, z_top - 0.25)
            _add_box_geom(
                terrain_body, bx0, bx0 + 0.50, by0, by0 + 0.50, z_bot, z_top, disc_rgba, _FRICTION
            )

    # 4. Gap (17.80..22.15): 0.40 m and 0.55 m gaps (0.45 m deep) with 1.20 m bridge.
    gap_rgba = _TERRAIN_COLORS["gap"]
    gap_d = 0.45
    for gx0, gx1 in ((17.80, 18.60), (19.00, 20.20), (20.75, 22.15)):
        _add_box_geom(terrain_body, gx0, gx1, ty0, ty1, -gap_d - 0.25, 0.0, gap_rgba, _FRICTION)
    for px0, px1 in ((18.60, 19.00), (20.20, 20.75)):
        _add_box_geom(
            terrain_body, px0, px1, ty0, ty1, -gap_d - 0.25, -gap_d, border_rgba, _FRICTION
        )

    # 5. Platform (23.15..29.15): 0.25 m and 0.35 m raised platforms separated by 2.0 m flat ground.
    plat_rgba = _TERRAIN_COLORS["platform"]
    _add_box_geom(terrain_body, 23.15, 25.15, ty0, ty1, _SLAB_BOT, 0.25, plat_rgba, _FRICTION)
    _add_box_geom(terrain_body, 25.15, 27.15, ty0, ty1, _SLAB_BOT, 0.0, plat_rgba, _FRICTION)
    _add_box_geom(terrain_body, 27.15, 29.15, ty0, ty1, _SLAB_BOT, 0.35, plat_rgba, _FRICTION)

    mj_model = spec.compile()
    qpos_adr = np.empty(NUM_ACTIONS, dtype=np.int64)
    dof_adr = np.empty(NUM_ACTIONS, dtype=np.int64)
    for i, jname in enumerate(CANONICAL_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Canonical joint missing in compiled model: {jname}")
        qpos_adr[i] = mj_model.jnt_qposadr[jid]
        dof_adr[i] = mj_model.jnt_dofadr[jid]

    torso_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    terrain_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "ssr_terrain")
    foot_site_ids = tuple(
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, sname)
        for sname in FOOT_SOLE_SITE_NAMES
    )
    excluded_ids = frozenset(
        bid
        for bname in TERMINATION_EXCLUDED_BODIES
        if (bid := mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)) >= 0
    )

    return CourseModelInfo(
        mj_model=mj_model,
        qpos_adr=qpos_adr,
        dof_adr=dof_adr,
        torso_body_id=torso_body_id,
        terrain_body_id=terrain_body_id,
        foot_site_ids=foot_site_ids,
        excluded_contact_body_ids=excluded_ids,
    )


class MujocoDepthCamera:
    """Offscreen 64x36 -> 36x36 cropped metric depth renderer matching SSR Appendix D."""

    def __init__(self, mj_model: mujoco.MjModel, camera_name: str) -> None:
        self.mj_model = mj_model
        self.camera_name = camera_name
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) < 0:
            raise ValueError(f"Camera not found in MuJoCo model: {camera_name}")
        self.depth_min = float(WAIST_CAMERA_MOUNT["depth_min_m"])
        self.depth_max = float(WAIST_CAMERA_MOUNT["depth_max_m"])
        self._opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self._opt)
        _configure_render_options(self._opt, show_camera_viz=False)
        self._renderer: mujoco.Renderer | None = None

    def render_normalized(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Return ``(36, 36)`` float32 normalized depth in ``[0.0, 1.0]``."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.mj_model, height=_RENDER_HEIGHT, width=_RENDER_WIDTH
            )
            self._renderer.enable_depth_rendering()
        self._renderer.update_scene(mj_data, camera=self.camera_name, scene_option=self._opt)
        depth_full = self._renderer.render()
        depth_crop = np.asarray(
            depth_full[:, _CROP_X0 : _CROP_X0 + _CROP_SIZE], dtype=np.float32
        )
        depth_m = np.where(
            (~np.isfinite(depth_crop)) | (depth_crop <= 0.0), self.depth_max, depth_crop
        )
        depth_m = np.clip(depth_m, self.depth_min, self.depth_max)
        denom = max(self.depth_max - self.depth_min, 1e-6)
        return ((depth_m - self.depth_min) / denom).astype(np.float32, copy=False)

    def release(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class SsrSim2SimPolicy:
    """Pure ONNX Runtime 50 Hz SSR inference wrapper with 5-frame history and GRU state."""

    def __init__(self, model_path: Path, *, action_delay: int = 0) -> None:
        if action_delay < 0:
            raise ValueError(f"action_delay must be >= 0, got {action_delay}")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        expected_inputs = {"proprio_history", "depth", "gru_h_in"}
        if set(inputs) != expected_inputs:
            raise ValueError(
                f"ONNX model {model_path} inputs {sorted(inputs)} do not match "
                f"SSR contract {sorted(expected_inputs)}"
            )
        outputs = {out.name for out in self.session.get_outputs()}
        expected_outputs = {"action_mean", "gru_h_out"}
        if not expected_outputs.issubset(outputs):
            raise ValueError(
                f"ONNX model {model_path} outputs {sorted(outputs)} missing {sorted(expected_outputs)}"
            )

        self.history_len = int(inputs["proprio_history"].shape[1])
        self.gru_dim = int(inputs["gru_h_in"].shape[1])
        self.default_q = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
        self.action_scale = np.asarray(JOINT_SCALE, dtype=np.float32)
        self.cmd_scale = np.asarray(OBS_SCALE_CMD, dtype=np.float32)
        self.action_delay = int(action_delay)

        self.gru_h = np.zeros((1, self.gru_dim), dtype=np.float32)
        self.proprio_history = np.zeros((1, self.history_len, 72), dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self._action_queue: deque[np.ndarray] = deque(maxlen=self.action_delay + 1)
        self._history_initialized = False

    def reset(self) -> None:
        self.gru_h.fill(0.0)
        self.proprio_history.fill(0.0)
        self.last_action.fill(0.0)
        self._action_queue.clear()
        self._history_initialized = False

    def build_proprio(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_canon: np.ndarray,
        dq_canon: np.ndarray,
    ) -> np.ndarray:
        """Build SSR 72-D proprioception matching ``ssr_mjlab.tasks.observations``."""
        omega_b = np.asarray(base_ang_vel_b, dtype=np.float32) * float(OBS_SCALE_ANG_VEL)
        g_b = quat_rotate_inverse(base_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        cmd = np.asarray(cmd_vel, dtype=np.float32) * self.cmd_scale
        q_rel = (
            np.asarray(q_canon, dtype=np.float32) - self.default_q
        ) * float(OBS_SCALE_DOF_POS)
        dq = np.asarray(dq_canon, dtype=np.float32) * float(OBS_SCALE_DOF_VEL)
        prev_act = self.last_action * float(OBS_SCALE_PREV_ACTION)
        proprio = np.concatenate((omega_b, g_b, cmd, q_rel, dq, prev_act), axis=0)
        return np.clip(proprio, -float(OBS_CLIP), float(OBS_CLIP)).astype(np.float32, copy=False)

    def infer_target_q(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_canon: np.ndarray,
        dq_canon: np.ndarray,
        depth: np.ndarray,
    ) -> np.ndarray:
        """Push current proprioception, step ONNX policy, and return 21-DoF target positions."""
        proprio = self.build_proprio(base_quat_wxyz, base_ang_vel_b, cmd_vel, q_canon, dq_canon)
        if not self._history_initialized:
            self.proprio_history[0, :, :] = proprio[None, :]
            self._history_initialized = True
        else:
            if self.history_len > 1:
                self.proprio_history[:, :-1, :] = self.proprio_history[:, 1:, :]
            self.proprio_history[:, -1, :] = proprio

        depth_in = np.asarray(depth, dtype=np.float32).reshape(1, 1, _CROP_SIZE, _CROP_SIZE)
        action_mean, gru_h_out = self.session.run(
            ["action_mean", "gru_h_out"],
            {
                "proprio_history": self.proprio_history,
                "depth": depth_in,
                "gru_h_in": self.gru_h,
            },
        )
        self.gru_h = np.asarray(gru_h_out, dtype=np.float32)
        clipped = np.clip(action_mean[0], -float(ACTION_CLIP), float(ACTION_CLIP)).astype(
            np.float32, copy=False
        )
        self.last_action[:] = clipped

        if self.action_delay > 0:
            self._action_queue.append(clipped.copy())
            delayed = (
                self._action_queue[0]
                if len(self._action_queue) > self.action_delay
                else np.zeros_like(clipped)
            )
        else:
            delayed = clipped
        return (self.default_q + delayed * self.action_scale).astype(np.float32, copy=False)


def _resolve_onnx_model(model_path: Path, tmp_dir: Path) -> Path:
    """Validate ``model_path``, auto-exporting ``.pt`` checkpoints via ``scripts/export_onnx.py``."""
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")
    if model_path.suffix.lower() != ".pt":
        return model_path

    repo_root = Path(__file__).resolve().parents[1]
    export_script = repo_root / "scripts" / "export_onnx.py"
    if not export_script.exists():
        raise SystemExit(
            f"'{model_path.name}' is a PyTorch checkpoint; export it to .onnx first:\n"
            f"  ./mjlab-env.sh run python scripts/export_onnx.py --checkpoint {model_path} --output policy.onnx"
        )
    py_exe = repo_root / ".venv" / "bin" / "python"
    if not py_exe.exists():
        py_exe = Path(sys.executable)

    onnx_path = tmp_dir / f"{model_path.stem}.onnx"
    cmd = [
        str(py_exe),
        str(export_script),
        "--checkpoint",
        str(model_path),
        "--output",
        str(onnx_path),
    ]
    print(f"[sim2sim] Auto-exporting {model_path.name} -> {onnx_path} ...")
    subprocess.run(cmd, check=True)
    return onnx_path


def _substep_max_illegal_force(info: CourseModelInfo, mj_data: mujoco.MjData) -> float:
    """Return max terrain contact force (N) on robot links outside ``TERMINATION_EXCLUDED_BODIES``."""
    terrain_bodies = (0, info.terrain_body_id)
    max_force = 0.0
    force6 = np.zeros(6, dtype=np.float64)
    mj_model = info.mj_model
    for idx in range(mj_data.ncon):
        contact = mj_data.contact[idx]
        b1 = int(mj_model.geom_bodyid[contact.geom1])
        b2 = int(mj_model.geom_bodyid[contact.geom2])
        if b1 in terrain_bodies and b2 not in terrain_bodies:
            robot_body = b2
        elif b2 in terrain_bodies and b1 not in terrain_bodies:
            robot_body = b1
        else:
            continue
        if robot_body in info.excluded_contact_body_ids:
            continue
        mujoco.mj_contactForce(mj_model, mj_data, idx, force6)
        fmag = float(np.linalg.norm(force6[:3]))
        if fmag > max_force:
            max_force = fmag
    return max_force


def _update_viewer(
    viewer,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    depth_frame: np.ndarray,
    cmd_vel: tuple[float, float, float],
    *,
    show_camera_viz: bool,
    show_depth_overlay: bool,
) -> None:
    if show_camera_viz and getattr(viewer, "user_scn", None) is not None:
        with viewer.lock():
            viewer.user_scn.ngeom = 0
            add_camera_frustum_to_scene(
                viewer.user_scn, mj_model, mj_data, _DEPTH_CAMERA_NAME, aspect=1.0
            )
    if show_depth_overlay:
        vp = viewer.viewport
        rgb = depth_to_overlay_rgb(depth_frame, scale=4, velocities=cmd_vel)
        oh, ow = rgb.shape[:2]
        if vp.width >= ow + 12 and vp.height >= oh + 12:
            rect = mujoco.MjrRect(
                left=vp.left + vp.width - ow - 12,
                bottom=vp.bottom + vp.height - oh - 12,
                width=ow,
                height=oh,
            )
            viewer.set_images((rect, rgb))
    viewer.sync()


def _record_frame(
    renderer: mujoco.Renderer,
    writer,
    rec_cam: mujoco.MjvCamera,
    rec_opt: mujoco.MjvOption,
    torso_id: int,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    depth_frame: np.ndarray,
    cmd_vel: tuple[float, float, float],
    *,
    show_camera_viz: bool,
    show_depth_overlay: bool,
) -> None:
    rec_cam.lookat[:] = mj_data.xpos[torso_id].copy()
    rec_cam.distance, rec_cam.azimuth, rec_cam.elevation = 3.2, 90.0, -20.0
    renderer.update_scene(mj_data, camera=rec_cam, scene_option=rec_opt)
    if show_camera_viz:
        add_camera_frustum_to_scene(
            renderer.scene, mj_model, mj_data, _DEPTH_CAMERA_NAME, aspect=1.0
        )
    frame_rgb = renderer.render()
    if show_depth_overlay:
        frame_rgb = _composite_overlay(frame_rgb, depth_frame, cmd_vel)
    writer.append_data(frame_rgb)


def run(args: argparse.Namespace) -> dict:
    info = build_auto_course_model(seed=args.seed)
    mj_model = info.mj_model
    mj_data = mujoco.MjData(mj_model)
    control_dt = PHYSICS_DT * CONTROL_DECIMATION  # 0.02 s (50 Hz)

    policy = SsrSim2SimPolicy(args.model, action_delay=args.action_delay)
    policy.reset()

    mj_data.qpos[:3] = args.spawn
    mj_data.qpos[3:7] = DEFAULT_ROOT_QUAT_WXYZ
    mj_data.qpos[info.qpos_adr] = DEFAULT_JOINT_POS
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp = np.asarray(JOINT_KP, dtype=np.float64)
    kd = np.asarray(JOINT_KD, dtype=np.float64)
    effort_limit = np.asarray(EFFORT_LIMITS_NM, dtype=np.float64)

    depth_camera = MujocoDepthCamera(mj_model, _DEPTH_CAMERA_NAME)
    depth_delay = int(args.depth_delay)
    depth_buffer: deque[np.ndarray] = deque(maxlen=depth_delay + 1)
    depth_period_s = 1.0 / max(float(args.depth_fps), 1e-6)
    next_depth_time = 0.0
    depth = np.ones((_CROP_SIZE, _CROP_SIZE), dtype=np.float32)

    video_path: Path | None = args.video
    if args.record and video_path is None:
        video_path = Path("runs/sim2sim/auto_course.mp4")

    rec_renderer: mujoco.Renderer | None = None
    writer = None
    rec_cam = mujoco.MjvCamera()
    rec_opt = mujoco.MjvOption()
    if video_path is not None:
        import imageio

        rec_renderer = mujoco.Renderer(mj_model, height=720, width=1280)
        mujoco.mjv_defaultCamera(rec_cam)
        mujoco.mjv_defaultOption(rec_opt)
        _configure_render_options(rec_opt, show_camera_viz=not args.no_camera_viz)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(video_path), fps=round(1.0 / control_dt))

    # Prime EGL camera renderer before launching GLFW passive viewer.
    depth = depth_camera.render_normalized(mj_data)
    viewer = None
    rate = RateLimiter(1.0 / control_dt) if args.viewer else None
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(mj_model, mj_data, show_left_ui=False, show_right_ui=False)
        _configure_render_options(viewer.opt, show_camera_viz=not args.no_camera_viz)
        if not args.no_depth_overlay:
            viewer.set_texts(
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, " ", "")
            )

    sections = {
        name: {"x_start": xs, "x_end": xe, "entered": False, "completed": False, "time_s": None}
        for name, xs, xe in TERRAIN_SECTIONS
    }
    max_x = float(mj_data.qpos[0])
    max_abs_y = abs(float(mj_data.qpos[1]))
    min_z = float(mj_data.qpos[2])
    fall_step: int | None = None
    fall_reasons: list[str] = []
    ever_fell = False
    completed_steps = 0
    non_foot_contact_steps = 0
    max_non_foot_force_n = 0.0
    depth_stds: list[float] = []
    finish_hold = 25

    try:
        for tick in range(args.max_steps):
            if viewer is not None and not viewer.is_running():
                break

            if tick * control_dt + 1e-6 >= next_depth_time:
                frame = depth_camera.render_normalized(mj_data)
                depth_stds.append(float(frame.std()))
                if depth_delay > 0:
                    depth_buffer.append(frame.copy())
                    frame = (
                        depth_buffer[-(depth_delay + 1)]
                        if len(depth_buffer) > depth_delay
                        else depth_buffer[0]
                    )
                depth = frame
                next_depth_time += depth_period_s

            if tick < args.stand_steps:
                cmd_vel = (0.0, 0.0, 0.0)
            else:
                cmd_vel = _stage1_straight_line_command(
                    mj_data.qpos[3:7],
                    float(mj_data.qpos[1]),
                    float(np.clip(args.speed, 0.0, 1.2)),
                    args.heading_kp,
                    args.lateral_kp,
                )

            q_canon = mj_data.qpos[info.qpos_adr]
            dq_canon = mj_data.qvel[info.dof_adr]
            q_target = policy.infer_target_q(
                base_quat_wxyz=mj_data.qpos[3:7],
                base_ang_vel_b=mj_data.qvel[3:6],
                cmd_vel=cmd_vel,
                q_canon=q_canon,
                dq_canon=dq_canon,
                depth=depth,
            )

            step_illegal_force = 0.0
            for _ in range(CONTROL_DECIMATION):
                torque = kp * (q_target - mj_data.qpos[info.qpos_adr]) - kd * mj_data.qvel[info.dof_adr]
                mj_data.ctrl[:] = np.clip(torque, -effort_limit, effort_limit)
                mujoco.mj_step(mj_model, mj_data)
                step_illegal_force = max(
                    step_illegal_force, _substep_max_illegal_force(info, mj_data)
                )

            completed_steps += 1
            if step_illegal_force > 1.0:
                non_foot_contact_steps += 1
            max_non_foot_force_n = max(max_non_foot_force_n, step_illegal_force)

            x, y, z = float(mj_data.qpos[0]), float(mj_data.qpos[1]), float(mj_data.qpos[2])
            gravity = quat_rotate_inverse(
                mj_data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32)
            )
            rel_foot_h = (
                z - min(float(mj_data.site_xpos[sid, 2]) for sid in info.foot_site_ids)
                if info.foot_site_ids
                else z
            )

            reasons: list[str] = []
            if z < 0.30:
                reasons.append("root_z")
            if float(gravity[2]) > -0.4:
                reasons.append("tilt")
            if rel_foot_h < 0.35:
                reasons.append("rel_foot_h")
            if args.max_lateral_m > 0.0 and abs(y) > args.max_lateral_m:
                reasons.append("corridor_y")
            if not (np.isfinite(mj_data.qpos).all() and np.isfinite(mj_data.qvel).all()):
                reasons.append("non_finite")

            if reasons:
                ever_fell = True
                if fall_step is None:
                    fall_step = tick + 1
                    fall_reasons = reasons

            max_abs_y = max(max_abs_y, abs(y))
            min_z = min(min_z, z)
            if not ever_fell:
                max_x = max(max_x, x)
                for sec in sections.values():
                    if x >= sec["x_start"]:
                        sec["entered"] = True
                    if x >= sec["x_end"] and not sec["completed"]:
                        sec["completed"] = True
                        sec["time_s"] = float(mj_data.time)

            if viewer is not None:
                _update_viewer(
                    viewer,
                    mj_model,
                    mj_data,
                    depth,
                    cmd_vel,
                    show_camera_viz=not args.no_camera_viz,
                    show_depth_overlay=not args.no_depth_overlay,
                )
            if rec_renderer is not None and writer is not None:
                _record_frame(
                    rec_renderer,
                    writer,
                    rec_cam,
                    rec_opt,
                    info.torso_body_id,
                    mj_model,
                    mj_data,
                    depth,
                    cmd_vel,
                    show_camera_viz=not args.no_camera_viz,
                    show_depth_overlay=not args.no_depth_overlay,
                )

            if ever_fell and not args.allow_fall:
                break
            if max_x >= args.target_x and not ever_fell:
                finish_hold -= 1
                if finish_hold <= 0:
                    break
            if rate is not None:
                rate.sleep()
    finally:
        if viewer is not None:
            viewer.close()
        if writer is not None:
            writer.close()
        if rec_renderer is not None:
            rec_renderer.close()
        depth_camera.release()

    course_completed = max_x >= args.target_x and not ever_fell
    return {
        "passed": course_completed,
        "course_completed": course_completed,
        "completed_steps": completed_steps,
        "elapsed_sim_s": float(mj_data.time),
        "fall_step": fall_step,
        "fall_reasons": fall_reasons,
        "max_x_m": max_x,
        "max_abs_y_m": max_abs_y,
        "min_root_z": min_z,
        "non_foot_contact_steps": non_foot_contact_steps,
        "max_non_foot_force_n": max_non_foot_force_n,
        "depth_frames": len(depth_stds),
        "min_depth_frame_std": min(depth_stds) if depth_stds else 0.0,
        "sections": sections,
        "video_path": None if video_path is None else str(video_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model", type=Path, help="Exported SSR .onnx model (or .pt checkpoint)")
    ap.add_argument("--seed", type=int, default=42, help="Seed for discrete/rough course terrain")
    ap.add_argument("--speed", type=float, default=0.8, help="Forward command velocity (m/s)")
    ap.add_argument(
        "--heading-kp", type=float, default=1.0, help="Yaw hold gain toward +X (0 disables)"
    )
    ap.add_argument(
        "--lateral-kp",
        type=float,
        default=0.8,
        help="Centerline y=0 steering gain (rad/m, 0 disables lateral correction)",
    )
    ap.add_argument("--stand-steps", type=int, default=50, help="Initial standing steps at 50 Hz")
    ap.add_argument("--max-steps", type=int, default=2500, help="Maximum 50 Hz control steps")
    ap.add_argument("--target-x", type=float, default=30.0, help="Finish X past all terrains (m)")
    ap.add_argument(
        "--max-lateral-m", type=float, default=1.2, help="Max |y| corridor bound (<=0 disables)"
    )
    ap.add_argument(
        "--spawn",
        type=float,
        nargs=3,
        default=list(DEFAULT_ROOT_POS),
        metavar=("X", "Y", "Z"),
    )
    ap.add_argument(
        "--depth-fps", type=float, default=50.0, help="Depth camera refresh rate (Hz)"
    )
    ap.add_argument("--depth-delay", type=int, default=0, help="Depth frame buffer delay (frames)")
    ap.add_argument(
        "--action-delay", type=int, default=0, help="Policy action delay (50 Hz steps)"
    )
    ap.add_argument(
        "--record", action="store_true", help="Record MP4 to runs/sim2sim/auto_course.mp4"
    )
    ap.add_argument("--video", type=Path, default=None, help="Output MP4 path (enables recording)")
    ap.add_argument("--viewer", action="store_true", help="Show live MuJoCo passive viewer")
    ap.add_argument(
        "--no-depth-overlay", action="store_true", help="Hide top-right depth/velocity overlay"
    )
    ap.add_argument(
        "--no-camera-viz", action="store_true", help="Hide 3D waist depth camera frustum"
    )
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    ap.add_argument(
        "--allow-fall", action="store_true", help="Exit 0 even if policy falls/incomplete"
    )
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if not 0 <= args.stand_steps < args.max_steps:
        ap.error("--stand-steps must satisfy 0 <= stand-steps < max-steps")
    if args.depth_delay < 0 or args.action_delay < 0:
        ap.error("--depth-delay and --action-delay must be >= 0")

    with tempfile.TemporaryDirectory() as tmp_dir:
        args.model = _resolve_onnx_model(args.model, Path(tmp_dir))
        result = run(args)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"] and not args.allow_fall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
