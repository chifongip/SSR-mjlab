"""Programmatic MuJoCo sim2sim scene builders, config loading, and viewer HUD/frustum helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import yaml

from ssr_mjlab.robots.x2_ultra.config import (
    ALL_EFFORT_LIMITS_NM,
    ALL_JOINT_NAMES,
    CANONICAL_JOINT_NAMES,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_JOINT_NAMES,
    FOOT_SOLE_SITE_NAMES,
    JOINT_ARMATURE,
    JOINT_FRICTIONLOSS,
    NUM_ACTIONS,
    NUM_FIXED_JOINTS,
    PHYSICS_DT,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
    get_camera_mount,
)
from ssr_mjlab.robots.x2_ultra.model import DECIMATED_MESH_DIR, build_x2_ultra_xml
from ssr_mjlab.terrains.config import TERRAIN_GEOM_GROUP
from ssr_mjlab.terrains.generators import (
    _TERRAIN_COLORS,
    _add_box_geom,
    _build_rough_slope,
    _build_stairs,
)

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "config" / "ssr_sim2sim.yaml"
HEAD_CONFIG_PATH: Path = Path(__file__).resolve().parent / "config" / "ssr_sim2sim_head.yaml"
DEPTH_OCCLUDER_GEOM_GROUP: int = 5


def get_sim2sim_config_path(camera_preset: str = DEFAULT_CAMERA_PRESET) -> Path:
    """Return the default sim2sim YAML path for a canonical camera preset."""
    preset = str(get_camera_mount(camera_preset)["preset"])
    return HEAD_CONFIG_PATH if preset == "head" else DEFAULT_CONFIG_PATH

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

DEPTH_CAMERA_NAME: str = str(WAIST_CAMERA_MOUNT["site_name"])

_IDENTITY_MAT = np.eye(3, dtype=np.float64).ravel()
_ZEROS_3 = np.zeros(3, dtype=np.float64)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a sim2sim YAML config, resolving relative XML scene paths if present."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config: dict[str, Any] = yaml.safe_load(stream)
    scene = str(config.get("SCENE", "course"))
    if scene not in ("course", "flat"):
        scene_path = Path(scene)
        if not scene_path.is_absolute():
            config["SCENE"] = str((config_path.resolve().parent / scene_path).resolve())
        else:
            config["SCENE"] = str(scene_path)
    return config


def quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``vec`` from world frame into body frame defined by ``quat_wxyz``."""
    w = float(quat_wxyz[0])
    q_vec = np.asarray(quat_wxyz[1:4], dtype=np.float32)
    v = np.asarray(vec, dtype=np.float32)
    a = v * (2.0 * w * w - 1.0)
    b = 2.0 * w * np.cross(q_vec, v)
    c = 2.0 * float(np.dot(q_vec, v)) * q_vec
    return (a - b + c).astype(np.float32, copy=False)


def configure_render_options(
    opt: mujoco.MjvOption,
    *,
    show_camera_viz: bool,
    depth_mode: bool = False,
    has_depth_occluders: bool = False,
) -> None:
    """Configure visible geom groups for viewer/video (original LOD) vs depth camera (<15k LOD)."""
    opt.geomgroup[0] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    opt.geomgroup[TERRAIN_GEOM_GROUP] = 1
    if depth_mode and has_depth_occluders:
        opt.geomgroup[1] = 0
        opt.geomgroup[DEPTH_OCCLUDER_GEOM_GROUP] = 1
    else:
        opt.geomgroup[1] = 1
        opt.geomgroup[DEPTH_OCCLUDER_GEOM_GROUP] = 0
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
    camera_name: str = DEPTH_CAMERA_NAME,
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


def composite_overlay(
    frame_rgb: np.ndarray,
    depth_norm: np.ndarray,
    cmd_vel: tuple[float, float, float],
) -> np.ndarray:
    """Paste top-right depth + velocity HUD overlay onto an RGB video frame."""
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
    """Compiled 31-DoF MuJoCo model paired with canonical & fixed joint/body/site index lookups."""

    mj_model: mujoco.MjModel
    qpos_adr: np.ndarray  # [21] indices into mj_data.qpos (canonical policy joints)
    dof_adr: np.ndarray  # [21] indices into mj_data.qvel (canonical policy joints)
    fixed_qpos_adr: np.ndarray  # [10] indices into mj_data.qpos (PD-held fixed joints)
    fixed_dof_adr: np.ndarray  # [10] indices into mj_data.qvel (PD-held fixed joints)
    torso_body_id: int
    terrain_body_id: int
    foot_site_ids: tuple[int, ...]
    excluded_contact_body_ids: frozenset[int]


def _build_dual_lod_x2_spec(
    *, exclude_occluder_bodies: tuple[str, ...] = ()
) -> mujoco.MjSpec:
    """Build 31-DoF X2 Ultra spec with Dual-LOD visuals (group 1 full CAD, group 5 <15k depth).

    Starts from ``build_x2_ultra_xml()`` and matches ``build_x2_ultra_spec()`` physics 1-to-1
    without modifying any training-side robot builder code.
    """
    root = ET.fromstring(build_x2_ultra_xml())
    excluded_bodies = set(exclude_occluder_bodies)

    # Remove invisible internal IMU meshes and unreferenced collision mesh assets (~315k faces).
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            if "imu" in geom.attrib.get("mesh", ""):
                body.remove(geom)
    referenced = {geom.attrib["mesh"] for geom in root.iter("geom") if "mesh" in geom.attrib}
    asset = root.find("asset")
    if asset is not None:
        for mesh_el in list(asset.findall("mesh")):
            if mesh_el.attrib.get("name") not in referenced:
                asset.remove(mesh_el)

    # Pair full-detail group-1 visuals with <15k-triangle decimated group-5 depth proxies.
    if DECIMATED_MESH_DIR.is_dir() and asset is not None:
        dec_name_map: dict[str, str] = {}
        for mesh_el in list(asset.findall("mesh")):
            orig_name = mesh_el.attrib["name"]
            fname = Path(mesh_el.attrib["file"]).name
            dec_path = DECIMATED_MESH_DIR / fname
            if not dec_path.exists():
                continue
            dec_name = f"dec_{orig_name}"
            attrib = dict(mesh_el.attrib)
            attrib["name"] = dec_name
            attrib["file"] = str(dec_path.resolve())
            ET.SubElement(asset, "mesh", attrib)
            dec_name_map[orig_name] = dec_name

        for body in root.iter("body"):
            if body.attrib.get("name") in excluded_bodies:
                continue
            for geom in list(body.findall("geom")):
                mname = geom.attrib.get("mesh")
                if mname not in dec_name_map:
                    continue
                if geom.attrib.get("group") == "3" or geom.attrib.get("class") in (
                    "collision",
                    "foot",
                ):
                    continue
                proxy = ET.fromstring(ET.tostring(geom, encoding="unicode"))
                proxy.attrib.pop("name", None)
                proxy.set("mesh", dec_name_map[mname])
                proxy.set("group", str(DEPTH_OCCLUDER_GEOM_GROUP))
                proxy.set("contype", "0")
                proxy.set("conaffinity", "0")
                body.append(proxy)

    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for geom in spec.geoms:
        is_collision = geom.group == 3 or (geom.contype != 0)
        if is_collision:
            geom.contype = 1
            geom.conaffinity = 0
            geom.priority = 1
            is_foot = geom.name and "foot" in geom.name and "collision" in geom.name
            geom.condim = 3 if is_foot else 1
        else:
            geom.contype = 0
            geom.conaffinity = 0
    for jnt in spec.joints:
        if jnt.type != mujoco.mjtJoint.mjJNT_FREE:
            jnt.armature = JOINT_ARMATURE
            jnt.frictionloss = JOINT_FRICTIONLOSS
    return spec


def _build_base_x2_spec(*, camera_preset: str = DEFAULT_CAMERA_PRESET) -> mujoco.MjSpec:
    """Build 31-DoF X2 Ultra MjSpec with all 31 actuators, depth camera, and lighting."""
    cam_mount = get_camera_mount(camera_preset)
    spec = _build_dual_lod_x2_spec(
        exclude_occluder_bodies=tuple(cam_mount["exclude_occluder_bodies"]),  # type: ignore[arg-type]
    )

    # Match MJLab MujocoCfg + SsrEnvCfg physics solver settings.
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 100
    spec.option.ls_iterations = 50
    spec.option.tolerance = 1e-8
    spec.option.impratio = 1.0

    # Frame viewer on the spawn robot (matching CReF-mjlab) and ensure depth clip range.
    spec.stat.center = [0.0, 0.0, 0.5]
    spec.stat.extent = 2.0
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 50.0
    spec.visual.global_.azimuth = -130.0
    spec.visual.global_.elevation = -20.0
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 1280)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 720)
    spec.visual.scale.camera = 0.02
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.specular = [0.10, 0.10, 0.10]

    # Add all 31 motor actuators: 21 CANONICAL_JOINT_NAMES followed by 10 FIXED_JOINT_NAMES.
    for name, effort in zip(ALL_JOINT_NAMES, ALL_EFFORT_LIMITS_NM, strict=True):
        spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-float(effort), float(effort)],
        )

    # Attach MuJoCo <camera> aligned 1-to-1 with the selected camera site (+X forward -> -Z_cam).
    pitch_rad = math.radians(float(cam_mount["pitch_down_deg"]))
    r_site = Rotation.from_euler("y", pitch_rad).as_matrix()
    r_cam = np.column_stack((-r_site[:, 1], r_site[:, 2], -r_site[:, 0]))
    q_xyzw = Rotation.from_matrix(r_cam).as_quat()
    quat_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    spec.body(str(cam_mount["parent_body"])).add_camera(
        name=str(cam_mount["site_name"]),
        pos=list(cam_mount["pos"]),  # type: ignore[arg-type]
        quat=quat_wxyz,
        fovy=float(cam_mount["nominal_vfov_deg"]),
    )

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
    return spec


def _index_compiled_model(mj_model: mujoco.MjModel) -> CourseModelInfo:
    qpos_adr = np.empty(NUM_ACTIONS, dtype=np.int64)
    dof_adr = np.empty(NUM_ACTIONS, dtype=np.int64)
    for i, jname in enumerate(CANONICAL_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Canonical joint missing in compiled model: {jname}")
        qpos_adr[i] = mj_model.jnt_qposadr[jid]
        dof_adr[i] = mj_model.jnt_dofadr[jid]

    fixed_qpos_adr = np.empty(NUM_FIXED_JOINTS, dtype=np.int64)
    fixed_dof_adr = np.empty(NUM_FIXED_JOINTS, dtype=np.int64)
    for i, jname in enumerate(FIXED_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Fixed joint missing in compiled model: {jname}")
        fixed_qpos_adr[i] = mj_model.jnt_qposadr[jid]
        fixed_dof_adr[i] = mj_model.jnt_dofadr[jid]

    torso_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if torso_body_id < 0:
        torso_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    terrain_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "ssr_terrain")
    if terrain_body_id < 0:
        terrain_body_id = 0
    foot_site_ids = tuple(
        sid
        for sname in FOOT_SOLE_SITE_NAMES
        if (sid := mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, sname)) >= 0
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
        fixed_qpos_adr=fixed_qpos_adr,
        fixed_dof_adr=fixed_dof_adr,
        torso_body_id=torso_body_id,
        terrain_body_id=terrain_body_id,
        foot_site_ids=foot_site_ids,
        excluded_contact_body_ids=excluded_ids,
    )


def _add_course_terrain(spec: mujoco.MjSpec, *, seed: int) -> None:
    # Attach static terrain geoms directly to worldbody (body 0) so MuJoCo excludes them
    # from stat.meanmass and scales mjVIS_PERTFORCE (elastic band) arrows against robot mass.
    terrain_body = spec.worldbody
    ty0, ty1 = -_COURSE_HALF_WIDTH, _COURSE_HALF_WIDTH
    rng = np.random.default_rng(seed)
    dummy_grid = np.zeros((1, 1), dtype=np.float32)

    border_rgba = _TERRAIN_COLORS["border"]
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
        _add_box_geom(terrain_body, bx0, bx1, by0, by1, _SLAB_BOT, 0.0, border_rgba, _FRICTION)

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


def _add_flat_terrain(spec: mujoco.MjSpec) -> None:
    spec.add_texture(
        name="ssr_groundplane",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.24, 0.32, 0.40],
        rgb2=[0.16, 0.22, 0.30],
        markrgb=[0.75, 0.78, 0.82],
        width=300,
        height=300,
    )
    mat = spec.add_material(name="ssr_groundplane_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "ssr_groundplane"
    mat.texuniform = True
    mat.texrepeat = [5.0, 5.0]
    mat.reflectance = 0.15

    terrain_body = spec.worldbody
    terrain_body.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="ssr_groundplane_mat",
        group=TERRAIN_GEOM_GROUP,
        contype=1,
        conaffinity=1,
        condim=3,
        friction=[_FRICTION, 0.005, 0.0001],
    )


def build_sim2sim_model(
    scene: str | Path = "course",
    *,
    seed: int = 42,
    camera_preset: str = DEFAULT_CAMERA_PRESET,
) -> CourseModelInfo:
    """Build a pure-MuJoCo 31-DoF X2 Ultra model for ``course``, ``flat``, or custom XML."""
    scene_str = str(scene)
    if scene_str == "course":
        spec = _build_base_x2_spec(camera_preset=camera_preset)
        _add_course_terrain(spec, seed=seed)
        return _index_compiled_model(spec.compile())
    if scene_str == "flat":
        spec = _build_base_x2_spec(camera_preset=camera_preset)
        _add_flat_terrain(spec)
        return _index_compiled_model(spec.compile())
    xml_path = Path(scene_str)
    if not xml_path.exists():
        raise FileNotFoundError(f"Custom sim2sim scene XML not found: {xml_path}")
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    return _index_compiled_model(mj_model)


def build_auto_course_model(
    *, seed: int = 42, camera_preset: str = DEFAULT_CAMERA_PRESET
) -> CourseModelInfo:
    """Build pure-MuJoCo 31-DoF X2 Ultra + 5-category +X SSR obstacle course."""
    return build_sim2sim_model("course", seed=seed, camera_preset=camera_preset)


def reset_robot_to_standing(
    info: CourseModelInfo,
    mj_data: mujoco.MjData,
    spawn_pos: tuple[float, float, float] | list[float] | np.ndarray = DEFAULT_ROOT_POS,
) -> None:
    """Initialize floating base and all 31 joints to ``HOME_KEYFRAME`` standing pose."""
    mj_data.qpos[:3] = np.asarray(spawn_pos, dtype=np.float64)
    mj_data.qpos[3:7] = DEFAULT_ROOT_QUAT_WXYZ
    mj_data.qpos[info.qpos_adr] = DEFAULT_JOINT_POS
    mj_data.qpos[info.fixed_qpos_adr] = FIXED_DEFAULT_JOINT_POS
    mj_data.qvel[:] = 0.0
    mj_data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(info.mj_model, mj_data)


def substep_max_illegal_force(info: CourseModelInfo, mj_data: mujoco.MjData) -> float:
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
