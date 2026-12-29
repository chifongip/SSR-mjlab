"""Visualize single AMP clips or browse an entire AMP dataset directly in native MuJoCo.

Supports single .npz files, a terrain directory (e.g. assets/amp_dataset/platform), or a full
5-terrain dataset directory (e.g. assets/amp_dataset):

  # 1. Interactive MuJoCo playlist viewer (single window, instant hotkeys, dynamic terrain guides):
  ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset --unique --auto-advance
  ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset/platform --unique

  # 2. Fast headless contact-sheet overview (1 grouped PNG sheet per category, all clips at a glance):
  MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
      --unique --contact-sheets /tmp/amp_overview

  # 3. Single concatenated MP4 showreel of all selected clips with on-frame HUD:
  MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
      --unique --reel /tmp/amp_all_70.mp4 --speed 1.5

  # 4. Single-clip filmstrip PNG or MP4 (backward-compatible):
  MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset/gap/gap_kit_314_06.npz \
      --filmstrip out_filmstrip.png --num-frames 8
  MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset/slope/slope_cmu_74_18.npz \
      --mp4 out_preview.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

# Default to hardware EGL when running headless rendering without DISPLAY
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ssr_mjlab.robots.x2_ultra.config import CANONICAL_JOINT_NAMES, STEP_DT
from ssr_mjlab.robots.x2_ultra.model import build_x2_ultra_spec

_MAX_STEP_PADS: int = 24
_SUBSET_ORDER: tuple[str, ...] = (
    "forward",
    "turn",
    "backward",
    "slope",
    "stairs",
    "step",
    "gap",
    "platform",
)


@dataclass
class ClipItem:
    """Resolved dataset clip entry for playlist or batch visualization."""

    path: Path
    group: str
    clip_id: str
    mirror_path: Path | None = None


@dataclass
class LoadedClip:
    """In-memory trajectory and inferred terrain visual guides for one clip."""

    item: ClipItem
    rp: np.ndarray  # [T, 3]
    rq: np.ndarray  # [T, 4] wxyz
    jp: np.ndarray  # [T, 21]
    rf_w: np.ndarray  # [T, 3]
    lf_w: np.ndarray  # [T, 3]
    plane_pos: np.ndarray  # [3]
    plane_quat: np.ndarray  # [4] wxyz
    step_pads: list[tuple[np.ndarray, float]]
    slope_deg: float
    label: str
    stats_str: str


def _reconstruct_from_amp_63(
    frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct accurate world root trajectory + world foot soles from 63-dim AMP frames.

    For ZYX Euler angles R = Rz(yaw) @ Ry(pitch) @ Rx(roll), projected gravity in body frame is:
        g_b = R^T @ [0, 0, -1]^T = [+sin(pitch), -cos(pitch)*sin(roll), -cos(pitch)*cos(roll)]^T
    Therefore:
        pitch = +arcsin(clip(g_b[0], -1, 1))
        roll  = atan2(-g_b[1], -g_b[2])
    """
    T = len(frames)
    q = frames[:, 9:30].astype(np.float64)
    root_quat = np.zeros((T, 4), dtype=np.float64)
    root_pos = np.zeros((T, 3), dtype=np.float64)
    rf_w = np.zeros((T, 3), dtype=np.float64)
    lf_w = np.zeros((T, 3), dtype=np.float64)

    R_list: list[np.ndarray] = []
    yaw = 0.0
    wz_prev = 0.0
    for t in range(T):
        g_b = frames[t, 0:3].astype(np.float64)
        g_b = g_b / max(float(np.linalg.norm(g_b)), 1e-8)
        pitch = math.asin(float(np.clip(g_b[0], -1.0, 1.0)))
        roll = math.atan2(float(-g_b[1]), float(-g_b[2]))
        R_rp = Rotation.from_euler("YX", [pitch, roll]).as_matrix()
        wz_cur = float((R_rp @ frames[t, 6:9].astype(np.float64))[2])
        if t > 0:
            yaw += 0.5 * (wz_prev + wz_cur) * STEP_DT
        wz_prev = wz_cur
        R = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
        R_list.append(R)
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        root_quat[t] = [w, x, y, z]

    pos = np.zeros(3, dtype=np.float64)
    v_prev = R_list[0] @ frames[0, 3:6].astype(np.float64)
    for t in range(1, T):
        v_cur = R_list[t] @ frames[t, 3:6].astype(np.float64)
        pos = pos + 0.5 * (v_prev + v_cur) * STEP_DT
        v_prev = v_cur
        root_pos[t] = pos.copy()

    for t in range(T):
        rf_w[t] = root_pos[t] + R_list[t] @ frames[t, 57:60].astype(np.float64)
        lf_w[t] = root_pos[t] + R_list[t] @ frames[t, 60:63].astype(np.float64)
    min_foot_z = float(np.percentile(np.minimum(rf_w[:, 2], lf_w[:, 2]), 1.0))
    root_pos[:, 2] -= min_foot_z
    rf_w[:, 2] -= min_foot_z
    lf_w[:, 2] -= min_foot_z
    return root_pos, root_quat, q, rf_w, lf_w


def _compute_world_foot_soles(
    rp: np.ndarray,
    rq: np.ndarray,
    jp: np.ndarray,
    model: mujoco.MjModel | None = None,
    qadr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact world foot sole positions via MuJoCo FK for raw trajectory files."""
    if model is None or qadr is None:
        model = build_x2_ultra_spec().compile()
        jids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in CANONICAL_JOINT_NAMES],
            dtype=np.int32,
        )
        qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int32)
    data = mujoco.MjData(model)
    sid_rf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_sole")
    sid_lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_sole")

    T = len(rp)
    rf_w = np.zeros((T, 3), dtype=np.float64)
    lf_w = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        data.qpos[0:3] = rp[t]
        data.qpos[3:7] = rq[t]
        data.qpos[qadr] = jp[t]
        mujoco.mj_kinematics(model, data)
        rf_w[t] = data.site_xpos[sid_rf]
        lf_w[t] = data.site_xpos[sid_lf]
    return rf_w, lf_w


def _infer_terrain_visuals(
    rf_w: np.ndarray, lf_w: np.ndarray, *, slope_deg_hint: float = 0.0
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, float]]]:
    """Infer either a fitted slope plane or stance foothold support blocks for non-flat clips."""
    flat_pos = np.array([0.0, 0.0, -0.002], dtype=np.float64)
    flat_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    stance_pts: list[np.ndarray] = []
    pads_raw: list[tuple[np.ndarray, float]] = []
    for foot_w in (rf_w, lf_w):
        if len(foot_w) < 6:
            continue
        vel = np.gradient(foot_w, STEP_DT, axis=0, edge_order=2)
        v_xy = np.linalg.norm(vel[:, :2], axis=-1)
        v_z = np.abs(vel[:, 2])
        is_st = (v_xy < 0.18) & (v_z < 0.09)
        t = 0
        while t < len(foot_w):
            if not is_st[t]:
                t += 1
                continue
            t_end = t
            while t_end < len(foot_w) and is_st[t_end]:
                t_end += 1
            if t_end - t >= 4:
                seg = foot_w[t:t_end]
                med = np.median(seg, axis=0)
                stance_pts.append(med)
                if med[2] > 0.060:
                    pads_raw.append((med[:2], float(med[2])))
            t = t_end

    if abs(slope_deg_hint) > 1e-3 and len(stance_pts) < 3:
        rot = Rotation.from_euler("y", -math.radians(slope_deg_hint)).as_quat()
        return (
            flat_pos,
            np.array([rot[3], rot[0], rot[1], rot[2]], dtype=np.float64),
            [],
        )

    if len(stance_pts) < 3:
        return flat_pos, flat_quat, []

    pts = np.asarray(stance_pts, dtype=np.float64)
    z_span = float(pts[:, 2].max() - pts[:, 2].min())
    if z_span < 0.065:
        return flat_pos, flat_quat, []

    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    pred_z = A @ coef
    rmse = float(np.sqrt(np.mean((pts[:, 2] - pred_z) ** 2)))
    slope_mag = math.hypot(a, b)
    if (
        rmse < 0.032
        and slope_mag > math.tan(math.radians(3.5))
        and slope_mag < math.tan(math.radians(30.0))
    ):
        n = np.array([-a, -b, 1.0], dtype=np.float64)
        n /= np.linalg.norm(n)
        x_ax = np.array([1.0, 0.0, a], dtype=np.float64)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(n, x_ax)
        y_ax /= np.linalg.norm(y_ax)
        R_pl = np.column_stack([x_ax, y_ax, n])
        q_xyzw = Rotation.from_matrix(R_pl).as_quat()
        return (
            np.array([0.0, 0.0, c - 0.003], dtype=np.float64),
            np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64),
            [],
        )

    merged: list[tuple[np.ndarray, float]] = []
    for xy, z_top in pads_raw:
        matched = False
        for idx, (m_xy, m_z) in enumerate(merged):
            if float(np.linalg.norm(xy - m_xy)) < 0.16 and abs(z_top - m_z) < 0.04:
                merged[idx] = (0.5 * (m_xy + xy), 0.5 * (m_z + z_top))
                matched = True
                break
        if not matched:
            merged.append((xy, z_top))
    return flat_pos, flat_quat, merged


def load_trajectory(
    npz_path: Path,
    *,
    fk_model: mujoco.MjModel | None = None,
    fk_qadr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str, str]:
    with np.load(npz_path, allow_pickle=True) as d:
        if "root_pos" in d and "root_quat_wxyz" in d and "joint_pos" in d:
            rp = np.asarray(d["root_pos"], dtype=np.float64)
            rq = np.asarray(d["root_quat_wxyz"], dtype=np.float64)
            jp = np.asarray(d["joint_pos"], dtype=np.float64)
            slope_deg = float(d["slope_deg"]) if "slope_deg" in d else 0.0
            src = str(d["source_file"]) if "source_file" in d else npz_path.stem
            rf_w, lf_w = _compute_world_foot_soles(rp, rq, jp, model=fk_model, qadr=fk_qadr)
            frames = np.asarray(d["frames"], dtype=np.float32) if "frames" in d else None
        else:
            key = "frames" if "frames" in d else d.files[0]
            frames = np.asarray(d[key], dtype=np.float32)
            slope_deg = float(d["slope_deg"]) if "slope_deg" in d else 0.0
            src = npz_path.stem
            rp, rq, jp, rf_w, lf_w = _reconstruct_from_amp_63(frames)

    dur = len(rp) * STEP_DT
    if frames is not None and frames.ndim == 2 and frames.shape[1] == 63:
        vx_mean = float(frames[:, 3].mean())
        dx_max = float(np.abs(frames[:, 60] - frames[:, 57]).max())
        dz_max = float(np.abs(frames[:, 62] - frames[:, 59]).max())
        pit_med = float(np.median(np.degrees(np.arcsin(np.clip(frames[:, 0], -1.0, 1.0)))))
        if abs(slope_deg) > 1.0:
            stats = f"{dur:.2f}s | slope={slope_deg:+.1f}deg | vx={vx_mean:+.2f} | pit={pit_med:+.1f}deg"
        else:
            stats = f"{dur:.2f}s | vx={vx_mean:+.2f} | dx={dx_max:.2f}m dz={dz_max:.2f}m | pit={pit_med:+.1f}deg"
    else:
        stats = f"{dur:.2f}s"
    return rp, rq, jp, rf_w, lf_w, slope_deg, src, stats


def build_reusable_vis_model(
    *,
    max_step_pads: int = _MAX_STEP_PADS,
    offwidth: int = 1280,
    offheight: int = 720,
) -> tuple[mujoco.MjModel, np.ndarray, int, list[int]]:
    """Build one reusable MuJoCo model with a movable ground plane and preallocated step pads."""
    spec = build_x2_ultra_spec()
    spec.visual.global_.offwidth = offwidth
    spec.visual.global_.offheight = offheight
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]

    spec.add_texture(
        name="grid_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.24, 0.27, 0.31],
        rgb2=[0.32, 0.36, 0.41],
        width=512,
        height=512,
    )
    spec.add_material(name="grid_mat", textures=["", "grid_tex"], texrepeat=[20, 20], reflectance=0.05)

    spec.worldbody.add_geom(
        name="vis_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[25.0, 25.0, 0.1],
        pos=[0.0, 0.0, -0.002],
        quat=[1.0, 0.0, 0.0, 0.0],
        material="grid_mat",
        contype=0,
        conaffinity=0,
    )

    for idx in range(max_step_pads):
        spec.worldbody.add_geom(
            name=f"vis_step_pad_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.17, 0.14, 0.01],
            pos=[0.0, 0.0, -10.0],
            rgba=[0.35, 0.55, 0.78, 0.0],
            contype=0,
            conaffinity=0,
        )

    model = spec.compile()
    jids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int32)
    ground_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vis_ground")
    pad_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"vis_step_pad_{idx}")
        for idx in range(max_step_pads)
    ]
    return model, qadr, ground_gid, pad_gids


def apply_terrain_guides_to_model(
    model: mujoco.MjModel,
    ground_gid: int,
    pad_gids: list[int],
    plane_pos: np.ndarray,
    plane_quat: np.ndarray,
    step_pads: list[tuple[np.ndarray, float]],
) -> None:
    """Update ground plane tilt and step support blocks in-place (< 0.1 ms, no recompile)."""
    model.geom_pos[ground_gid] = plane_pos
    model.geom_quat[ground_gid] = plane_quat
    for idx, gid in enumerate(pad_gids):
        if idx < len(step_pads):
            xy, z_top = step_pads[idx]
            h = max(float(z_top) - 0.002, 0.01)
            model.geom_size[gid] = [0.17, 0.14, 0.5 * h]
            model.geom_pos[gid] = [float(xy[0]), float(xy[1]), 0.5 * h]
            model.geom_rgba[gid] = [0.35, 0.55, 0.78, 0.55]
        else:
            model.geom_pos[gid] = [0.0, 0.0, -10.0]
            model.geom_rgba[gid] = [0.35, 0.55, 0.78, 0.0]


def _load_clip_item(
    item: ClipItem,
    *,
    terrain_guides: bool,
    fk_model: mujoco.MjModel | None = None,
    fk_qadr: np.ndarray | None = None,
) -> LoadedClip:
    rp, rq, jp, rf_w, lf_w, slope_deg, label, stats_str = load_trajectory(
        item.path, fk_model=fk_model, fk_qadr=fk_qadr
    )
    if terrain_guides:
        plane_pos, plane_quat, step_pads = _infer_terrain_visuals(
            rf_w, lf_w, slope_deg_hint=slope_deg
        )
    else:
        plane_pos = np.array([0.0, 0.0, -0.002], dtype=np.float64)
        plane_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        step_pads = []
    return LoadedClip(
        item=item,
        rp=rp,
        rq=rq,
        jp=jp,
        rf_w=rf_w,
        lf_w=lf_w,
        plane_pos=plane_pos,
        plane_quat=plane_quat,
        step_pads=step_pads,
        slope_deg=slope_deg,
        label=label,
        stats_str=stats_str,
    )


def discover_clips(
    target: Path,
    *,
    unique: bool = False,
    terrains: set[str] | None = None,
    name_filter: str | None = None,
) -> list[ClipItem]:
    """Discover single .npz, single terrain dir, or full 5-terrain AMP dataset with optional deduplication."""
    if target.is_file():
        mir = target.with_name(f"{target.stem}_mirror.npz")
        return [
            ClipItem(
                path=target,
                group=target.parent.name,
                clip_id=target.stem,
                mirror_path=mir if mir.exists() and not target.stem.endswith("_mirror") else None,
            )
        ]

    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")

    manifest_path = target / "manifest.json"
    items: list[ClipItem] = []

    # If pointing at a dataset root with manifest.json and --unique is set, preserve clean subset ordering
    if unique and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        subset_rank = {s: i for i, s in enumerate(_SUBSET_ORDER)}
        for rec in sorted(
            manifest.get("clips", []),
            key=lambda r: (subset_rank.get(r.get("subset", ""), 99), r.get("clip_id", "")),
        ):
            clip_id = str(rec["clip_id"])
            subset = str(rec.get("subset", "other"))
            rec_terrains = list(rec.get("terrains", []))
            if terrains is not None and not (terrains & set(rec_terrains) or subset in terrains):
                continue
            if name_filter and name_filter.lower() not in clip_id.lower() and name_filter.lower() not in subset.lower():
                continue
            # Pick first existing terrain path for this clip
            chosen: Path | None = None
            for tname in rec_terrains:
                if terrains is not None and tname not in terrains and subset not in terrains:
                    continue
                cand = target / tname / f"{clip_id}.npz"
                if cand.exists():
                    chosen = cand
                    break
            if chosen is None:
                continue
            mir = chosen.with_name(f"{clip_id}_mirror.npz")
            items.append(
                ClipItem(
                    path=chosen,
                    group=subset,
                    clip_id=clip_id,
                    mirror_path=mir if mir.exists() else None,
                )
            )
        if items:
            return items

    # General directory walk (supports single terrain dir or multi-terrain root without manifest)
    subdirs = sorted(p for p in target.iterdir() if p.is_dir())
    direct_npz = sorted(target.glob("*.npz"))
    seen_stems: set[str] = set()

    def _collect_from_dir(dpath: Path, group_name: str) -> None:
        for npz in sorted(dpath.glob("*.npz")):
            stem = npz.stem
            if unique and stem.endswith("_mirror"):
                continue
            if unique and stem in seen_stems:
                continue
            if name_filter and name_filter.lower() not in stem.lower() and name_filter.lower() not in group_name.lower():
                continue
            seen_stems.add(stem)
            mir = npz.with_name(f"{stem}_mirror.npz")
            items.append(
                ClipItem(
                    path=npz,
                    group=group_name,
                    clip_id=stem,
                    mirror_path=mir if mir.exists() and not stem.endswith("_mirror") else None,
                )
            )

    if direct_npz:
        _collect_from_dir(target, target.name)
    for sd in subdirs:
        if terrains is not None and sd.name not in terrains:
            continue
        _collect_from_dir(sd, sd.name)
    return items


def render_filmstrip(
    npz_path: Path,
    out_png: Path,
    *,
    num_frames: int = 8,
    width: int = 400,
    height: int = 340,
    azimuth: float = 120.0,
    elevation: float = -12.0,
    distance: float = 2.35,
    start_frac: float = 0.08,
    end_frac: float = 0.92,
    terrain_guides: bool = True,
) -> Path:
    model, qadr, ground_gid, pad_gids = build_reusable_vis_model(offwidth=max(width, 640), offheight=max(height, 480))
    clip = _load_clip_item(
        ClipItem(path=npz_path, group=npz_path.parent.name, clip_id=npz_path.stem),
        terrain_guides=terrain_guides,
        fk_model=model,
        fk_qadr=qadr,
    )
    apply_terrain_guides_to_model(model, ground_gid, pad_gids, clip.plane_pos, clip.plane_quat, clip.step_pads)
    data = mujoco.MjData(model)

    T = len(clip.rp)
    idxs = np.linspace(int(round(start_frac * (T - 1))), int(round(end_frac * (T - 1))), num_frames, dtype=int)
    cols = 4
    rows = int(math.ceil(num_frames / cols))
    canvas = Image.new("RGB", (cols * width, rows * height + 36), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        f"{npz_path.stem}  |  {clip.label}  |  {clip.stats_str}",
        fill=(235, 240, 248),
    )

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0] = True
    opt.geomgroup[1] = True
    opt.geomgroup[2] = True

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for k, f_idx in enumerate(idxs):
            data.qpos[0:3] = clip.rp[f_idx]
            data.qpos[3:7] = clip.rq[f_idx]
            data.qpos[qadr] = clip.jp[f_idx]
            mujoco.mj_forward(model, data)

            cam.lookat[:] = [clip.rp[f_idx, 0], clip.rp[f_idx, 1], clip.rp[f_idx, 2] - 0.08]
            renderer.update_scene(data, camera=cam, scene_option=opt)
            rgb = renderer.render().copy()

            tile = Image.fromarray(rgb)
            tdraw = ImageDraw.Draw(tile)
            tdraw.rectangle([(6, 6), (130, 26)], fill=(15, 18, 24))
            tdraw.text((12, 10), f"t={f_idx * STEP_DT:4.2f}s (f={f_idx})", fill=(240, 245, 255))

            r, c = divmod(k, cols)
            canvas.paste(tile, (c * width, 36 + r * height))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def render_mp4(
    npz_path: Path,
    out_mp4: Path,
    *,
    width: int = 800,
    height: int = 544,
    azimuth: float = 120.0,
    elevation: float = -12.0,
    distance: float = 2.45,
    terrain_guides: bool = True,
) -> Path:
    import imageio.v2 as imageio

    model, qadr, ground_gid, pad_gids = build_reusable_vis_model(offwidth=max(width, 800), offheight=max(height, 544))
    clip = _load_clip_item(
        ClipItem(path=npz_path, group=npz_path.parent.name, clip_id=npz_path.stem),
        terrain_guides=terrain_guides,
        fk_model=model,
        fk_qadr=qadr,
    )
    apply_terrain_guides_to_model(model, ground_gid, pad_gids, clip.plane_pos, clip.plane_quat, clip.step_pads)
    data = mujoco.MjData(model)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0] = True
    opt.geomgroup[1] = True
    opt.geomgroup[2] = True

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with imageio.get_writer(str(out_mp4), fps=50, codec="libx264", quality=7) as writer:
            for t in range(len(clip.rp)):
                data.qpos[0:3] = clip.rp[t]
                data.qpos[3:7] = clip.rq[t]
                data.qpos[qadr] = clip.jp[t]
                mujoco.mj_forward(model, data)
                cam.lookat[:] = [clip.rp[t, 0], clip.rp[t, 1], clip.rp[t, 2] - 0.08]
                renderer.update_scene(data, camera=cam, scene_option=opt)
                writer.append_data(renderer.render().copy())
    return out_mp4


def render_contact_sheets(
    items: list[ClipItem],
    out_dir: Path,
    *,
    frames_per_clip: int = 6,
    tile_w: int = 280,
    tile_h: int = 230,
    azimuth: float = 115.0,
    elevation: float = -12.0,
    distance: float = 2.40,
    terrain_guides: bool = True,
) -> list[Path]:
    """Render compact grouped contact-sheet PNGs (1 row per clip, 1 PNG per category/subset)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model, qadr, ground_gid, pad_gids = build_reusable_vis_model(offwidth=max(tile_w, 640), offheight=max(tile_h, 480))
    data = mujoco.MjData(model)

    # Group clips preserving discovery order
    groups: dict[str, list[ClipItem]] = {}
    for it in items:
        groups.setdefault(it.group, []).append(it)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0] = True
    opt.geomgroup[1] = True
    opt.geomgroup[2] = True

    row_header_h = 26
    top_banner_h = 38
    sheet_paths: list[Path] = []
    t0_all = time.perf_counter()

    with mujoco.Renderer(model, height=tile_h, width=tile_w) as renderer:
        for g_idx, (gname, g_items) in enumerate(groups.items(), start=1):
            n_rows = len(g_items)
            canvas_w = frames_per_clip * tile_w
            canvas_h = top_banner_h + n_rows * (row_header_h + tile_h)
            canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([(0, 0), (canvas_w, top_banner_h)], fill=(30, 35, 44))
            draw.text(
                (14, 11),
                f"[{g_idx:02d}/{len(groups):02d}] Category: {gname.upper()}  ({n_rows} clips)",
                fill=(242, 246, 255),
            )

            for r_idx, it in enumerate(g_items):
                clip = _load_clip_item(it, terrain_guides=terrain_guides, fk_model=model, fk_qadr=qadr)
                apply_terrain_guides_to_model(
                    model, ground_gid, pad_gids, clip.plane_pos, clip.plane_quat, clip.step_pads
                )
                y_row = top_banner_h + r_idx * (row_header_h + tile_h)
                draw.rectangle([(0, y_row), (canvas_w, y_row + row_header_h)], fill=(28, 31, 38))
                draw.text(
                    (12, y_row + 6),
                    f"#{r_idx + 1:02d}  {it.clip_id}   |   {clip.stats_str}",
                    fill=(220, 232, 248),
                )

                T = len(clip.rp)
                idxs = np.linspace(int(round(0.05 * (T - 1))), int(round(0.95 * (T - 1))), frames_per_clip, dtype=int)
                for c_idx, f_idx in enumerate(idxs):
                    data.qpos[0:3] = clip.rp[f_idx]
                    data.qpos[3:7] = clip.rq[f_idx]
                    data.qpos[qadr] = clip.jp[f_idx]
                    mujoco.mj_forward(model, data)

                    cam.lookat[:] = [clip.rp[f_idx, 0], clip.rp[f_idx, 1], clip.rp[f_idx, 2] - 0.08]
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    tile = Image.fromarray(renderer.render().copy())
                    tdraw = ImageDraw.Draw(tile)
                    tdraw.rectangle([(4, 4), (72, 20)], fill=(14, 17, 22))
                    tdraw.text((8, 6), f"t={f_idx * STEP_DT:4.2f}s", fill=(235, 240, 250))
                    canvas.paste(tile, (c_idx * tile_w, y_row + row_header_h))

            out_png = out_dir / f"{g_idx:02d}_{gname}.png"
            canvas.save(out_png)
            sheet_paths.append(out_png)
            print(f"Saved contact sheet: {out_png} ({n_rows} clips)", flush=True)

    print(f"Rendered {len(items)} clips into {len(sheet_paths)} contact sheets in {time.perf_counter() - t0_all:.1f}s")
    return sheet_paths


def render_showreel_mp4(
    items: list[ClipItem],
    out_mp4: Path,
    *,
    width: int = 800,
    height: int = 512,
    speed: float = 1.5,
    azimuth: float = 115.0,
    elevation: float = -12.0,
    distance: float = 2.45,
    terrain_guides: bool = True,
) -> Path:
    """Concatenate all selected clips into one continuous 50 Hz MP4 showreel with HUD banner."""
    import imageio.v2 as imageio

    banner_h = 32
    render_h = height - banner_h
    model, qadr, ground_gid, pad_gids = build_reusable_vis_model(offwidth=max(width, 800), offheight=max(render_h, 480))
    data = mujoco.MjData(model)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0] = True
    opt.geomgroup[1] = True
    opt.geomgroup[2] = True

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()
    step = max(0.25, float(speed))
    total_written = 0

    with mujoco.Renderer(model, height=render_h, width=width) as renderer:
        with imageio.get_writer(str(out_mp4), fps=50, codec="libx264", quality=7) as writer:
            for c_idx, it in enumerate(items, start=1):
                clip = _load_clip_item(it, terrain_guides=terrain_guides, fk_model=model, fk_qadr=qadr)
                apply_terrain_guides_to_model(
                    model, ground_gid, pad_gids, clip.plane_pos, clip.plane_quat, clip.step_pads
                )
                T = len(clip.rp)
                dur_s = T * STEP_DT
                f_positions = np.arange(0.0, float(T), step)
                for f_pos in f_positions:
                    t = min(int(round(f_pos)), T - 1)
                    data.qpos[0:3] = clip.rp[t]
                    data.qpos[3:7] = clip.rq[t]
                    data.qpos[qadr] = clip.jp[t]
                    mujoco.mj_forward(model, data)
                    cam.lookat[:] = [clip.rp[t, 0], clip.rp[t, 1], clip.rp[t, 2] - 0.08]
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    rgb = renderer.render().copy()

                    frame = Image.new("RGB", (width, height), (20, 24, 30))
                    fdraw = ImageDraw.Draw(frame)
                    fdraw.rectangle([(0, 0), (width, banner_h)], fill=(22, 27, 36))
                    fdraw.text(
                        (12, 9),
                        f"[{c_idx:02d}/{len(items):02d}] {it.group} / {it.clip_id}   |   "
                        f"t={t * STEP_DT:4.2f}s / {dur_s:4.2f}s ({step:.1f}x)   |   {clip.stats_str}",
                        fill=(240, 245, 255),
                    )
                    frame.paste(Image.fromarray(rgb), (0, banner_h))
                    writer.append_data(np.asarray(frame))
                    total_written += 1

                if c_idx % 10 == 0 or c_idx == len(items):
                    print(f"Showreel progress: {c_idx}/{len(items)} clips ({total_written} frames)", flush=True)

    print(
        f"Saved showreel MP4: {out_mp4} ({len(items)} clips, {total_written / 50.0:.1f}s @ 50Hz) "
        f"in {time.perf_counter() - t0_all:.1f}s"
    )
    return out_mp4


def play_interactive_playlist(
    items: list[ClipItem],
    *,
    speed: float = 1.0,
    azimuth: float = 115.0,
    terrain_guides: bool = True,
    auto_advance: bool = False,
) -> None:
    """Launch one interactive MuJoCo viewer window that browses an entire playlist with hotkeys."""
    import threading
    import mujoco.viewer

    model, qadr, ground_gid, pad_gids = build_reusable_vis_model()
    data = mujoco.MjData(model)

    state_lock = threading.Lock()
    state = {
        "idx": 0,
        "t": 0,
        "paused": False,
        "auto_advance": bool(auto_advance),
        "use_mirror": False,
        "speed": float(max(speed, 0.25)),
        "dirty": True,
        "reset_t": True,
        "epoch": 0,
    }
    cache: dict[tuple[int, bool], LoadedClip] = {}

    def _get_clip(idx: int, use_mirror: bool) -> LoadedClip:
        it = items[idx]
        if use_mirror and it.mirror_path is not None and it.mirror_path.exists():
            key = (idx, True)
            if key not in cache:
                mir_item = ClipItem(
                    path=it.mirror_path,
                    group=it.group,
                    clip_id=f"{it.clip_id}_mirror",
                    mirror_path=None,
                )
                cache[key] = _load_clip_item(mir_item, terrain_guides=terrain_guides, fk_model=model, fk_qadr=qadr)
            return cache[key]
        key = (idx, False)
        if key not in cache:
            cache[key] = _load_clip_item(it, terrain_guides=terrain_guides, fk_model=model, fk_qadr=qadr)
        return cache[key]

    def _on_key(keycode: int) -> None:
        with state_lock:
            # Next: N (78), . (46), Right Arrow (262)
            if keycode in (ord("N"), ord("."), 262):
                state["idx"] = (state["idx"] + 1) % len(items)
                state["t"] = 0
                state["reset_t"] = True
                state["dirty"] = True
                state["epoch"] += 1
            # Prev: P (80), , (44), Left Arrow (263)
            elif keycode in (ord("P"), ord(","), 263):
                state["idx"] = (state["idx"] - 1) % len(items)
                state["t"] = 0
                state["reset_t"] = True
                state["dirty"] = True
                state["epoch"] += 1
            # Replay: R (82)
            elif keycode == ord("R"):
                state["t"] = 0
                state["reset_t"] = True
                state["epoch"] += 1
            # Toggle auto-advance: A (65)
            elif keycode == ord("A"):
                state["auto_advance"] = not state["auto_advance"]
                print(f"[Viewer] auto_advance = {state['auto_advance']}", flush=True)
            # Toggle mirror: M (77)
            elif keycode == ord("M"):
                state["use_mirror"] = not state["use_mirror"]
                state["t"] = 0
                state["reset_t"] = True
                state["dirty"] = True
                state["epoch"] += 1
            # Pause: Space (32)
            elif keycode == 32:
                state["paused"] = not state["paused"]
                print(f"[Viewer] paused = {state['paused']}", flush=True)
            # Speed up / down: =/+ (61/334) and - (45/333)
            elif keycode in (61, 334):
                state["speed"] = min(4.0, round(state["speed"] + 0.25, 2))
                print(f"[Viewer] speed = {state['speed']:.2f}x", flush=True)
            elif keycode in (45, 333):
                state["speed"] = max(0.25, round(state["speed"] - 0.25, 2))
                print(f"[Viewer] speed = {state['speed']:.2f}x", flush=True)

    print(
        f"[MuJoCo Playlist Viewer] Loaded {len(items)} clips.\n"
        "  Hotkeys: [Right / N / .] Next | [Left / P / ,] Prev | [R] Replay | [M] Toggle Mirror | "
        "[A] Auto-Advance | [Space] Pause | [+/-] Speed",
        flush=True,
    )

    cur_clip = _get_clip(0, False)
    with mujoco.viewer.launch_passive(model, data, key_callback=_on_key) as viewer:
        viewer.cam.azimuth = azimuth
        viewer.cam.elevation = -12.0
        viewer.cam.distance = 2.5

        while viewer.is_running():
            t0 = time.perf_counter()
            with state_lock:
                need_load = state["dirty"]
                req_idx = state["idx"]
                req_mirror = state["use_mirror"]
                if state["reset_t"]:
                    state["t"] = 0
                    state["reset_t"] = False
                cur_epoch = state["epoch"]
                cur_speed = state["speed"]

            if need_load:
                loaded = _get_clip(req_idx, req_mirror)
                with state_lock:
                    # Only commit if user hasn't already pressed Next/Prev again during load
                    if state["epoch"] == cur_epoch:
                        cur_clip = loaded
                        state["t"] = 0
                        state["dirty"] = False
                        mir_tag = " [MIRROR]" if (req_mirror and items[req_idx].mirror_path) else ""
                        print(
                            f"[{req_idx + 1:02d}/{len(items):02d}] {cur_clip.item.group}/{cur_clip.item.clip_id}"
                            f"{mir_tag}  |  {cur_clip.stats_str}",
                            flush=True,
                        )
                    else:
                        continue
                with viewer.lock():
                    apply_terrain_guides_to_model(
                        model, ground_gid, pad_gids, cur_clip.plane_pos, cur_clip.plane_quat, cur_clip.step_pads
                    )

            with state_lock:
                if state["epoch"] != cur_epoch:
                    continue
                t_idx = min(state["t"], len(cur_clip.rp) - 1)

            with viewer.lock():
                data.qpos[0:3] = cur_clip.rp[t_idx]
                data.qpos[3:7] = cur_clip.rq[t_idx]
                data.qpos[qadr] = cur_clip.jp[t_idx]
                mujoco.mj_forward(model, data)
                viewer.cam.lookat[:] = [
                    cur_clip.rp[t_idx, 0],
                    cur_clip.rp[t_idx, 1],
                    cur_clip.rp[t_idx, 2] - 0.08,
                ]
            viewer.sync()

            with state_lock:
                # Never overwrite state["t"] if a hotkey switched/replayed clip during sync!
                if state["epoch"] == cur_epoch and not state["paused"]:
                    next_t = t_idx + 1
                    if next_t >= len(cur_clip.rp):
                        if state["auto_advance"] and len(items) > 1:
                            state["idx"] = (state["idx"] + 1) % len(items)
                            state["t"] = 0
                            state["reset_t"] = True
                            state["dirty"] = True
                            state["epoch"] += 1
                        else:
                            state["t"] = 0
                    else:
                        state["t"] = next_t

            dt_sleep = (STEP_DT / max(cur_speed, 0.1)) - (time.perf_counter() - t0)
            if dt_sleep > 0.0:
                time.sleep(dt_sleep)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize single AMP clips or browse an entire AMP dataset in native MuJoCo."
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to a .npz clip, a terrain directory, or a full 5-terrain AMP dataset directory.",
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Skip *_mirror.npz duplicates and deduplicate clips shared across terrains.",
    )
    parser.add_argument(
        "--terrain",
        type=str,
        default=None,
        help="Comma-separated terrain/subset filter (e.g. 'platform' or 'slope,gap').",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Substring filter on clip name or category (e.g. 'plat_' or 'cmu_74').",
    )
    parser.add_argument("--filmstrip", type=Path, default=None, help="Single-clip 8-frame PNG filmstrip output.")
    parser.add_argument("--mp4", type=Path, default=None, help="Single-clip 50 Hz MP4 output.")
    parser.add_argument(
        "--contact-sheets",
        type=Path,
        default=None,
        help="Batch headless output directory: render 1 grouped contact-sheet PNG per category (all clips).",
    )
    parser.add_argument(
        "--reel",
        type=Path,
        default=None,
        help="Batch headless output MP4: concatenate all selected clips into one 50 Hz showreel with HUD.",
    )
    parser.add_argument("--num-frames", type=int, default=8, help="Frames in single-clip filmstrip.")
    parser.add_argument("--frames-per-clip", type=int, default=6, help="Frames per clip row in contact sheets.")
    parser.add_argument("--azimuth", type=float, default=115.0, help="Camera azimuth (deg).")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (interactive & showreel).")
    parser.add_argument(
        "--auto-advance",
        action="store_true",
        help="In interactive playlist mode, automatically advance to the next clip at the end of each clip.",
    )
    parser.add_argument(
        "--no-terrain-guides",
        action="store_true",
        help="Disable auto-inferred slope plane / elevated foothold support blocks.",
    )
    args = parser.parse_args()

    terrains = (
        {t.strip().lower() for t in args.terrain.split(",") if t.strip()}
        if args.terrain
        else None
    )
    items = discover_clips(
        args.target,
        unique=args.unique,
        terrains=terrains,
        name_filter=args.filter,
    )
    if not items:
        raise SystemExit(f"No matching .npz clips found under {args.target}")

    guides = not args.no_terrain_guides
    did_headless = False

    if args.contact_sheets is not None:
        render_contact_sheets(
            items,
            args.contact_sheets,
            frames_per_clip=args.frames_per_clip,
            azimuth=args.azimuth,
            terrain_guides=guides,
        )
        did_headless = True

    if args.reel is not None:
        render_showreel_mp4(
            items,
            args.reel,
            speed=args.speed,
            azimuth=args.azimuth,
            terrain_guides=guides,
        )
        did_headless = True

    if args.filmstrip is not None:
        out = render_filmstrip(
            items[0].path,
            args.filmstrip,
            num_frames=args.num_frames,
            azimuth=args.azimuth,
            terrain_guides=guides,
        )
        print(f"Saved MuJoCo filmstrip: {out}")
        did_headless = True

    if args.mp4 is not None:
        out = render_mp4(items[0].path, args.mp4, azimuth=args.azimuth, terrain_guides=guides)
        print(f"Saved MuJoCo MP4: {out}")
        did_headless = True

    if not did_headless:
        play_interactive_playlist(
            items,
            speed=args.speed,
            azimuth=args.azimuth,
            terrain_guides=guides,
            auto_advance=args.auto_advance,
        )


if __name__ == "__main__":
    main()
