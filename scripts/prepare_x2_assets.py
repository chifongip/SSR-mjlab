"""Decimate AgiBot X2 Ultra visual STL meshes for Warp self-occlusion and verify camera mount."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import trimesh

from ssr_mjlab.robots.x2_ultra.config import (
    CAMERA_PRESETS,
    DEFAULT_CAMERA_PRESET,
    get_camera_mount,
)
from ssr_mjlab.robots.x2_ultra.model import (
    DECIMATED_MESH_DIR,
    build_x2_ultra_spec,
    get_occluder_mesh_manifest,
)

# Face budget per STL category so total active occluder triangles stay well below 15,000.
_TARGET_FACES_BY_KEY: tuple[tuple[str, int], ...] = (
    ("torso", 900),
    ("pelvis", 550),
    ("head", 400),
    ("waist", 350),
    ("hip_yaw", 500),
    ("hip_roll", 500),
    ("hip_pitch", 450),
    ("knee", 500),
    ("ankle_roll", 500),
    ("ankle_pitch", 350),
    ("shoulder", 300),
    ("elbow", 300),
    ("wrist", 250),
)


def _target_face_count(filename: str) -> int:
    low = filename.lower()
    for key, count in _TARGET_FACES_BY_KEY:
        if key in low:
            return count
    return 350


def decimate_preserve_outer_silhouette(
    mesh: trimesh.Trimesh, target_faces: int
) -> trimesh.Trimesh:
    """Cluster vertices on an adaptive voxel grid, picking outermost surface vertices."""
    if len(mesh.faces) <= target_faces:
        return mesh.copy()

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    centroid = 0.5 * (bmin + bmax)
    radial_dist = np.linalg.norm(verts - centroid, axis=1)

    # Sort vertices descending by radial distance so the first member of each cell is outermost.
    order = np.argsort(-radial_dist, kind="mergesort")
    verts_ord = verts[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    lo, hi = 5e-4, float(ext.max()) * 0.35
    best = mesh
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        q = np.floor((verts_ord - bmin) / mid).astype(np.int64)
        _, first_idx, inv_sorted = np.unique(
            q, axis=0, return_index=True, return_inverse=True
        )
        new_verts = verts_ord[first_idx]
        inv_orig = inv_sorted[inv_order]
        nf = inv_orig[faces]
        valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
        nf = nf[valid]
        if len(nf) == 0:
            hi = mid
            continue
        nf_sorted = np.sort(nf, axis=1)
        _, uidx = np.unique(nf_sorted, axis=0, return_index=True)
        nf = nf[uidx]
        best = trimesh.Trimesh(vertices=new_verts, faces=nf, process=False)
        if len(nf) > target_faces:
            lo = mid
        else:
            hi = mid
    return best


def prepare_decimated_meshes(output_dir: Path = DECIMATED_MESH_DIR) -> tuple[int, int]:
    """Decimate every occluder STL referenced by the 31-DoF X2 Ultra model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = get_occluder_mesh_manifest()

    unique_sources: dict[Path, Path] = {}
    for entries in manifest.values():
        for entry in entries:
            src = Path(entry["source_path"])
            dst = output_dir / src.name
            unique_sources[src] = dst

    total_orig = 0
    total_dec = 0
    for src, dst in sorted(unique_sources.items()):
        mesh = trimesh.load(src, force="mesh")
        target = _target_face_count(src.name)
        dec = decimate_preserve_outer_silhouette(mesh, target)
        dec.export(dst)
        total_orig += len(mesh.faces)
        total_dec += len(dec.faces)
        err_mm = (
            np.abs((dec.bounds[1] - dec.bounds[0]) - (mesh.bounds[1] - mesh.bounds[0]))
            .max()
            * 1000.0
        )
        print(
            f"[prepare_x2_assets] {src.name:30s}: "
            f"{len(mesh.faces):6d} -> {len(dec.faces):4d} faces (bbox_err={err_mm:.2f} mm)"
        )

    # Also compute total face instances across all links in the manifest
    instance_faces = 0
    for bname, entries in manifest.items():
        for entry in entries:
            dst = output_dir / Path(entry["source_path"]).name
            m = trimesh.load(dst, force="mesh")
            instance_faces += len(m.faces)
    print(
        f"[prepare_x2_assets] Unique decimated faces: {total_dec} "
        f"(from {total_orig}); total link-instance faces: {instance_faces}"
    )
    return total_dec, instance_faces


def render_camera_mount_check(
    out_png: Path, *, camera_preset: str = DEFAULT_CAMERA_PRESET
) -> None:
    """Render side/top diagnostic plot of X2 Ultra 31-DoF links, capsules, and camera frustum."""
    cam_mount = get_camera_mount(camera_preset)
    spec = build_x2_ultra_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    # Set HOME_KEYFRAME joint angles
    from ssr_mjlab.robots.x2_ultra.config import CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS

    data.qpos[0:3] = [0.0, 0.0, 0.68]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for name, val in zip(CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS, strict=True):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = model.jnt_qposadr[jid]
        data.qpos[qadr] = val
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, str(cam_mount["site_name"])
    )
    cam_pos = data.site_xpos[site_id]
    cam_mat = data.site_xmat[site_id].reshape(3, 3)

    manifest = get_occluder_mesh_manifest()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=150)

    # Plot decimated meshes projected onto XZ (side view) and XY (top view)
    for bname, entries in manifest.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        bpos = data.xpos[bid]
        bmat = data.xmat[bid].reshape(3, 3)
        for entry in entries:
            m = trimesh.load(entry["decimated_path"], force="mesh")
            verts = m.vertices * np.asarray(entry["scale"])
            qw, qx, qy, qz = entry["quat_wxyz"]
            # Local rotation inside body
            from scipy.spatial.transform import Rotation

            lrot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            v_body = verts @ lrot.T + np.asarray(entry["pos"])
            v_world = v_body @ bmat.T + bpos
            sample = v_world[:: max(1, len(v_world) // 120)]
            axes[0].scatter(sample[:, 0], sample[:, 2], s=1.5, alpha=0.35, c="#3b6ea5")
            axes[1].scatter(sample[:, 0], sample[:, 1], s=1.5, alpha=0.35, c="#3b6ea5")

    # Draw camera position & frustum rays
    hfov = np.deg2rad(float(cam_mount["nominal_hfov_deg"]) * 0.5)
    vfov = np.deg2rad(float(cam_mount["nominal_vfov_deg"]) * 0.5)
    is_head = cam_mount["preset"] == "head"
    ray_len = 2.0 if is_head else 1.6
    corners_local = [
        np.array([1.0, np.tan(hfov), np.tan(vfov)]),
        np.array([1.0, -np.tan(hfov), np.tan(vfov)]),
        np.array([1.0, np.tan(hfov), -np.tan(vfov)]),
        np.array([1.0, -np.tan(hfov), -np.tan(vfov)]),
        np.array([1.0, 0.0, 0.0]),
    ]
    for i, r_loc in enumerate(corners_local):
        r_w = cam_mat @ (r_loc / np.linalg.norm(r_loc))
        end = cam_pos + ray_len * r_w
        color = "#d62728" if i == 4 else "#ff7f0e"
        lw = 2.0 if i == 4 else 1.2
        axes[0].plot([cam_pos[0], end[0]], [cam_pos[2], end[2]], c=color, lw=lw)
        axes[1].plot([cam_pos[0], end[0]], [cam_pos[1], end[1]], c=color, lw=lw)

    for ax in axes:
        ax.plot([cam_pos[0]], [cam_pos[2] if ax is axes[0] else cam_pos[1]], "ro", ms=6)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    pitch_deg = float(cam_mount["pitch_down_deg"])
    cam_label = str(cam_mount["preset"]).capitalize()
    sensor_label = "Gemini 335" if is_head else "D435i"
    axes[0].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[0].set_title(f"Side View (XZ) — X2 Ultra + {pitch_deg:.1f} deg {cam_label} Camera")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Z (m)")
    axes[0].set_xlim(-0.5, 2.2 if is_head else 1.8)
    axes[0].set_ylim(-0.05, 1.45)

    axes[1].set_title(f"Top View (XY) — Center-Cropped {sensor_label} FoV")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Y (m)")
    axes[1].set_xlim(-0.5, 2.2 if is_head else 1.8)
    axes[1].set_ylim(-1.05 if is_head else -0.9, 1.05 if is_head else 0.9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[prepare_x2_assets] Saved camera mount diagnostic to {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare decimated AgiBot X2 Ultra assets.")
    parser.add_argument("--camera-check-png", type=Path, default=None)
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=DEFAULT_CAMERA_PRESET,
        help="Camera preset to plot when --camera-check-png is given.",
    )
    args = parser.parse_args()
    prepare_decimated_meshes()
    if args.camera_check_png is not None:
        render_camera_mount_check(args.camera_check_png, camera_preset=args.camera)


if __name__ == "__main__":
    main()
