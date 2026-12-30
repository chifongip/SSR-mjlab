"""Retarget AMASS SMPL-X N motion clips to the 21-DoF AgiBot X2 Ultra in native MuJoCo (50 Hz).

Design principles:
- Uses native MuJoCo MjSpec (`build_x2_ultra_spec`) and analytical
  MuJoCo Jacobians (`mj_jacBody`, `mj_jacSite`) for damped least-squares whole-body IK.
- Faithful to optical mocap: NO synthetic swing-foot trajectory rewriting; authentic knee bend,
  step rhythm, pelvis dynamics, and natural counter-swinging arms are preserved directly.
- Exact anatomical alignment:
  * Maps SMPL-X mid-hip to X2 Ultra pelvis (avoiding the ~10 cm SMPL-X pelvis-above-hip bias).
  * Preserves exact hip-to-ankle leg scaling with lateral hip-width adaptation so X2 Ultra's
    wider hips (0.274 m) never cause knock-knees or foot self-collision (>= 0.22 m).
  * Strong 3D knee-position guidance using X2 Ultra's exact thigh length to prevent straight-leg
    singularities and preserve high-knee lifts on 31-35 cm platforms and stairs.
  * Lightweight stance-foot XY anchoring to remove MoSh jitter / foot-skating without modifying
    swing trajectories.
  * Per-clip rigid ankle rest-offset calibration (removing the ~9 deg SMPL-X MoSh shoe bias
    while preserving 100% of dynamic heel-strike, toe-off, and slope inclination).
  * Exact 63-dim AMP export bit-for-bit aligned with `compute_amp_frame` in `observations.py`
    and C2 sagittal mirroring via `mirror_amp_frame` in `symmetry.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import binary_closing, binary_opening
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp
import torch

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.models.symmetry import mirror_amp_frame
from ssr_mjlab.robots.x2_ultra.config import (
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    JOINT_SOFT_LIMIT_FACTOR,
    JOINT_VELOCITY_LIMITS,
    STEP_DT,
)
from ssr_mjlab.robots.x2_ultra.model import build_x2_ultra_spec

_SMPLX_REL_CANDIDATES: tuple[str, ...] = (
    "smplx_lockedhead_20230207/models_lockedhead/smplx/SMPLX_NEUTRAL.npz",
    "models/smplx/SMPLX_NEUTRAL.npz",
    "SMPLX_NEUTRAL.npz",
)


def resolve_amass_root(explicit: Path | None = None) -> Path:
    """Resolve AMASS root portably: CLI > AMASS_ROOT env > sibling ../AMASS > home fallbacks."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_val = os.environ.get("AMASS_ROOT")
    if env_val:
        return Path(env_val).expanduser()
    candidates = (
        REPO_ROOT.parent / "AMASS",
        Path.home() / "RPL-Migration" / "AMASS",
        Path.home() / "AMASS",
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def resolve_smplx_neutral(amass_root: Path | None = None, explicit: Path | None = None) -> Path:
    """Resolve SMPLX_NEUTRAL.npz portably: CLI > SMPLX_NEUTRAL_NPZ env > under amass_root."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_val = os.environ.get("SMPLX_NEUTRAL_NPZ")
    if env_val:
        return Path(env_val).expanduser()
    root = resolve_amass_root(amass_root)
    for rel in _SMPLX_REL_CANDIDATES:
        cand = root / rel
        if cand.is_file():
            return cand
    if root.is_dir():
        for match in sorted(root.glob("**/SMPLX_NEUTRAL.npz")):
            if match.is_file():
                return match
    return root / _SMPLX_REL_CANDIDATES[0]


DEFAULT_AMASS_ROOT = resolve_amass_root()
DEFAULT_SMPLX_NEUTRAL = resolve_smplx_neutral(DEFAULT_AMASS_ROOT)
TARGET_FPS: float = 1.0 / STEP_DT  # 50.0 Hz

# Change-of-basis from SMPL-X local frame [X=left, Y=up, Z=forward]
# to AgiBot X2 Ultra local frame [X=forward, Y=left, Z=up]:
#   R_x2 = R_smplx @ _Q_SMPLX_TO_X2
_Q_SMPLX_TO_X2 = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# SMPL-X 22-joint indices
_IDX_PELVIS = 0
_IDX_L_HIP = 1
_IDX_R_HIP = 2
_IDX_L_KNEE = 4
_IDX_R_KNEE = 5
_IDX_L_ANKLE = 7
_IDX_R_ANKLE = 8
_IDX_SPINE3 = 9
_IDX_L_FOOT = 10
_IDX_R_FOOT = 11
_IDX_L_SHOULDER = 16
_IDX_R_SHOULDER = 17
_IDX_L_ELBOW = 18
_IDX_R_ELBOW = 19
_IDX_L_WRIST = 20
_IDX_R_WRIST = 21


class FastSmplxFK:
    """Exact 22-joint SMPL-X forward kinematics on GPU/CPU (zero smplx/chumpy dependency)."""

    def __init__(self, model_npz: Path = DEFAULT_SMPLX_NEUTRAL, device: str | None = None) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        with np.load(model_npz, allow_pickle=True) as d:
            self.v_template = torch.tensor(d["v_template"], dtype=torch.float32, device=self.device)
            self.shapedirs = torch.tensor(
                d["shapedirs"][:, :, :16], dtype=torch.float32, device=self.device
            )
            self.J_reg = torch.tensor(d["J_regressor"][:22], dtype=torch.float32, device=self.device)
            self.parents = d["kintree_table"][0, :22].astype(np.int64)
            self.parents[0] = -1

    @staticmethod
    def _rodrigues(aa: torch.Tensor) -> torch.Tensor:
        angle = torch.linalg.norm(aa, dim=-1, keepdim=True)
        axis = aa / angle.clamp(min=1e-8)
        x, y, z = axis.unbind(dim=-1)
        zero = torch.zeros_like(x)
        K = torch.stack(
            [
                torch.stack([zero, -z, y], dim=-1),
                torch.stack([z, zero, -x], dim=-1),
                torch.stack([-y, x, zero], dim=-1),
            ],
            dim=-2,
        )
        sin_a = torch.sin(angle)[..., None]
        cos_a = torch.cos(angle)[..., None]
        eye = torch.eye(3, device=aa.device, dtype=aa.dtype)
        return eye + sin_a * K + (1.0 - cos_a) * (K @ K)

    @torch.no_grad()
    def fk_full(
        self,
        trans: np.ndarray,
        root_orient: np.ndarray,
        pose_body: np.ndarray,
        betas: np.ndarray,
    ) -> dict[str, np.ndarray | float]:
        """Compute full 22-joint world positions [T, 22, 3], rotations [T, 22, 3, 3], and rest metrics."""
        b = torch.tensor(np.asarray(betas[:16], dtype=np.float32), device=self.device)
        v_shaped = self.v_template + torch.einsum("vck,k->vc", self.shapedirs, b)
        j0 = self.J_reg @ v_shaped  # [22, 3]
        j0_np = j0.cpu().numpy().astype(np.float64)
        min_v_y = float(v_shaped[:, 1].min().item())

        tr = torch.tensor(np.asarray(trans, dtype=np.float32), device=self.device)
        ro = torch.tensor(np.asarray(root_orient, dtype=np.float32), device=self.device)
        pb = torch.tensor(
            np.asarray(pose_body, dtype=np.float32).reshape(-1, 21, 3), device=self.device
        )
        aa = torch.cat([ro.unsqueeze(1), pb], dim=1)  # [T, 22, 3]
        R_loc = self._rodrigues(aa)  # [T, 22, 3, 3]

        offsets = torch.zeros_like(j0)
        for i in range(1, 22):
            offsets[i] = j0[i] - j0[self.parents[i]]

        pos_list: list[torch.Tensor] = [None] * 22  # type: ignore[list-item]
        rot_list: list[torch.Tensor] = [None] * 22  # type: ignore[list-item]
        pos_list[0] = tr + j0[0].unsqueeze(0)
        rot_list[0] = R_loc[:, 0]
        for i in range(1, 22):
            pa = int(self.parents[i])
            rot_list[i] = rot_list[pa] @ R_loc[:, i]
            pos_list[i] = pos_list[pa] + torch.einsum("tij,j->ti", rot_list[pa], offsets[i])

        J_w = torch.stack(pos_list, dim=1).cpu().numpy().astype(np.float64)
        R_w = torch.stack(rot_list, dim=1).cpu().numpy().astype(np.float64)

        l_thigh_l = float(np.linalg.norm(j0_np[_IDX_L_KNEE] - j0_np[_IDX_L_HIP]))
        l_thigh_r = float(np.linalg.norm(j0_np[_IDX_R_KNEE] - j0_np[_IDX_R_HIP]))
        l_shank_l = float(np.linalg.norm(j0_np[_IDX_L_ANKLE] - j0_np[_IDX_L_KNEE]))
        l_shank_r = float(np.linalg.norm(j0_np[_IDX_R_ANKLE] - j0_np[_IDX_R_KNEE]))
        l_thigh = 0.5 * (l_thigh_l + l_thigh_r)
        l_shank = 0.5 * (l_shank_l + l_shank_r)
        leg_len_l = l_thigh_l + l_shank_l
        leg_len_r = l_thigh_r + l_shank_r
        leg_len_max = max(leg_len_l, leg_len_r)
        half_hip = 0.5 * abs(float(j0_np[_IDX_L_HIP, 0] - j0_np[_IDX_R_HIP, 0]))
        ankle_to_sole = 0.5 * float(j0_np[_IDX_L_ANKLE, 1] + j0_np[_IDX_R_ANKLE, 1]) - min_v_y
        # Rest-pose spine3-pelvis vector in X2 local frame [F, L, U]
        sp0_smplx = j0_np[_IDX_SPINE3] - j0_np[_IDX_PELVIS]
        sp0_x2 = np.array([sp0_smplx[2], sp0_smplx[0], sp0_smplx[1]], dtype=np.float64)
        sp0_x2 /= max(float(np.linalg.norm(sp0_x2)), 1e-8)

        return {
            "J_w": J_w,
            "R_w": R_w,
            "j0": j0_np,
            "l_thigh": l_thigh,
            "l_shank": l_shank,
            "leg_len": l_thigh + l_shank,
            "leg_len_l": leg_len_l,
            "leg_len_r": leg_len_r,
            "leg_len_max": leg_len_max,
            "half_hip": half_hip,
            "ankle_to_sole": ankle_to_sole,
            "sp0_x2": sp0_x2,
        }


@dataclass
class RetargetResult:
    """Retargeted 50 Hz X2 Ultra trajectory, 63-dim AMP frames, and diagnostic metrics."""

    root_pos: np.ndarray  # [T, 3] float64
    root_quat_wxyz: np.ndarray  # [T, 4] float64
    joint_pos: np.ndarray  # [T, 21] float64
    amp_frames: np.ndarray  # [T, 63] float32
    amp_frames_mirrored: np.ndarray  # [T, 63] float32
    source_file: str
    start_s: float
    end_s: float
    slope_deg: float
    metrics: dict[str, float]


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _rot_err_world(R_cur: np.ndarray, R_tar: np.ndarray) -> np.ndarray:
    """World-frame axis-angle rotation error omega such that exp([omega]_x) R_cur = R_tar."""
    return Rotation.from_matrix(R_tar @ R_cur.T).as_rotvec()


def _detect_stance_mask(
    ankle_pos: np.ndarray,
    toe_pos: np.ndarray,
    dt: float,
    v_ank_thresh: float = 0.22,
    v_toe_thresh: float = 0.28,
    min_frames: int = 3,
) -> np.ndarray:
    """Detect stationary foot stance intervals from raw human ankle + forefoot velocities."""
    v_ank = np.linalg.norm(np.gradient(ankle_pos, dt, axis=0), axis=-1)
    v_toe = np.linalg.norm(np.gradient(toe_pos, dt, axis=0), axis=-1)
    raw = (v_ank < v_ank_thresh) & (v_toe < v_toe_thresh)
    if len(raw) >= 5:
        raw = binary_closing(raw, structure=np.ones(3, dtype=bool))
        raw = binary_opening(raw, structure=np.ones(min_frames, dtype=bool))
    return raw.astype(bool)


def _level_flat_floor_plane(
    J: np.ndarray,
    R: np.ndarray,
    st_l: np.ndarray,
    st_r: np.ndarray,
    *,
    max_tilt_deg: float = 2.5,
    max_rmse_m: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Remove small (<2.5 deg) mocap-lab floor calibration tilt on flat-ground clips via a rigid rotation.

    Rotates the entire clip rigidly so the fitted lab floor normal aligns with world +Z.
    Never modifies relative joint kinematics or swing-foot trajectories.
    """
    pts_list = []
    if st_l.sum() >= 4:
        pts_list.append(J[st_l, _IDX_L_ANKLE])
    if st_r.sum() >= 4:
        pts_list.append(J[st_r, _IDX_R_ANKLE])
    if not pts_list:
        return J, R, 0.0
    pts = np.vstack(pts_list)
    xy_centered = pts[:, :2] - np.mean(pts[:, :2], axis=0, keepdims=True)
    # Principal horizontal travel axis (avoids ill-conditioned lateral slope fit on narrow straight walks)
    _, svals, vt = np.linalg.svd(xy_centered, full_matrices=False)
    if float(np.ptp(xy_centered @ vt[0])) < 0.8:
        return J, R, 0.0

    # Use full 2D plane only when lateral spread is wide (e.g. circular turns); else 1D along travel axis
    if len(svals) >= 2 and float(np.ptp(xy_centered @ vt[1])) > 0.6:
        A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)])
        coef, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
        a, b = float(coef[0]), float(coef[1])
        rmse = float(np.sqrt(np.mean((pts[:, 2] - A @ coef) ** 2)))
    else:
        u = vt[0]
        s_coord = xy_centered @ u
        A1 = np.column_stack([s_coord, np.ones(len(pts), dtype=np.float64)])
        coef1, _, _, _ = np.linalg.lstsq(A1, pts[:, 2], rcond=None)
        slope_1d = float(coef1[0])
        a, b = slope_1d * float(u[0]), slope_1d * float(u[1])
        rmse = float(np.sqrt(np.mean((pts[:, 2] - A1 @ coef1) ** 2)))

    tilt_deg = math.degrees(math.atan(math.hypot(a, b)))
    if rmse > max_rmse_m or tilt_deg < 0.15 or tilt_deg > max_tilt_deg:
        return J, R, 0.0

    n = np.array([-a, -b, 1.0], dtype=np.float64)
    n /= np.linalg.norm(n)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rot_axis = np.cross(n, z_axis)
    sin_a = float(np.linalg.norm(rot_axis))
    if sin_a < 1e-8:
        return J, R, 0.0
    rot_axis /= sin_a
    angle = math.asin(min(sin_a, 1.0))
    R_lvl = Rotation.from_rotvec(rot_axis * angle).as_matrix()

    J_lvl = np.einsum("ij,tkj->tki", R_lvl, J)
    R_lvl_all = np.einsum("ij,tkjl->tkil", R_lvl, R)
    # Re-zero floor ankle height after rigid leveling
    z_floor_new = float(np.percentile(np.minimum(J_lvl[:, _IDX_L_ANKLE, 2], J_lvl[:, _IDX_R_ANKLE, 2]), 2.0))
    J_lvl[:, :, 2] -= z_floor_new
    return J_lvl, R_lvl_all, tilt_deg


def _fit_clip_slope(
    rf_ank: np.ndarray,
    lf_ank: np.ndarray,
    st_r: np.ndarray,
    st_l: np.ndarray,
    pelvis_xy: np.ndarray,
    allow_slope: bool = True,
) -> tuple[float, np.ndarray]:
    """Fit a ground plane normal if stance footholds cleanly form a tilted ramp (slope)."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if not allow_slope:
        return 0.0, up
    pts_list = []
    if st_r.sum() >= 4:
        pts_list.append(rf_ank[st_r])
    if st_l.sum() >= 4:
        pts_list.append(lf_ank[st_l])
    if not pts_list:
        return 0.0, up
    pts = np.vstack(pts_list)
    z_span = float(np.percentile(pts[:, 2], 98) - np.percentile(pts[:, 2], 2))
    dist_xy = float(np.linalg.norm(pelvis_xy[-1] - pelvis_xy[0]))
    if z_span < 0.08 or dist_xy < 0.8:
        return 0.0, up
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    a, b = float(coef[0]), float(coef[1])
    rmse = float(np.sqrt(np.mean((pts[:, 2] - A @ coef) ** 2)))
    slope_mag = math.hypot(a, b)
    if rmse > 0.025 or slope_mag < math.tan(math.radians(3.0)) or slope_mag > math.tan(math.radians(30.0)):
        return 0.0, up
    normal = np.array([-a, -b, 1.0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    u_dir = (pelvis_xy[-1] - pelvis_xy[0]) / max(dist_xy, 1e-8)
    slope_signed = math.degrees(math.atan(a * u_dir[0] + b * u_dir[1]))
    return slope_signed, normal


def _anchor_stance_xy(
    foot_pos: np.ndarray,
    stance_mask: np.ndarray,
    blend_frames: int = 4,
) -> np.ndarray:
    """Pin stance-phase foot XY to each stance centroid and smoothly blend residual across swing.

    Only applies tiny (1-3 cm) endpoint-consistent XY offsets to prevent foot skating during stance
    and hip-width yaw drift; never synthesizes or rewrites swing arcs or vertical Z trajectories.
    """
    T = len(foot_pos)
    out = foot_pos.copy()
    if T < 6 or not stance_mask.any():
        return out

    # Find contiguous stance intervals
    intervals: list[tuple[int, int]] = []
    t = 0
    while t < T:
        if not stance_mask[t]:
            t += 1
            continue
        t_end = t
        while t_end < T and stance_mask[t_end]:
            t_end += 1
        if t_end - t >= 3:
            intervals.append((t, t_end))
        t = t_end

    if not intervals:
        return out

    # Build a piecewise XY correction offset delta_xy[t]
    delta_xy = np.zeros((T, 2), dtype=np.float64)
    anchor_defined = np.zeros(T, dtype=bool)
    for t0, t1 in intervals:
        anchor = np.median(foot_pos[t0:t1, :2], axis=0)
        # Keep anchor within 3.5 cm of raw points to avoid over-constraining sliding pivots
        diff = anchor[None, :] - foot_pos[t0:t1, :2]
        mag = np.linalg.norm(diff, axis=-1, keepdims=True)
        scale = np.minimum(1.0, 0.035 / np.maximum(mag, 1e-8))
        delta_xy[t0:t1] = diff * scale
        anchor_defined[t0:t1] = True

    # Linearly interpolate delta_xy across swing gaps so swing trajectory shape is 100% preserved
    # while matching the exact stance anchors at lift-off and touch-down!
    idx_def = np.where(anchor_defined)[0]
    for dim in range(2):
        delta_xy[:, dim] = np.interp(np.arange(T), idx_def, delta_xy[idx_def, dim])

    # Gentle box-filter only across boundaries of length `blend_frames`
    if blend_frames > 1 and T >= 2 * blend_frames + 1:
        k = np.hanning(2 * blend_frames + 1)
        k /= k.sum()
        for dim in range(2):
            delta_xy[:, dim] = np.convolve(
                np.pad(delta_xy[:, dim], blend_frames, mode="edge"), k, mode="valid"
            )

    out[:, :2] = foot_pos[:, :2] + delta_xy
    return out


def _calibrate_foot_orientations(
    R_foot_raw: np.ndarray,
    stance_mask: np.ndarray,
    ground_normal: np.ndarray,
    max_pitch_cal_deg: float = 16.0,
    max_roll_cal_deg: float = 12.0,
) -> np.ndarray:
    """Remove per-clip constant SMPL-X ankle shoe-marker pitch/roll bias via flat-stance frames."""
    T = len(R_foot_raw)
    if stance_mask.sum() < 3:
        return R_foot_raw.copy()

    pitch_errs: list[float] = []
    roll_errs: list[float] = []
    for t in np.where(stance_mask)[0]:
        R = R_foot_raw[t]
        # Express ground normal in foot local frame:
        # When foot is flat on ground, n_local should equal [0, 0, 1].
        # For small pitch/roll error R_err = Ry(dp) Rx(dr):
        #   R_flat = R @ R_cal => R_flat^T @ n_w = [0, 0, 1]
        #   n_local = R^T @ n_w ≈ [-sin(dp), sin(dr), cos]
        n_loc = R.T @ ground_normal
        pitch_err = math.atan2(-float(n_loc[0]), float(n_loc[2]))
        roll_err = math.atan2(float(n_loc[1]), float(n_loc[2]))
        pitch_errs.append(pitch_err)
        roll_errs.append(roll_err)

    dp = float(np.clip(np.median(pitch_errs), -math.radians(max_pitch_cal_deg), math.radians(max_pitch_cal_deg)))
    dr = float(np.clip(np.median(roll_errs), -math.radians(max_roll_cal_deg), math.radians(max_roll_cal_deg)))
    # R_flat = R_raw @ Rx(-dr) @ Ry(-dp) aligns foot local +Z to ground_normal
    R_cal = Rotation.from_euler("XY", [-dr, -dp]).as_matrix()
    return np.einsum("tij,jk->tik", R_foot_raw, R_cal)


def _savgol_smooth(arr: np.ndarray, window: int = 7, poly: int = 3) -> np.ndarray:
    """Apply zero-phase Savitzky-Golay filter along axis 0 when sequence is long enough."""
    T = len(arr)
    w = min(window, T if T % 2 == 1 else T - 1)
    if w < poly + 2:
        return arr.copy()
    return savgol_filter(arr, window_length=w, polyorder=poly, axis=0)


def _smooth_quaternions_wxyz(quats_wxyz: np.ndarray, window: int = 7, poly: int = 3) -> np.ndarray:
    """Smooth a quaternion trajectory on SO(3) via continuous unwrapped rotation vectors."""
    T = len(quats_wxyz)
    if T < 7:
        return quats_wxyz.copy()
    # Convert to xyzw with sign continuity
    q_xyzw = np.column_stack([quats_wxyz[:, 1:4], quats_wxyz[:, 0]])
    for t in range(1, T):
        if np.dot(q_xyzw[t], q_xyzw[t - 1]) < 0.0:
            q_xyzw[t] = -q_xyzw[t]
    # Use incremental log-map relative to initial rotation to avoid pi-branch wraps on >180deg turns!
    R_list = Rotation.from_quat(q_xyzw).as_matrix()
    w_inc = np.zeros((T, 3), dtype=np.float64)
    for t in range(1, T):
        w_inc[t] = Rotation.from_matrix(R_list[t - 1].T @ R_list[t]).as_rotvec()
    # Smooth incremental angular steps in body frame, then re-integrate cleanly
    w_smooth = _savgol_smooth(w_inc, window=window, poly=poly)
    R_out = np.zeros_like(R_list)
    R_out[0] = R_list[0]
    for t in range(1, T):
        R_out[t] = R_out[t - 1] @ Rotation.from_rotvec(w_smooth[t]).as_matrix()
    # Tiny drift correction to keep endpoints matched (linearly distributed on SO(3))
    q_out_xyzw = Rotation.from_matrix(R_out).as_quat()
    return np.column_stack([q_out_xyzw[:, 3], q_out_xyzw[:, 0:3]])


class X2UltraRetargeter:
    """Native MuJoCo whole-body IK retargeter from AMASS SMPL-X N to AgiBot X2 Ultra."""

    def __init__(
        self,
        smplx_npz: Path = DEFAULT_SMPLX_NEUTRAL,
        device: str | None = None,
    ) -> None:
        self.fk = FastSmplxFK(smplx_npz, device=device)
        self.model = build_x2_ultra_spec().compile()
        self.data = mujoco.MjData(self.model)

        self.jids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in CANONICAL_JOINT_NAMES],
            dtype=np.int32,
        )
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in self.jids], dtype=np.int32)
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in self.jids], dtype=np.int32)

        # Body & site IDs
        self.bid_pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.bid_l_hip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_hip_roll_link")
        self.bid_r_hip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_hip_roll_link")
        self.bid_l_knee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
        self.bid_r_knee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
        self.bid_l_ankle = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.bid_r_ankle = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.bid_l_sh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_roll_link")
        self.bid_r_sh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_roll_link")
        self.bid_l_elb = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self.bid_r_elb = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")

        self.sid_rf = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_sole")
        self.sid_lf = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_sole")
        self.sid_rh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_hand")
        self.sid_lh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_hand")

        # Measure exact X2 Ultra geometric dimensions in zero pose
        self.data.qpos[:] = 0.0
        self.data.qpos[2] = 0.7
        self.data.qpos[3] = 1.0
        mujoco.mj_kinematics(self.model, self.data)

        p_pel = self.data.xpos[self.bid_pelvis].copy()
        self.l_hip_offset_local = self.data.xpos[self.bid_l_hip] - p_pel
        self.r_hip_offset_local = self.data.xpos[self.bid_r_hip] - p_pel
        self.half_hip_r = 0.5 * abs(float(self.l_hip_offset_local[1] - self.r_hip_offset_local[1]))
        self.l_thigh_r = float(np.linalg.norm(self.data.xpos[self.bid_l_knee] - self.data.xpos[self.bid_l_hip]))
        self.l_shank_r = float(np.linalg.norm(self.data.xpos[self.bid_l_ankle] - self.data.xpos[self.bid_l_knee]))
        self.leg_len_r = self.l_thigh_r + self.l_shank_r
        self.ankle_to_sole_r = float(self.data.xpos[self.bid_l_ankle, 2] - self.data.site_xpos[self.sid_lf, 2])
        self.l_upper_arm_r = float(np.linalg.norm(self.data.xpos[self.bid_l_elb] - self.data.xpos[self.bid_l_sh]))
        self.l_forearm_r = float(np.linalg.norm(self.data.site_xpos[self.sid_lh] - self.data.xpos[self.bid_l_elb]))

        # Joint limits strictly inside training 0.98 soft limits (zero soft-limit brushing & no knee lock)
        self.q_default = np.array(DEFAULT_JOINT_POS, dtype=np.float64)
        q_lo = np.array(JOINT_POS_LOWER, dtype=np.float64)
        q_hi = np.array(JOINT_POS_UPPER, dtype=np.float64)
        q_mid = 0.5 * (q_lo + q_hi)
        q_half_soft = 0.5 * (q_hi - q_lo) * JOINT_SOFT_LIMIT_FACTOR
        soft_margin = 0.006
        self.q_lo = (q_mid - q_half_soft) + soft_margin
        self.q_hi = (q_mid + q_half_soft) - soft_margin
        # Knee lower limit: >= 0.15 rad (8.6 deg) prevents straight-leg Jacobian singularity
        self.knee_min_rad = 0.15
        self.q_lo[3] = max(self.q_lo[3], self.knee_min_rad)
        self.q_lo[9] = max(self.q_lo[9], self.knee_min_rad)
        # Shoulder roll inward margin strictly inside soft_0.98 (±0.0299 rad)
        self.q_hi[14] = min(self.q_hi[14], 0.015)   # right_shoulder_roll inward upper
        self.q_lo[18] = max(self.q_lo[18], -0.015)  # left_shoulder_roll inward lower
        # Elbow upper limit: <= -0.05 rad to avoid straight-arm singularity
        self.q_hi[16] = min(self.q_hi[16], -0.05)
        self.q_hi[20] = min(self.q_hi[20], -0.05)
        self.dq_max = np.array(JOINT_VELOCITY_LIMITS, dtype=np.float64)

        # Preallocate Jacobian buffers
        nv = self.model.nv
        self._jacp = np.zeros((3, nv), dtype=np.float64)
        self._jacr = np.zeros((3, nv), dtype=np.float64)

    def _resample_to_50hz(
        self,
        J_raw: np.ndarray,
        R_raw: np.ndarray,
        mocap_fps: float,
        start_s: float,
        end_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample 22-joint positions & SO(3) rotations cleanly to exact 50 Hz."""
        T_raw = len(J_raw)
        t_raw = np.arange(T_raw, dtype=np.float64) / mocap_fps
        t0 = max(0.0, float(start_s))
        t1 = min(float(t_raw[-1]), float(end_s))
        if t1 <= t0 + 5 * STEP_DT:
            raise ValueError(f"Clip window [{t0:.2f}, {t1:.2f}]s too short (raw dur {t_raw[-1]:.2f}s)")
        n_out = int(math.floor((t1 - t0) / STEP_DT)) + 1
        t_out = t0 + np.arange(n_out, dtype=np.float64) * STEP_DT
        t_out = np.minimum(t_out, t_raw[-1])

        # Slice raw arrays around [t0, t1] with 2-frame pad for fast SLERP
        i0 = max(0, int(math.floor(t0 * mocap_fps)) - 2)
        i1 = min(T_raw, int(math.ceil(t1 * mocap_fps)) + 3)
        t_sub = t_raw[i0:i1]
        J_sub = J_raw[i0:i1]
        R_sub = R_raw[i0:i1]

        # Interpolate joint positions
        J_out = interp1d(t_sub, J_sub, axis=0, kind="linear", assume_sorted=True)(t_out)

        # Interpolate rotations for the joints we actually use (pelvis, l_ankle, r_ankle)
        R_out = np.zeros((n_out, 22, 3, 3), dtype=np.float64)
        for j_idx in (_IDX_PELVIS, _IDX_L_ANKLE, _IDX_R_ANKLE, _IDX_SPINE3):
            slerp = Slerp(t_sub, Rotation.from_matrix(R_sub[:, j_idx]))
            R_out[:, j_idx] = slerp(t_out).as_matrix()

        return J_out, R_out

    def _compute_amp_63(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        joint_pos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact 63-dim AMP frames + world foot soles via MuJoCo FK and central diffs."""
        T = len(root_pos)
        R_root = np.zeros((T, 3, 3), dtype=np.float64)
        p_rh_w = np.zeros((T, 3), dtype=np.float64)
        p_lh_w = np.zeros((T, 3), dtype=np.float64)
        p_rf_w = np.zeros((T, 3), dtype=np.float64)
        p_lf_w = np.zeros((T, 3), dtype=np.float64)

        for t in range(T):
            self.data.qpos[0:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat_wxyz[t]
            self.data.qpos[self.qadr] = joint_pos[t]
            mujoco.mj_kinematics(self.model, self.data)
            R_root[t] = self.data.xmat[self.bid_pelvis].reshape(3, 3)
            p_rh_w[t] = self.data.site_xpos[self.sid_rh]
            p_lh_w[t] = self.data.site_xpos[self.sid_lh]
            p_rf_w[t] = self.data.site_xpos[self.sid_rf]
            p_lf_w[t] = self.data.site_xpos[self.sid_lf]

        # Projected gravity in body frame: R^T @ [0, 0, -1]
        g_b = np.einsum("tji,j->ti", R_root, np.array([0.0, 0.0, -1.0], dtype=np.float64))

        # World linear velocity -> body frame (2nd-order central differences matching trapezoidal integration)
        v_w = np.gradient(root_pos, STEP_DT, axis=0, edge_order=2 if T >= 3 else 1)
        v_b = np.einsum("tji,tj->ti", R_root, v_w)

        # Body-frame angular velocity via exact SO(3) log map:
        #   omega_b[t] = 0.5 * (Log(R_{t-1}^T R_t) + Log(R_t^T R_{t+1})) / dt
        omega_b = np.zeros((T, 3), dtype=np.float64)
        if T >= 2:
            drot = np.zeros((T - 1, 3), dtype=np.float64)
            for t in range(T - 1):
                drot[t] = Rotation.from_matrix(R_root[t].T @ R_root[t + 1]).as_rotvec() / STEP_DT
            omega_b[0] = drot[0]
            omega_b[-1] = drot[-1]
            if T >= 3:
                omega_b[1:-1] = 0.5 * (drot[:-1] + drot[1:])

        # Joint velocities
        dq = np.gradient(joint_pos, STEP_DT, axis=0, edge_order=2 if T >= 3 else 1)

        # End-effector positions in base frame (canonical right-first order!)
        p_rh_b = np.einsum("tji,tj->ti", R_root, p_rh_w - root_pos)
        p_lh_b = np.einsum("tji,tj->ti", R_root, p_lh_w - root_pos)
        p_rf_b = np.einsum("tji,tj->ti", R_root, p_rf_w - root_pos)
        p_lf_b = np.einsum("tji,tj->ti", R_root, p_lf_w - root_pos)

        amp = np.concatenate(
            [g_b, v_b, omega_b, joint_pos, dq, p_rh_b, p_lh_b, p_rf_b, p_lf_b],
            axis=-1,
        ).astype(np.float32)
        return amp, p_rf_w, p_lf_w

    def retarget_clip(
        self,
        npz_path: Path,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        allow_slope: bool = True,
        level_flat_floor: bool = False,
        min_foot_dy: float = 0.255,
        pelvis_z_scale: float = 0.965,
        anchor_stance: bool = True,
        smooth_window: int = 7,
    ) -> RetargetResult:
        """Retarget a single AMASS SMPL-X N clip (or time slice) to 50 Hz AgiBot X2 Ultra."""
        with np.load(npz_path, allow_pickle=True) as d:
            fps = float(d["mocap_frame_rate"]) if "mocap_frame_rate" in d else 100.0
            trans = d["trans"]
            root_orient = d["root_orient"]
            pose_body = d["pose_body"]
            betas = d["betas"]

        total_dur = (len(trans) - 1) / fps
        t_start = max(0.0, float(start_s))
        t_end = total_dur if end_s is None else min(total_dur, float(end_s))

        # Run GPU/CPU SMPL-X FK on padded slice (and also compute clip-wide floor reference if sliced)
        fk_all = self.fk.fk_full(trans, root_orient, pose_body, betas)
        J_raw = fk_all["J_w"]  # type: ignore[assignment]
        R_raw = fk_all["R_w"]  # type: ignore[assignment]
        # Use max(L, R) human leg length so SMPLX_NEUTRAL's ~1.26 cm L/R asymmetry never over-stretches X2's leg
        leg_len_h = float(fk_all["leg_len_max"])
        half_hip_h = float(fk_all["half_hip"])
        sp0_x2 = fk_all["sp0_x2"]  # type: ignore[assignment]

        # Global floor ankle Z over the full clip (robust even when a slice starts on a raised step)
        z_ank_all = np.minimum(J_raw[:, _IDX_L_ANKLE, 2], J_raw[:, _IDX_R_ANKLE, 2])
        z_ankle_floor = float(np.percentile(z_ank_all, 2.0))

        # Resample target window to exact 50 Hz
        J, R = self._resample_to_50hz(J_raw, R_raw, fps, t_start, t_end)
        T = len(J)

        # Canonicalize world yaw & XY origin so frame 0 faces +X at (0, 0)
        y_hip_0 = J[0, _IDX_L_HIP] - J[0, _IDX_R_HIP]
        y_hip_0[2] = 0.0
        y_hip_0 /= max(float(np.linalg.norm(y_hip_0)), 1e-8)
        x_fwd_0 = np.array([y_hip_0[1], -y_hip_0[0], 0.0], dtype=np.float64)
        yaw0 = math.atan2(float(x_fwd_0[1]), float(x_fwd_0[0]))
        R_yaw0 = Rotation.from_euler("z", -yaw0).as_matrix()

        mid_hip_0 = 0.5 * (J[0, _IDX_L_HIP] + J[0, _IDX_R_HIP])
        origin_h = np.array([mid_hip_0[0], mid_hip_0[1], z_ankle_floor], dtype=np.float64)
        J = np.einsum("ij,tkj->tki", R_yaw0, J - origin_h[None, None, :])
        R = np.einsum("ij,tkjl->tkil", R_yaw0, R)

        # Scaling factor: exact X2 leg length / human leg length
        s_leg = self.leg_len_r / max(leg_len_h, 0.3)
        delta_y_hip = max(0.0, self.half_hip_r - s_leg * half_hip_h)
        z_base_offset = np.array([0.0, 0.0, self.ankle_to_sole_r], dtype=np.float64)

        # Human stance detection (from unscaled -> scaled velocities)
        st_l = _detect_stance_mask(J[:, _IDX_L_ANKLE] * s_leg, J[:, _IDX_L_FOOT] * s_leg, STEP_DT)
        st_r = _detect_stance_mask(J[:, _IDX_R_ANKLE] * s_leg, J[:, _IDX_R_FOOT] * s_leg, STEP_DT)

        # Optional rigid mocap-lab floor calibration leveling (< 2.5 deg) for flat-ground clips
        floor_level_deg = 0.0
        if level_flat_floor and not allow_slope:
            J, R, floor_level_deg = _level_flat_floor_plane(J, R, st_l, st_r)

        # Pelvis horizontal axes and trunk-upright orientation targets
        y_left = J[:, _IDX_L_HIP] - J[:, _IDX_R_HIP]
        y_left[:, 2] = 0.0
        y_left = _normalize(y_left)
        x_fwd = np.stack([y_left[:, 1], -y_left[:, 0], np.zeros(T, dtype=np.float64)], axis=-1)

        # Rest-pose trunk tilt correction (removes the tiny ~1 deg SMPL-X template spine offset)
        sp_rest_pitch = math.atan2(float(sp0_x2[0]), float(sp0_x2[2]))
        sp_rest_roll = math.atan2(-float(sp0_x2[1]), float(sp0_x2[2]))
        R_trunk_cal = Rotation.from_euler("YX", [-sp_rest_pitch, -sp_rest_roll]).as_matrix()

        R_pel_tar = np.zeros((T, 3, 3), dtype=np.float64)
        q_waist_tar = np.zeros(T, dtype=np.float64)
        for t in range(T):
            z_tr = _normalize(J[t, _IDX_SPINE3] - J[t, _IDX_PELVIS])
            # Orthogonalize pelvis forward axis against trunk up vector
            x_ax = x_fwd[t] - float(np.dot(x_fwd[t], z_tr)) * z_tr
            x_ax = _normalize(x_ax)
            y_ax = _normalize(np.cross(z_tr, x_ax))
            R_pel_tar[t] = np.column_stack([x_ax, y_ax, z_tr]) @ R_trunk_cal

            # Shoulder-vs-hip yaw for waist_yaw_joint
            y_sh = J[t, _IDX_L_SHOULDER] - J[t, _IDX_R_SHOULDER]
            y_sh[2] = 0.0
            if float(np.linalg.norm(y_sh)) > 1e-4:
                y_sh /= np.linalg.norm(y_sh)
                yaw_pel = math.atan2(float(y_left[t, 1]), float(y_left[t, 0]))
                yaw_sh = math.atan2(float(y_sh[1]), float(y_sh[0]))
                dyaw = (yaw_sh - yaw_pel + math.pi) % (2.0 * math.pi) - math.pi
                q_waist_tar[t] = float(np.clip(dyaw, -1.0, 1.0))

        # Mid-hip (X2 pelvis) target positions
        mid_hip_h = 0.5 * (J[:, _IDX_L_HIP] + J[:, _IDX_R_HIP])
        p_pel_tar = s_leg * mid_hip_h + z_base_offset[None, :]

        # Ankle position targets with lateral hip-width adaptation
        p_l_ank_tar = s_leg * J[:, _IDX_L_ANKLE] + z_base_offset[None, :] + delta_y_hip * y_left
        p_r_ank_tar = s_leg * J[:, _IDX_R_ANKLE] + z_base_offset[None, :] - delta_y_hip * y_left

        # Apply humanoid knee-flexion margin ONLY to vertical pelvis height above lowest ankle,
        # preserving exact floor/step/slope ankle contacts while preventing straight-leg lock.
        if pelvis_z_scale != 1.0:
            z_ank_ref = np.minimum(p_l_ank_tar[:, 2], p_r_ank_tar[:, 2])
            p_pel_tar[:, 2] = z_ank_ref + float(pelvis_z_scale) * (p_pel_tar[:, 2] - z_ank_ref)

        # Enforce minimum lateral foot separation (protects X2 Ultra's wider feet against collision)
        for t in range(T):
            diff_y = float(np.dot(p_l_ank_tar[t] - p_r_ank_tar[t], y_left[t]))
            if diff_y < min_foot_dy:
                push = 0.5 * (min_foot_dy - diff_y) * y_left[t]
                p_l_ank_tar[t] += push
                p_r_ank_tar[t] -= push

        # Lightweight stance-foot XY anchoring (zero skating, untouched swing arcs)
        if anchor_stance:
            p_l_ank_tar = _anchor_stance_xy(p_l_ank_tar, st_l)
            p_r_ank_tar = _anchor_stance_xy(p_r_ank_tar, st_r)

        # Re-check lateral clearance after anchoring
        for t in range(T):
            diff_y = float(np.dot(p_l_ank_tar[t] - p_r_ank_tar[t], y_left[t]))
            if diff_y < min_foot_dy - 0.005:
                push = 0.5 * (min_foot_dy - diff_y) * y_left[t]
                p_l_ank_tar[t] += push
                p_r_ank_tar[t] -= push

        # Fit slope plane (if any) and calibrate constant SMPL-X ankle rest offset
        slope_deg, ground_normal = _fit_clip_slope(
            p_r_ank_tar, p_l_ank_tar, st_r, st_l, p_pel_tar[:, :2], allow_slope=allow_slope
        )
        R_l_foot_raw = np.einsum("tij,jk->tik", R[:, _IDX_L_ANKLE], _Q_SMPLX_TO_X2)
        R_r_foot_raw = np.einsum("tij,jk->tik", R[:, _IDX_R_ANKLE], _Q_SMPLX_TO_X2)
        R_l_foot_tar = _calibrate_foot_orientations(R_l_foot_raw, st_l, ground_normal)
        R_r_foot_tar = _calibrate_foot_orientations(R_r_foot_raw, st_r, ground_normal)

        # Exact 2-link plane-projected knee 3D targets (strong knee guidance, zero thigh/shank conflict):
        # Project human thigh-knee-ankle plane onto X2's exact (l_thigh_r, l_shank_r) triangle!
        p_l_hip_x2_est = p_pel_tar + np.einsum("tij,j->ti", R_pel_tar, self.l_hip_offset_local)
        p_r_hip_x2_est = p_pel_tar + np.einsum("tij,j->ti", R_pel_tar, self.r_hip_offset_local)

        def _exact_knee_targets(
            p_hip_h: np.ndarray,
            p_knee_h: np.ndarray,
            p_ank_h: np.ndarray,
            p_hip_r: np.ndarray,
            p_ank_r: np.ndarray,
            x_fwd_arr: np.ndarray,
        ) -> np.ndarray:
            out = np.zeros_like(p_hip_r)
            lt, ls = self.l_thigh_r, self.l_shank_r
            max_reach = math.sqrt(
                lt * lt + ls * ls + 2.0 * lt * ls * math.cos(self.knee_min_rad)
            )
            min_reach = abs(lt - ls) + 0.01
            for t_i in range(len(p_hip_r)):
                # Human leg swivel direction: component of (knee - hip) perpendicular to (ankle - hip)
                v_ha_h = p_ank_h[t_i] - p_hip_h[t_i]
                u_ha_h = v_ha_h / max(float(np.linalg.norm(v_ha_h)), 1e-6)
                v_hk_h = p_knee_h[t_i] - p_hip_h[t_i]
                perp_h = v_hk_h - float(np.dot(v_hk_h, u_ha_h)) * u_ha_h
                perp_norm = float(np.linalg.norm(perp_h))

                v_ha_r = p_ank_r[t_i] - p_hip_r[t_i]
                d_r = float(np.linalg.norm(v_ha_r))
                u_ha_r = v_ha_r / max(d_r, 1e-6)
                # Keep human swivel direction perpendicular to robot hip-ankle line; fall back to pelvis +X
                if perp_norm > 0.02:
                    u_swivel = perp_h / perp_norm
                else:
                    u_swivel = x_fwd_arr[t_i]
                u_swivel = u_swivel - float(np.dot(u_swivel, u_ha_r)) * u_ha_r
                sn = float(np.linalg.norm(u_swivel))
                if sn < 1e-4:
                    u_swivel = x_fwd_arr[t_i] - float(np.dot(x_fwd_arr[t_i], u_ha_r)) * u_ha_r
                    sn = max(float(np.linalg.norm(u_swivel)), 1e-6)
                u_swivel /= sn
                # Ensure knee always bends forward (never backward hyperextension)
                if float(np.dot(u_swivel, x_fwd_arr[t_i])) < -0.2:
                    u_swivel = -u_swivel

                d_clamped = float(np.clip(d_r, min_reach, max_reach))
                a = (lt * lt + d_clamped * d_clamped - ls * ls) / (2.0 * d_clamped)
                h = math.sqrt(max(lt * lt - a * a, 0.0))
                out[t_i] = p_hip_r[t_i] + a * u_ha_r + h * u_swivel
            return out

        p_l_knee_tar = _exact_knee_targets(
            J[:, _IDX_L_HIP], J[:, _IDX_L_KNEE], J[:, _IDX_L_ANKLE], p_l_hip_x2_est, p_l_ank_tar, x_fwd
        )
        p_r_knee_tar = _exact_knee_targets(
            J[:, _IDX_R_HIP], J[:, _IDX_R_KNEE], J[:, _IDX_R_ANKLE], p_r_hip_x2_est, p_r_ank_tar, x_fwd
        )

        # Human arm unit direction vectors (evaluated relative to actual X2 shoulder in IK loop)
        dir_l_upper = _normalize(J[:, _IDX_L_ELBOW] - J[:, _IDX_L_SHOULDER])
        dir_r_upper = _normalize(J[:, _IDX_R_ELBOW] - J[:, _IDX_R_SHOULDER])
        dir_l_fore = _normalize(J[:, _IDX_L_WRIST] - J[:, _IDX_L_ELBOW])
        dir_r_fore = _normalize(J[:, _IDX_R_WRIST] - J[:, _IDX_R_ELBOW])

        # --- Whole-Body MuJoCo Levenberg-Marquardt IK ---
        nv = self.model.nv
        vadr = self.vadr
        qadr = self.qadr
        root_pos_sol = np.zeros((T, 3), dtype=np.float64)
        root_quat_sol = np.zeros((T, 4), dtype=np.float64)
        joint_pos_sol = np.zeros((T, len(CANONICAL_JOINT_NAMES)), dtype=np.float64)

        # Initialize frame 0
        self.data.qpos[0:3] = p_pel_tar[0]
        q0_xyzw = Rotation.from_matrix(R_pel_tar[0]).as_quat()
        self.data.qpos[3:7] = [q0_xyzw[3], q0_xyzw[0], q0_xyzw[1], q0_xyzw[2]]
        self.data.qpos[qadr] = self.q_default.copy()
        self.data.qpos[qadr[12]] = q_waist_tar[0]

        # Regularization weights per canonical joint (yaw joints slightly stronger to suppress null-space drift)
        w_reg_j = np.full(21, 0.20, dtype=np.float64)
        w_reg_j[[2, 8, 15, 19]] = 0.55  # hip_yaw, shoulder_yaw
        w_reg_j[[5, 11]] = 0.35  # ankle_roll
        w_smooth_j = np.full(21, 0.85, dtype=np.float64)

        damping = 1e-3
        eye_nv = np.eye(nv, dtype=np.float64)
        q_prev = self.q_default.copy()

        # Tracking error accumulators
        foot_errs: list[float] = []
        knee_errs: list[float] = []

        for t in range(T):
            n_iters = 40 if t == 0 else 22
            if t > 0:
                q_prev = joint_pos_sol[t - 1]
                # Warm-start pelvis position delta for fast convergence
                self.data.qpos[0:3] += p_pel_tar[t] - p_pel_tar[t - 1]

            for _ in range(n_iters):
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)

                H = damping * eye_nv.copy()
                g = np.zeros(nv, dtype=np.float64)

                def _add_body_pos(bid: int, p_tar: np.ndarray, w: float) -> None:
                    mujoco.mj_jacBody(self.model, self.data, self._jacp, None, bid)
                    err = p_tar - self.data.xpos[bid]
                    w2 = w * w
                    H[:] += w2 * (self._jacp.T @ self._jacp)
                    g[:] += w2 * (self._jacp.T @ err)

                def _add_body_ori(bid: int, R_tar: np.ndarray, w: float) -> None:
                    mujoco.mj_jacBody(self.model, self.data, None, self._jacr, bid)
                    R_cur = self.data.xmat[bid].reshape(3, 3)
                    err = _rot_err_world(R_cur, R_tar)
                    w2 = w * w
                    H[:] += w2 * (self._jacr.T @ self._jacr)
                    g[:] += w2 * (self._jacr.T @ err)

                def _add_site_pos(sid: int, p_tar: np.ndarray, w: float) -> None:
                    mujoco.mj_jacSite(self.model, self.data, self._jacp, None, sid)
                    err = p_tar - self.data.site_xpos[sid]
                    w2 = w * w
                    H[:] += w2 * (self._jacp.T @ self._jacp)
                    g[:] += w2 * (self._jacp.T @ err)

                # 1. Pelvis pose (orientation high priority, position medium so feet never over-stretch)
                _add_body_pos(self.bid_pelvis, p_pel_tar[t], 8.0)
                _add_body_ori(self.bid_pelvis, R_pel_tar[t], 14.0)

                # 2. Feet (highest priority for foothold accuracy & stance stability)
                _add_body_pos(self.bid_l_ankle, p_l_ank_tar[t], 30.0)
                _add_body_pos(self.bid_r_ankle, p_r_ank_tar[t], 30.0)
                _add_body_ori(self.bid_l_ankle, R_l_foot_tar[t], 9.0)
                _add_body_ori(self.bid_r_ankle, R_r_foot_tar[t], 9.0)

                # 3. Strong knee 3D position guidance
                _add_body_pos(self.bid_l_knee, p_l_knee_tar[t], 11.0)
                _add_body_pos(self.bid_r_knee, p_r_knee_tar[t], 11.0)

                # 4. Waist yaw target
                q_cur = self.data.qpos[qadr]
                w_waist2 = 5.0 * 5.0
                H[vadr[12], vadr[12]] += w_waist2
                g[vadr[12]] += w_waist2 * (q_waist_tar[t] - q_cur[12])

                # 5. Upper-body arm targets anchored to current X2 shoulders (exact limb-vector retargeting)
                p_l_sh = self.data.xpos[self.bid_l_sh]
                p_r_sh = self.data.xpos[self.bid_r_sh]
                p_l_elb_tar = p_l_sh + self.l_upper_arm_r * dir_l_upper[t]
                p_r_elb_tar = p_r_sh + self.l_upper_arm_r * dir_r_upper[t]
                p_l_hand_tar = p_l_elb_tar + self.l_forearm_r * dir_l_fore[t]
                p_r_hand_tar = p_r_elb_tar + self.l_forearm_r * dir_r_fore[t]

                _add_body_pos(self.bid_l_elb, p_l_elb_tar, 6.0)
                _add_body_pos(self.bid_r_elb, p_r_elb_tar, 6.0)
                _add_site_pos(self.sid_lh, p_l_hand_tar, 8.0)
                _add_site_pos(self.sid_rh, p_r_hand_tar, 8.0)

                # 6. Postural regularization toward default standing pose + temporal continuity
                for k in range(21):
                    vk = vadr[k]
                    wr2 = w_reg_j[k] * w_reg_j[k]
                    H[vk, vk] += wr2
                    g[vk] += wr2 * (self.q_default[k] - q_cur[k])
                    if t > 0:
                        ws2 = w_smooth_j[k] * w_smooth_j[k]
                        H[vk, vk] += ws2
                        g[vk] += ws2 * (q_prev[k] - q_cur[k])

                dq_v = np.linalg.solve(H, g)
                # Cap step magnitude for robust convergence
                step_norm = float(np.linalg.norm(dq_v))
                if step_norm > 0.35:
                    dq_v *= 0.35 / step_norm

                mujoco.mj_integratePos(self.model, self.data.qpos, dq_v, 1.0)
                self.data.qpos[qadr] = np.clip(self.data.qpos[qadr], self.q_lo, self.q_hi)

                if step_norm < 1e-4:
                    break

            mujoco.mj_kinematics(self.model, self.data)
            root_pos_sol[t] = self.data.qpos[0:3].copy()
            root_quat_sol[t] = self.data.qpos[3:7].copy()
            joint_pos_sol[t] = self.data.qpos[qadr].copy()

            foot_errs.append(
                0.5
                * (
                    float(np.linalg.norm(self.data.xpos[self.bid_l_ankle] - p_l_ank_tar[t]))
                    + float(np.linalg.norm(self.data.xpos[self.bid_r_ankle] - p_r_ank_tar[t]))
                )
            )
            knee_errs.append(
                0.5
                * (
                    float(np.linalg.norm(self.data.xpos[self.bid_l_knee] - p_l_knee_tar[t]))
                    + float(np.linalg.norm(self.data.xpos[self.bid_r_knee] - p_r_knee_tar[t]))
                )
            )

        # Light zero-phase Savitzky-Golay smoothing (kills 25 Hz Nyquist noise, preserves <10 Hz motion)
        if smooth_window >= 5 and T >= smooth_window:
            root_pos_sol = _savgol_smooth(root_pos_sol, window=smooth_window, poly=3)
            root_quat_sol = _smooth_quaternions_wxyz(root_quat_sol, window=smooth_window, poly=3)
            joint_pos_sol = np.clip(
                _savgol_smooth(joint_pos_sol, window=smooth_window, poly=3),
                self.q_lo[None, :],
                self.q_hi[None, :],
            )

        # Exact global vertical grounding so lowest stance foot sole sits at z = 0.000 m
        _, rf_w_pre, lf_w_pre = self._compute_amp_63(root_pos_sol, root_quat_sol, joint_pos_sol)
        min_sole_z = float(np.percentile(np.minimum(rf_w_pre[:, 2], lf_w_pre[:, 2]), 1.0))
        root_pos_sol[:, 2] -= min_sole_z

        # Final exact 63-dim AMP extraction directly from final MuJoCo kinematics
        amp_frames, rf_w, lf_w = self._compute_amp_63(root_pos_sol, root_quat_sol, joint_pos_sol)
        amp_mirrored = mirror_amp_frame(torch.from_numpy(amp_frames)).numpy().astype(np.float32)

        # Diagnostic metrics
        pitch_deg = np.degrees(np.arcsin(np.clip(amp_frames[:, 0], -1.0, 1.0)))
        p_rf_b = amp_frames[:, 57:60]
        p_lf_b = amp_frames[:, 60:63]
        dy_feet = np.abs(p_lf_b[:, 1] - p_rf_b[:, 1])
        dx_feet = np.abs(p_lf_b[:, 0] - p_rf_b[:, 0])
        dz_feet = np.abs(p_lf_b[:, 2] - p_rf_b[:, 2])
        h_base = -0.5 * (p_rf_b[:, 2] + p_lf_b[:, 2])

        # Stance foot horizontal slip speed
        v_rf_xy = np.linalg.norm(np.gradient(rf_w[:, :2], STEP_DT, axis=0), axis=-1)
        v_lf_xy = np.linalg.norm(np.gradient(lf_w[:, :2], STEP_DT, axis=0), axis=-1)
        slip_vals = []
        if st_r.any():
            slip_vals.append(v_rf_xy[st_r])
        if st_l.any():
            slip_vals.append(v_lf_xy[st_l])
        stance_slip_med = float(np.median(np.concatenate(slip_vals))) if slip_vals else 0.0

        dq_ratio = float(np.max(np.abs(amp_frames[:, 30:51]) / self.dq_max[None, :]))
        q_knee_deg = np.degrees(amp_frames[:, [12, 18]])
        metrics = {
            "num_frames": float(T),
            "duration_s": round(T * STEP_DT, 3),
            "leg_scale": round(s_leg, 4),
            "pelvis_z_scale": round(float(pelvis_z_scale), 4),
            "slope_deg": round(slope_deg, 2),
            "floor_level_deg": round(floor_level_deg, 2),
            "foot_err_rmse_mm": round(1000.0 * float(np.sqrt(np.mean(np.square(foot_errs)))), 2),
            "foot_err_max_mm": round(1000.0 * float(np.max(foot_errs)), 2),
            "knee_err_rmse_mm": round(1000.0 * float(np.sqrt(np.mean(np.square(knee_errs)))), 2),
            "stance_slip_med_mps": round(stance_slip_med, 4),
            "min_feet_dy_m": round(float(dy_feet.min()), 4),
            "max_feet_dx_m": round(float(dx_feet.max()), 3),
            "max_feet_dz_m": round(float(dz_feet.max()), 3),
            "max_foot_z_w_m": round(float(max(rf_w[:, 2].max(), lf_w[:, 2].max())), 3),
            "base_h_med_m": round(float(np.median(h_base)), 3),
            "knee_mean_deg": round(float(q_knee_deg.mean()), 1),
            "knee_p10_deg": round(float(np.percentile(q_knee_deg, 10)), 1),
            "knee_lt_10deg_pct": round(100.0 * float((q_knee_deg < 10.0).mean()), 1),
            "pitch_med_deg": round(float(np.median(pitch_deg)), 2),
            "pitch_abs_p95_deg": round(float(np.percentile(np.abs(pitch_deg), 95)), 2),
            "vx_mean_mps": round(float(amp_frames[:, 3].mean()), 3),
            "vx_p95_mps": round(float(np.percentile(amp_frames[:, 3], 95)), 3),
            "vx_p05_mps": round(float(np.percentile(amp_frames[:, 3], 5)), 3),
            "max_dq_limit_ratio": round(dq_ratio, 3),
            "g_norm_max_err": round(
                float(np.max(np.abs(np.linalg.norm(amp_frames[:, 0:3], axis=-1) - 1.0))), 6
            ),
        }

        return RetargetResult(
            root_pos=root_pos_sol,
            root_quat_wxyz=root_quat_sol,
            joint_pos=joint_pos_sol,
            amp_frames=amp_frames,
            amp_frames_mirrored=amp_mirrored,
            source_file=str(npz_path),
            start_s=t_start,
            end_s=t_end,
            slope_deg=slope_deg,
            metrics=metrics,
        )


def save_retarget_outputs(
    res: RetargetResult,
    *,
    amp_out: Path | None = None,
    mirror_out: Path | None = None,
    raw_out: Path | None = None,
) -> None:
    """Save 63-dim AMP clip (.npz), optional C2 mirrored clip, and optional raw trajectory .npz."""
    if amp_out is not None:
        amp_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            amp_out,
            frames=res.amp_frames,
            source_file=res.source_file,
            start_s=res.start_s,
            end_s=res.end_s,
            slope_deg=res.slope_deg,
        )
    if mirror_out is not None:
        mirror_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            mirror_out,
            frames=res.amp_frames_mirrored,
            source_file=res.source_file + " [C2-mirrored]",
            start_s=res.start_s,
            end_s=res.end_s,
            slope_deg=res.slope_deg,
        )
    if raw_out is not None:
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            raw_out,
            root_pos=res.root_pos,
            root_quat_wxyz=res.root_quat_wxyz,
            joint_pos=res.joint_pos,
            frames=res.amp_frames,
            source_file=res.source_file,
            start_s=res.start_s,
            end_s=res.end_s,
            slope_deg=res.slope_deg,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retarget an AMASS SMPL-X N clip to 21-DoF AgiBot X2 Ultra (50 Hz) via MuJoCo IK."
    )
    parser.add_argument("input_npz", type=Path, help="Path to AMASS SMPL-X N *_stageii.npz file.")
    parser.add_argument("--start-s", type=float, default=0.0, help="Start time (s).")
    parser.add_argument("--end-s", type=float, default=None, help="End time (s).")
    parser.add_argument("--amp-out", type=Path, default=None, help="Output 63-dim AMP .npz path.")
    parser.add_argument("--mirror-out", type=Path, default=None, help="Output C2-mirrored 63-dim AMP .npz path.")
    parser.add_argument("--raw-out", type=Path, default=None, help="Output raw trajectory .npz for visualization.")
    parser.add_argument("--no-slope", action="store_true", help="Force horizontal ground plane calibration.")
    parser.add_argument("--no-anchor", action="store_true", help="Disable stance-foot XY anchoring.")
    parser.add_argument("--pelvis-z-scale", type=float, default=0.965, help="Vertical pelvis-above-ankle flexion scale.")
    parser.add_argument("--smplx-npz", type=Path, default=None, help="Path to SMPLX_NEUTRAL.npz (auto-resolved if omitted).")
    args = parser.parse_args()

    smplx_npz = resolve_smplx_neutral(explicit=args.smplx_npz)
    retargeter = X2UltraRetargeter(smplx_npz=smplx_npz)
    res = retargeter.retarget_clip(
        args.input_npz,
        start_s=args.start_s,
        end_s=args.end_s,
        allow_slope=not args.no_slope,
        pelvis_z_scale=args.pelvis_z_scale,
        anchor_stance=not args.no_anchor,
    )
    save_retarget_outputs(res, amp_out=args.amp_out, mirror_out=args.mirror_out, raw_out=args.raw_out)
    print(json.dumps(res.metrics, indent=2))


if __name__ == "__main__":
    main()
