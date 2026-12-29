"""Audit and validate a 5-terrain SSR AMP dataset directory (<dir>/{slope,stairs,discrete,gap,platform}/*.npz)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from ssr_mjlab.models.amp import MotionClipDataset, TerrainMultiDiscriminatorAMP
from ssr_mjlab.robots.x2_ultra.config import (
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    JOINT_VELOCITY_LIMITS,
    STEP_DT,
)
from ssr_mjlab.terrains.config import TERRAIN_TYPES


def audit_dataset(dataset_dir: Path) -> tuple[bool, dict[str, object]]:
    q_lo = np.array(JOINT_POS_LOWER, dtype=np.float32)
    q_hi = np.array(JOINT_POS_UPPER, dtype=np.float32)
    dq_max = np.array(JOINT_VELOCITY_LIMITS, dtype=np.float32)

    errors: list[str] = []
    warnings: list[str] = []
    terrain_stats: dict[str, dict[str, object]] = {}

    for tname in TERRAIN_TYPES:
        tdir = dataset_dir / tname
        if not tdir.is_dir():
            errors.append(f"Missing terrain directory: {tdir}")
            continue
        npz_files = sorted(tdir.glob("*.npz"))
        if not npz_files:
            errors.append(f"No .npz clips in {tdir}")
            continue

        arrs: list[np.ndarray] = []
        n_windows = 0
        pos_viols = 0
        pos_total = 0
        max_vel_ratio = 0.0
        min_dy = float("inf")
        max_g_norm_err = 0.0
        max_clip_pitch_med = 0.0
        max_clip_dz_ft = 0.0
        max_clip_dx_ft = 0.0
        min_clip_h_med = float("inf")

        for p in npz_files:
            with np.load(p) as data:
                if not data.files:
                    errors.append(f"Empty npz file: {p}")
                    continue
                key = "frames" if "frames" in data else data.files[0]
                arr = np.asarray(data[key], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 63:
                errors.append(f"Invalid shape {arr.shape} in {p} (expected (T, 63))")
                continue
            if len(arr) < 5:
                errors.append(f"Too few frames ({len(arr)} < 5) in {p}")
                continue
            if not np.isfinite(arr).all():
                errors.append(f"Non-finite values in {p}")
                continue

            arrs.append(arr)
            n_windows += len(arr) - 4

            g_norm_err = float(np.max(np.abs(np.linalg.norm(arr[:, 0:3], axis=-1) - 1.0)))
            max_g_norm_err = max(max_g_norm_err, g_norm_err)

            pitch_deg = np.degrees(np.arcsin(np.clip(arr[:, 0], -1.0, 1.0)))
            clip_pitch_med = float(abs(np.median(pitch_deg)))
            max_clip_pitch_med = max(max_clip_pitch_med, clip_pitch_med)
            if clip_pitch_med > 14.0:
                warnings.append(f"{tname}/{p.name}: hunched/tilted median pitch {clip_pitch_med:.1f} deg")

            q = arr[:, 9:30]
            dq = arr[:, 30:51]
            pos_viols += int(((q < q_lo - 1e-4) | (q > q_hi + 1e-4)).sum())
            pos_total += int(q.size)
            max_vel_ratio = max(max_vel_ratio, float(np.max(np.abs(dq) / dq_max)))

            p_rf = arr[:, 57:60]
            p_lf = arr[:, 60:63]
            dy = np.abs(p_lf[:, 1] - p_rf[:, 1])
            dx = np.abs(p_lf[:, 0] - p_rf[:, 0])
            dz = np.abs(p_lf[:, 2] - p_rf[:, 2])
            min_dy = min(min_dy, float(dy.min()))
            max_clip_dx_ft = max(max_clip_dx_ft, float(dx.max()))
            max_clip_dz_ft = max(max_clip_dz_ft, float(dz.max()))
            h_med = float(np.median(-0.5 * (p_rf[:, 2] + p_lf[:, 2])))
            min_clip_h_med = min(min_clip_h_med, h_med)
            if h_med < 0.50:
                warnings.append(f"{tname}/{p.name}: crouched median base height {h_med:.3f} m")

            if tname == "gap":
                vx_p95 = float(np.percentile(arr[:, 3], 95))
                if vx_p95 > 1.50:
                    warnings.append(f"{tname}/{p.name}: excessive gap speed p95={vx_p95:.2f} m/s (>1.50)")
                if float(dz.max()) > 0.28:
                    warnings.append(f"{tname}/{p.name}: excessive vertical foot lift dz={float(dz.max()):.3f} m (hurdling/jumping?)")

        if not arrs:
            continue
        cat = np.concatenate(arrs, axis=0)
        mean_wz = float(cat[:, 8].mean())
        mean_vy = float(cat[:, 4].mean())
        if abs(mean_wz) > 0.05:
            warnings.append(f"{tname}: mean omega_z = {mean_wz:+.4f} (asymmetric turning bias?)")
        if max_g_norm_err > 0.02:
            errors.append(f"{tname}: projected gravity not unit-length (max err {max_g_norm_err:.4f})")
        if pos_viols > 0:
            warnings.append(f"{tname}: {pos_viols}/{pos_total} joint positions slightly outside limits")

        terrain_stats[tname] = {
            "num_clips": len(arrs),
            "total_frames": int(len(cat)),
            "total_time_s": round(len(cat) * STEP_DT, 2),
            "total_5frame_windows": int(n_windows),
            "vx_range_mps": [round(float(cat[:, 3].min()), 3), round(float(cat[:, 3].max()), 3)],
            "vx_p95_mps": round(float(np.percentile(cat[:, 3], 95)), 3),
            "mean_vy_mps": round(mean_vy, 5),
            "mean_wz_rps": round(mean_wz, 5),
            "max_clip_pitch_med_deg": round(max_clip_pitch_med, 1),
            "min_clip_base_height_m": round(min_clip_h_med, 3),
            "max_feet_dx_m": round(max_clip_dx_ft, 3),
            "max_feet_dz_m": round(max_clip_dz_ft, 3),
            "max_g_norm_err": round(max_g_norm_err, 6),
            "joint_pos_violation_rate": round(pos_viols / max(pos_total, 1), 6),
            "max_joint_vel_limit_ratio": round(max_vel_ratio, 3),
            "min_feet_dy_m": round(min_dy, 4),
        }

    # Test end-to-end MotionClipDataset + TerrainMultiDiscriminatorAMP
    if not errors:
        ds_bal = MotionClipDataset.from_directory(dataset_dir, device="cpu", balanced_sampling=True)
        amp = TerrainMultiDiscriminatorAMP(normalize_obs=True)
        t_ids = torch.arange(len(TERRAIN_TYPES), dtype=torch.long).repeat(32)
        exp = ds_bal.sample(t_ids)
        pol = exp + 0.1 * torch.randn_like(exp)
        amp.update_normalizer(exp, pol)
        loss, stats = amp.compute_discriminator_loss(exp, pol, t_ids, gp_coef=20.0)
        if not torch.isfinite(loss):
            errors.append("Non-finite AMP discriminator loss during smoke check")
        smoke = {"loss": round(float(loss.item()), 4), "expert_d": round(stats["amp_mean_expert_d"], 4)}
    else:
        smoke = {}

    ok = len(errors) == 0
    return ok, {
        "ok": ok,
        "dataset_dir": str(dataset_dir),
        "errors": errors,
        "warnings": warnings,
        "terrains": terrain_stats,
        "smoke_check": smoke,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a 5-terrain SSR AMP dataset directory.")
    parser.add_argument("dataset_dir", type=Path, help="Path to AMP dataset directory.")
    args = parser.parse_args()
    ok, report = audit_dataset(args.dataset_dir)
    print(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
