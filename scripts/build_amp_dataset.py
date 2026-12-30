"""Build the 5-terrain SSR Table 11 AMP dataset for AgiBot X2 Ultra from local AMASS SMPL-X N.

Strictly aligns with SSR_Paper.pdf Appendix A.8 Table 11 (p. 17):
  - slope    : Forward + Backward + Turn + Slope
  - stairs   : Forward + Turn + Stairs
  - discrete : Forward + Turn + Step
  - gap      : Forward + Turn + Gap
  - platform : Forward + Turn + Step + Platform

Every clip is 100% authentic optical mocap from AMASS SMPL-X N (KIT / CMU / ACCAD):
  - Zero synthetic tilt / zero swing-trajectory rewriting.
  - Zero two-footed jumps, zero sidesteps, zero tall-hurdle outliers, zero invisible handrail grabs.
  - Screened for restrained natural upper-body arm posture (wrist_z well below shoulder, low arm spread).
  - Every unique clip is paired with its exact C2 sagittal mirror via `mirror_amp_frame`.

Usage:
  ./mjlab-env.sh run python scripts/build_amp_dataset.py --out-dir assets/amp_dataset
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

# Allow importing sibling retargeter when invoked as `python scripts/build_amp_dataset.py`
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from retarget_amass_to_x2 import (  # noqa: E402
    X2UltraRetargeter,
    resolve_amass_root,
    resolve_smplx_neutral,
    save_retarget_outputs,
)
from ssr_mjlab.robots.x2_ultra.config import STEP_DT  # noqa: E402


@dataclass(frozen=True)
class ClipSpec:
    """Single curated AMASS SMPL-X N clip specification."""

    clip_id: str
    subset: str  # forward | backward | turn | slope | stairs | step | gap | platform
    rel_path: str
    start_s: float
    end_s: float
    allow_slope: bool = False
    level_flat_floor: bool = False


# Exact Table 11 (SSR_Paper.pdf p. 17) subset-to-terrain allocation matrix
TERRAIN_SUBSETS: dict[str, tuple[str, ...]] = {
    "slope": ("forward", "backward", "turn", "slope"),
    "stairs": ("forward", "turn", "stairs"),
    "discrete": ("forward", "turn", "step"),
    "gap": ("forward", "turn", "gap"),
    "platform": ("forward", "turn", "step", "platform"),
}

# 70 curated real AMASS SMPL-X N clips -> 140 C2-symmetric files (aligned with SSR Table 11's 71 unique clips)
CURATED_MANIFEST: tuple[ClipSpec, ...] = (
    # =========================================================================
    # 1. FORWARD (12 unique clips: 4 slow 0.24-0.38 + 4 medium 0.41-0.72 + 4 brisk 0.82-1.14 m/s)
    #    Uniformly stratified across 0.24 - 1.14 m/s; flat-floor leveled (<2.5 deg lab tilt).
    # =========================================================================
    ClipSpec("fwd_kit_424_slow08", "forward", "KIT/424/walking_slow08_stageii.npz", 2.4, 7.4, level_flat_floor=True),
    ClipSpec("fwd_kit_9_slow04", "forward", "KIT/9/walking_slow04_stageii.npz", 2.0, 6.3, level_flat_floor=True),
    ClipSpec("fwd_kit_348_slow01", "forward", "KIT/348/walking_slow01_stageii.npz", 1.2, 6.5, level_flat_floor=True),
    ClipSpec("fwd_kit_183_slow05", "forward", "KIT/183/walking_slow05_stageii.npz", 1.9, 6.0, level_flat_floor=True),
    ClipSpec("fwd_kit_348_slow05", "forward", "KIT/348/walking_slow05_stageii.npz", 0.4, 5.1, level_flat_floor=True),
    ClipSpec("fwd_kit_9_med03", "forward", "KIT/9/walking_medium03_stageii.npz", 1.4, 4.8, level_flat_floor=True),
    ClipSpec("fwd_kit_183_med03", "forward", "KIT/183/walking_medium03_stageii.npz", 1.4, 4.6, level_flat_floor=True),
    ClipSpec("fwd_kit_348_med02", "forward", "KIT/348/walking_medium02_stageii.npz", 1.3, 4.4, level_flat_floor=True),
    ClipSpec("fwd_cmu_08_04", "forward", "CMU/08/08_04_stageii.npz", 0.0, 4.0, level_flat_floor=True),
    ClipSpec("fwd_accad_f1_b3", "forward", "ACCAD/Female1Walking_c3d/B3_-_walk1_stageii.npz", 0.2, 6.0, level_flat_floor=True),
    ClipSpec("fwd_cmu_35_01", "forward", "CMU/35/35_01_stageii.npz", 0.0, 3.0, level_flat_floor=True),
    ClipSpec("fwd_cmu_07_09", "forward", "CMU/07/07_09_stageii.npz", 0.0, 2.5, level_flat_floor=True),
    # =========================================================================
    # 2. TURN (5 unique clips -> 10 C2-mirrored files; forward + turn = 17 flat clips)
    #    45 / 90 / 180 deg walking turns + circular walk across 4 subjects; zero lateral sidestep.
    # =========================================================================
    ClipSpec("turn_accad_m1_l45", "turn", "ACCAD/Male1Walking_c3d/Walk_B10_-_Walk_turn_left_45_stageii.npz", 0.4, 6.4, level_flat_floor=True),
    ClipSpec("turn_kit_7_l03", "turn", "KIT/7/LeftTurn03_stageii.npz", 1.2, 4.8, level_flat_floor=True),
    ClipSpec("turn_kit_9_l01", "turn", "KIT/9/LeftTurn01_stageii.npz", 1.6, 5.7, level_flat_floor=True),
    ClipSpec("turn_kit_348_l02", "turn", "KIT/348/turn_left02_stageii.npz", 1.5, 5.9, level_flat_floor=True),
    ClipSpec("turn_kit_7_cw01", "turn", "KIT/7/WalkInClockwiseCircle01_stageii.npz", 0.5, 5.0, level_flat_floor=True),
    # =========================================================================
    # 3. BACKWARD (6 unique clips: ~24.6 s raw -> ~49.2 s C2-mirrored; Slope only)
    #    Covers -0.44 to -0.94 m/s across ACCAD / KIT.
    # =========================================================================
    ClipSpec("back_accad_m2_b5", "backward", "ACCAD/Male2Walking_c3d/B5_-__Walk_backwards_stageii.npz", 0.4, 6.4, level_flat_floor=True),
    ClipSpec("back_accad_m2_b4", "backward", "ACCAD/Male2Walking_c3d/B4_-_Stand_to_Walk_backwards_stageii.npz", 0.2, 4.6, level_flat_floor=True),
    ClipSpec("back_kit_12_05", "backward", "KIT/12/WalkingStraightBackwards05_stageii.npz", 1.9, 5.4, level_flat_floor=True),
    ClipSpec("back_kit_12_08", "backward", "KIT/12/WalkingStraightBackwards08_stageii.npz", 1.6, 4.9, level_flat_floor=True),
    ClipSpec("back_kit_12_04", "backward", "KIT/12/WalkingStraightBackwards04_stageii.npz", 1.9, 5.3, level_flat_floor=True),
    ClipSpec("back_kit_10_03", "backward", "KIT/10/WalkingStraightBackwards03_stageii.npz", 0.3, 4.2, level_flat_floor=True),
    # =========================================================================
    # 4. SLOPE (11 unique clips; trimmed dead trailing stand on CMU/74_18,19)
    #    100% real AMASS slopes only: CMU/74 (+7.6..+13.5 deg) + KIT (+4.8 / -4.7..-5.0 deg).
    # =========================================================================
    ClipSpec("slope_cmu_74_14", "slope", "CMU/74/74_14_stageii.npz", 2.0, 6.5, allow_slope=True),
    ClipSpec("slope_cmu_74_15", "slope", "CMU/74/74_15_stageii.npz", 2.0, 6.4, allow_slope=True),
    ClipSpec("slope_cmu_74_16", "slope", "CMU/74/74_16_stageii.npz", 1.8, 6.3, allow_slope=True),
    ClipSpec("slope_cmu_74_17", "slope", "CMU/74/74_17_stageii.npz", 1.6, 6.2, allow_slope=True),
    ClipSpec("slope_cmu_74_18", "slope", "CMU/74/74_18_stageii.npz", 1.6, 6.4, allow_slope=True),
    ClipSpec("slope_cmu_74_19", "slope", "CMU/74/74_19_stageii.npz", 1.8, 6.4, allow_slope=True),
    ClipSpec("slope_kit_513_up03", "slope", "KIT/513/slope_up03_stageii.npz", 0.6, 3.7, allow_slope=True),
    ClipSpec("slope_kit_513_dn01", "slope", "KIT/513/slope_down01_stageii.npz", 1.0, 4.7, allow_slope=True),
    ClipSpec("slope_kit_513_dn02", "slope", "KIT/513/slope_down02_stageii.npz", 0.8, 4.5, allow_slope=True),
    ClipSpec("slope_kit_513_dn05", "slope", "KIT/513/slope_down05_stageii.npz", 1.6, 5.3, allow_slope=True),
    ClipSpec("slope_kit_3_dn06", "slope", "KIT/3/slope_down06_stageii.npz", 0.7, 4.3, allow_slope=True),
    # =========================================================================
    # 5. STAIRS (17 unique clips: 7 Up / 6 Down / 4 Up-Down; 0.20 - 0.43 m/s, p90 = 0.62 m/s)
    #    Strictly hands-free (max wrist_z - shoulder_z <= -0.25 m, zero handrail grabs).
    #    Combines brisk CMU/83 stairs (deduplicated from CMU/122) + fluid KIT/513,167,423,3,359,424.
    # =========================================================================
    ClipSpec("stairs_cmu_83_31", "stairs", "CMU/83/83_31_stageii.npz", 1.8, 7.4),
    ClipSpec("stairs_cmu_83_34", "stairs", "CMU/83/83_34_stageii.npz", 1.7, 7.1),
    ClipSpec("stairs_cmu_83_35", "stairs", "CMU/83/83_35_stageii.npz", 1.8, 7.4),
    ClipSpec("stairs_kit_423_up09", "stairs", "KIT/423/upstairs09_stageii.npz", 0.3, 4.4),
    ClipSpec("stairs_kit_3_up02", "stairs", "KIT/3/upstairs02_stageii.npz", 0.4, 4.7),
    ClipSpec("stairs_kit_3_up03", "stairs", "KIT/3/upstairs03_stageii.npz", 2.6, 6.8),
    ClipSpec("stairs_kit_424_up02", "stairs", "KIT/424/upstairs02_stageii.npz", 0.7, 4.6),
    ClipSpec("stairs_kit_513_dn07", "stairs", "KIT/513/downstairs07_stageii.npz", 0.2, 2.7),
    ClipSpec("stairs_kit_167_dn05", "stairs", "KIT/167/downstairs05_stageii.npz", 0.7, 3.3),
    ClipSpec("stairs_kit_423_dn08", "stairs", "KIT/423/downstairs08_stageii.npz", 1.2, 5.5),
    ClipSpec("stairs_kit_423_dn10", "stairs", "KIT/423/downstairs10_stageii.npz", 0.9, 5.2),
    ClipSpec("stairs_kit_359_dn08", "stairs", "KIT/359/downstairs08_stageii.npz", 0.5, 4.5),
    ClipSpec("stairs_kit_424_dn02", "stairs", "KIT/424/downstairs02_stageii.npz", 2.8, 5.4),
    ClipSpec("stairs_kit_513_ud04", "stairs", "KIT/513/upstairs_downstairs04_stageii.npz", 0.3, 5.5),
    ClipSpec("stairs_kit_423_ud01", "stairs", "KIT/423/upstairs_downstairs01_stageii.npz", 1.0, 9.3),
    ClipSpec("stairs_kit_3_ud03", "stairs", "KIT/3/upstairs_downstairs03_stageii.npz", 0.0, 8.2),
    ClipSpec("stairs_kit_424_ud01", "stairs", "KIT/424/upstairs_downstairs01_stageii.npz", 1.4, 9.7),
    # =========================================================================
    # 6. STEP / DISCRETE (6 unique clips: 29.92 s raw -> 59.84 s C2-mirrored)
    #    Covers both low stepping stones (KIT 10-12 cm) and medium-high discrete blocks (CMU/36 15-25 cm).
    # =========================================================================
    ClipSpec("step_kit_424_st02", "step", "KIT/424/step_stones02_stageii.npz", 0.2, 4.7),
    ClipSpec("step_kit_3_st03", "step", "KIT/3/step_stones03_stageii.npz", 0.1, 4.6),
    ClipSpec("step_cmu_36_01", "step", "CMU/36/36_01_stageii.npz", 0.2, 4.5),
    ClipSpec("step_cmu_36_07a", "step", "CMU/36/36_07_stageii.npz", 0.5, 6.0),
    ClipSpec("step_cmu_36_18", "step", "CMU/36/36_18_stageii.npz", 16.5, 22.0),
    ClipSpec("step_cmu_36_27", "step", "CMU/36/36_27_stageii.npz", 19.0, 24.5),
    # =========================================================================
    # 7. GAP (6 unique clips: 24.08 s raw -> 48.16 s C2-mirrored)
    #    Single-leg wide strides (dx=0.62..0.68 m, dz<=0.20 m, air=0); flat-floor leveled.
    # =========================================================================
    ClipSpec("gap_kit_314_06", "gap", "KIT/314/step_over_gap06_stageii.npz", 0.2, 4.0, level_flat_floor=True),
    ClipSpec("gap_kit_314_07", "gap", "KIT/314/step_over_gap07_stageii.npz", 0.1, 4.3, level_flat_floor=True),
    ClipSpec("gap_kit_314_08", "gap", "KIT/314/step_over_gap08_stageii.npz", 0.2, 4.3, level_flat_floor=True),
    ClipSpec("gap_kit_314_09", "gap", "KIT/314/step_over_gap09_stageii.npz", 0.2, 4.1, level_flat_floor=True),
    ClipSpec("gap_kit_359_06", "gap", "KIT/359/step_over_gap06_stageii.npz", 1.6, 6.5, level_flat_floor=True),
    ClipSpec("gap_cmu_08_11", "gap", "CMU/08/08_11_stageii.npz", 0.0, 3.1, level_flat_floor=True),
    # =========================================================================
    # 8. PLATFORM (7 unique clips: 23.64 s raw -> 47.28 s C2-mirrored)
    #    Pure single-leg 31-33 cm high step-up & step-down (air=0, restrained arms wlat<=0.15 m).
    #    Excludes CMU/141_08 wide arm-flail outlier (wlat=0.34 m, tilt=26 deg).
    # =========================================================================
    ClipSpec("plat_cmu_41_08_b1", "platform", "CMU/41/41_08_stageii.npz", 21.5, 24.9),
    ClipSpec("plat_cmu_41_09_ov", "platform", "CMU/41/41_09_stageii.npz", 39.1, 42.0),
    ClipSpec("plat_cmu_40_08_up", "platform", "CMU/40/40_08_stageii.npz", 40.4, 42.5),
    ClipSpec("plat_cmu_40_08_ud", "platform", "CMU/40/40_08_stageii.npz", 52.3, 56.2),
    ClipSpec("plat_cmu_15_02_dn1", "platform", "CMU/15/15_02_stageii.npz", 52.6, 56.4),
    ClipSpec("plat_cmu_15_02_ov1", "platform", "CMU/15/15_02_stageii.npz", 129.8, 133.6),
    ClipSpec("plat_cmu_15_02_ov3", "platform", "CMU/15/15_02_stageii.npz", 145.0, 148.7),
)


def build_dataset(
    *,
    amass_root: Path | None = None,
    smplx_npz: Path | None = None,
    out_dir: Path,
    clean: bool = True,
    min_foot_dy: float = 0.255,
    pelvis_z_scale: float = 0.965,
) -> dict[str, object]:
    """Retarget all curated clips once and assemble the 5-terrain Table 11 dataset."""
    resolved_amass = resolve_amass_root(amass_root)
    resolved_smplx = resolve_smplx_neutral(resolved_amass, smplx_npz)
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for tname in TERRAIN_SUBSETS:
        (out_dir / tname).mkdir(parents=True, exist_ok=True)

    retargeter = X2UltraRetargeter(smplx_npz=resolved_smplx)
    t_start = time.perf_counter()

    # Cache retargeted unique clips by subset
    clip_records: list[dict[str, object]] = []
    subset_durations_raw: dict[str, float] = {k: 0.0 for k in ("forward", "backward", "turn", "slope", "stairs", "step", "gap", "platform")}
    terrain_durations: dict[str, float] = {t: 0.0 for t in TERRAIN_SUBSETS}
    terrain_counts: dict[str, int] = {t: 0 for t in TERRAIN_SUBSETS}

    for idx, spec in enumerate(CURATED_MANIFEST, start=1):
        src_path = resolved_amass / spec.rel_path
        if not src_path.exists():
            raise FileNotFoundError(f"Missing AMASS clip: {src_path}")

        res = retargeter.retarget_clip(
            src_path,
            start_s=spec.start_s,
            end_s=spec.end_s,
            allow_slope=spec.allow_slope,
            level_flat_floor=spec.level_flat_floor,
            min_foot_dy=min_foot_dy,
            pelvis_z_scale=pelvis_z_scale,
        )
        dur_s = float(len(res.amp_frames) * STEP_DT)
        subset_durations_raw[spec.subset] += dur_s

        # Distribute (orig, mirror) to every Table 11 terrain that uses this subset
        assigned_terrains: list[str] = []
        for tname, subsets in TERRAIN_SUBSETS.items():
            if spec.subset in subsets:
                save_retarget_outputs(
                    res,
                    amp_out=out_dir / tname / f"{spec.clip_id}.npz",
                    mirror_out=out_dir / tname / f"{spec.clip_id}_mirror.npz",
                )
                assigned_terrains.append(tname)
                terrain_durations[tname] += 2.0 * dur_s
                terrain_counts[tname] += 2

        m = res.metrics
        clip_records.append(
            {
                "clip_id": spec.clip_id,
                "subset": spec.subset,
                "source_rel": spec.rel_path,
                "window_s": [spec.start_s, spec.end_s],
                "terrains": assigned_terrains,
                **m,
            }
        )
        print(
            f"[{idx:02d}/{len(CURATED_MANIFEST)}] {spec.clip_id:22s} ({spec.subset:8s}) | "
            f"{dur_s:4.2f}s (2x={2*dur_s:5.2f}s) | ft={m['foot_err_rmse_mm']:4.1f}mm "
            f"dy={m['min_feet_dy_m']:.3f} dx={m['max_feet_dx_m']:.2f} dz={m['max_feet_dz_m']:.2f} "
            f"h={m['base_h_med_m']:.2f} kn={m['knee_mean_deg']:4.1f}(p10={m['knee_p10_deg']:4.1f}) "
            f"vx={m['vx_mean_mps']:+.2f} dq={m['max_dq_limit_ratio']:.2f}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    total_unique_raw_s = sum(subset_durations_raw.values())
    manifest = {
        "paper_reference": "SSR_Paper.pdf Appendix A.8 Table 11 (p. 17)",
        "robot": "AgiBot X2 Ultra (21 DoF, 50 Hz, 63-dim AMP state)",
        "source_dataset": "AMASS SMPL-X N (KIT / CMU / ACCAD) + SMPLX_NEUTRAL.npz",
        "c2_mirrored": True,
        "pelvis_z_scale": round(float(pelvis_z_scale), 4),
        "min_foot_dy": round(float(min_foot_dy), 4),
        "num_unique_clips": len(CURATED_MANIFEST),
        "unique_raw_duration_s": round(total_unique_raw_s, 2),
        "unique_mirrored_duration_s": round(2.0 * total_unique_raw_s, 2),
        "subset_durations_mirrored_s": {k: round(2.0 * v, 2) for k, v in subset_durations_raw.items()},
        "terrain_totals": {
            t: {
                "num_files": terrain_counts[t],
                "total_time_s": round(terrain_durations[t], 2),
                "subsets": list(TERRAIN_SUBSETS[t]),
            }
            for t in TERRAIN_SUBSETS
        },
        "build_time_s": round(elapsed, 2),
        "clips": clip_records,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nBuilt 5-terrain AMP dataset at {out_dir} in {elapsed:.1f}s")
    print("Terrain totals (matching SSR Paper Table 11):")
    for t, info in manifest["terrain_totals"].items():
        print(f"  {t:10s}: {info['num_files']:3d} files | {info['total_time_s']:6.2f} s | subsets={info['subsets']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-terrain SSR Table 11 AMP dataset from AMASS SMPL-X N.")
    parser.add_argument(
        "--amass-root",
        type=Path,
        default=None,
        help="Path to local AMASS root (defaults to $AMASS_ROOT or sibling ../AMASS).",
    )
    parser.add_argument(
        "--smplx-npz",
        type=Path,
        default=None,
        help="Path to SMPLX_NEUTRAL.npz (defaults to $SMPLX_NEUTRAL_NPZ or under --amass-root).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("assets/amp_dataset"), help="Output dataset directory.")
    parser.add_argument("--no-clean", action="store_true", help="Do not delete existing out-dir before building.")
    parser.add_argument("--min-foot-dy", type=float, default=0.255, help="Minimum ankle lateral separation (m).")
    parser.add_argument("--pelvis-z-scale", type=float, default=0.965, help="Vertical pelvis-above-ankle flexion scale.")
    args = parser.parse_args()

    build_dataset(
        amass_root=args.amass_root,
        smplx_npz=args.smplx_npz,
        out_dir=args.out_dir,
        clean=not args.no_clean,
        min_foot_dy=args.min_foot_dy,
        pelvis_z_scale=args.pelvis_z_scale,
    )


if __name__ == "__main__":
    main()
