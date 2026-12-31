"""Automated straight-line MuJoCo sim2sim test across all 5 SSR terrain categories.

Usage::

    ./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/policy.onnx
    ./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.pt --record
    ./mjlab-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.pt --viewer --record
"""

from __future__ import annotations

import os

# Offscreen depth / video rendering uses EGL, while passive viewer uses GLFW.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
from collections import deque  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import tempfile  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from ssr_mjlab.robots.x2_ultra.config import (  # noqa: E402
    ALL_EFFORT_LIMITS_NM,
    CAMERA_PRESETS,
    CONTROL_DECIMATION,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_ROOT_POS,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    JOINT_KD,
    JOINT_KP,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
    PHYSICS_DT,
    get_camera_mount,
)
from ssr_mjlab.sim2sim.depth import CROP_SIZE, MujocoDepthCamera  # noqa: E402
from ssr_mjlab.sim2sim.policy import (  # noqa: E402
    SsrOnnxRunner as SsrSim2SimPolicy,
    resolve_onnx_model as _resolve_onnx_model,
)
from ssr_mjlab.sim2sim.rate_limiter import RateLimiter  # noqa: E402
from ssr_mjlab.sim2sim.scene import (  # noqa: E402
    DEPTH_CAMERA_NAME as _DEPTH_CAMERA_NAME,
    TERRAIN_SECTIONS,
    CourseModelInfo,
    add_camera_frustum_to_scene,
    build_auto_course_model,
    composite_overlay as _composite_overlay,
    configure_render_options as _configure_render_options,
    depth_to_overlay_rgb,
    quat_rotate_inverse,
    reset_robot_to_standing,
    substep_max_illegal_force as _substep_max_illegal_force,
)

__all__ = [
    "CourseModelInfo",
    "MujocoDepthCamera",
    "RateLimiter",
    "SsrSim2SimPolicy",
    "TERRAIN_SECTIONS",
    "add_camera_frustum_to_scene",
    "build_arg_parser",
    "build_auto_course_model",
    "depth_to_overlay_rgb",
    "quat_rotate_inverse",
    "run",
]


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


def _update_viewer(
    viewer,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    depth_frame: np.ndarray,
    cmd_vel: tuple[float, float, float],
    *,
    show_camera_viz: bool,
    show_depth_overlay: bool,
    camera_name: str = _DEPTH_CAMERA_NAME,
) -> None:
    if show_camera_viz and getattr(viewer, "user_scn", None) is not None:
        with viewer.lock():
            viewer.user_scn.ngeom = 0
            add_camera_frustum_to_scene(
                viewer.user_scn, mj_model, mj_data, camera_name, aspect=1.0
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
    camera_name: str = _DEPTH_CAMERA_NAME,
) -> None:
    rec_cam.lookat[:] = mj_data.xpos[torso_id].copy()
    rec_cam.distance, rec_cam.azimuth, rec_cam.elevation = 3.2, 90.0, -20.0
    renderer.update_scene(mj_data, camera=rec_cam, scene_option=rec_opt)
    if show_camera_viz:
        add_camera_frustum_to_scene(
            renderer.scene, mj_model, mj_data, camera_name, aspect=1.0
        )
    frame_rgb = renderer.render()
    if show_depth_overlay:
        frame_rgb = _composite_overlay(frame_rgb, depth_frame, cmd_vel)
    writer.append_data(frame_rgb)


def _resolve_sim2sim_camera(cli_camera: str | None, model_camera: str | None) -> str:
    if cli_camera is None:
        return str(get_camera_mount(model_camera or DEFAULT_CAMERA_PRESET)["preset"])
    req_cam = str(get_camera_mount(cli_camera)["preset"])
    if model_camera is not None:
        mod_cam = str(get_camera_mount(model_camera)["preset"])
        if req_cam != mod_cam:
            raise ValueError(
                f"Camera preset mismatch: requested --camera {req_cam!r}, "
                f"but ONNX model metadata specifies camera_preset={mod_cam!r}."
            )
    return req_cam


def run(args: argparse.Namespace) -> dict:
    policy = SsrSim2SimPolicy(args.model, action_delay=args.action_delay)
    policy.reset()
    camera_preset = _resolve_sim2sim_camera(
        getattr(args, "camera", None), policy.camera_preset
    )
    camera_name = str(get_camera_mount(camera_preset)["site_name"])

    info = build_auto_course_model(seed=args.seed, camera_preset=camera_preset)
    mj_model = info.mj_model
    mj_data = mujoco.MjData(mj_model)
    control_dt = PHYSICS_DT * CONTROL_DECIMATION  # 0.02 s (50 Hz)

    reset_robot_to_standing(info, mj_data, args.spawn)

    kp = np.asarray(JOINT_KP, dtype=np.float64)
    kd = np.asarray(JOINT_KD, dtype=np.float64)
    fixed_q_target = np.asarray(FIXED_DEFAULT_JOINT_POS, dtype=np.float64)
    fixed_kp = np.asarray(FIXED_JOINT_KP, dtype=np.float64)
    fixed_kd = np.asarray(FIXED_JOINT_KD, dtype=np.float64)
    effort_limit = np.asarray(ALL_EFFORT_LIMITS_NM, dtype=np.float64)
    ctrl_buf = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float64)

    depth_camera = MujocoDepthCamera(mj_model, camera_name)
    depth_delay = int(args.depth_delay)
    depth_buffer: deque[np.ndarray] = deque(maxlen=depth_delay + 1)
    depth_period_s = 1.0 / max(float(args.depth_fps), 1e-6)
    next_depth_time = 0.0
    depth = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)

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
                ctrl_buf[:NUM_ACTIONS] = (
                    kp * (q_target - mj_data.qpos[info.qpos_adr])
                    - kd * mj_data.qvel[info.dof_adr]
                )
                ctrl_buf[NUM_ACTIONS:] = (
                    fixed_kp * (fixed_q_target - mj_data.qpos[info.fixed_qpos_adr])
                    - fixed_kd * mj_data.qvel[info.fixed_dof_adr]
                )
                mj_data.ctrl[:NUM_TOTAL_JOINTS] = np.clip(
                    ctrl_buf, -effort_limit, effort_limit
                )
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
                    camera_name=camera_name,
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
                    camera_name=camera_name,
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
        "camera_preset": camera_preset,
        "camera_name": camera_name,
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
    ap.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Depth camera preset (auto-resolved from model metadata when omitted; default: waist)",
    )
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
