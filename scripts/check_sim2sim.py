"""Headless closed-loop MuJoCo sim2sim sanity validation for exported SSR models.

Usage::

    ./sim2sim-env.sh run python scripts/check_sim2sim.py /path/to/policy.onnx \
      --output runs/sim2sim/headless.json --steps 250 --stand-steps 50 --speed 0.8
    ./sim2sim-env.sh run python scripts/check_sim2sim.py /path/to/model_020000.pt \
      --output runs/sim2sim/headless.json
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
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
    ControlMode,
    SsrSim2SimConfig,
    SsrSim2SimPolicy,
    resolve_onnx_model,
)
from ssr_mjlab.sim2sim.scene import (  # noqa: E402
    build_sim2sim_model,
    quat_rotate_inverse,
    reset_robot_to_standing,
)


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


def run(args: argparse.Namespace, model_path: Path) -> dict:
    policy = SsrSim2SimPolicy(
        SsrSim2SimConfig(model_path=model_path, action_delay=args.action_delay),
        connect_ros=False,
    )
    camera_preset = _resolve_sim2sim_camera(
        getattr(args, "camera", None), policy.runner.camera_preset
    )
    camera_name = str(get_camera_mount(camera_preset)["site_name"])

    info = build_sim2sim_model(args.scene, seed=args.seed, camera_preset=camera_preset)
    mj_model = info.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = PHYSICS_DT
    control_dt = PHYSICS_DT * CONTROL_DECIMATION
    assert mj_model.nu == NUM_TOTAL_JOINTS

    policy.mode = ControlMode.POLICY
    reset_robot_to_standing(info, mj_data, args.spawn)

    kp = np.asarray(JOINT_KP, dtype=np.float64)
    kd = np.asarray(JOINT_KD, dtype=np.float64)
    fixed_q_target = np.asarray(FIXED_DEFAULT_JOINT_POS, dtype=np.float64)
    fixed_kp = np.asarray(FIXED_JOINT_KP, dtype=np.float64)
    fixed_kd = np.asarray(FIXED_JOINT_KD, dtype=np.float64)
    limit = np.asarray(ALL_EFFORT_LIMITS_NM, dtype=np.float64)
    ctrl_buf = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float64)
    np.testing.assert_allclose(limit, mj_model.actuator_ctrlrange[:, 1])

    camera = MujocoDepthCamera(mj_model, camera_name)
    depth_period_s = 1.0 / max(float(args.depth_fps), 1e-6)
    next_depth_time = 0.0
    depth = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)

    root_height: list[float] = []
    depth_variation: list[float] = []
    walk_start_x: float | None = None
    max_action = 0.0
    fall_step: int | None = None
    rows: list[list[float]] = []

    try:
        for tick in range(args.steps):
            sim_time = tick * control_dt
            if sim_time + 1e-6 >= next_depth_time:
                frame = camera.render_normalized(mj_data)
                assert np.isfinite(frame).all()
                depth = frame
                depth_variation.append(float(frame.std()))
                next_depth_time += depth_period_s

            if tick < args.stand_steps:
                policy.stand_mode = True
                policy.lin_vel_x = 0.0
                policy.lin_vel_y = 0.0
                policy.ang_vel_z = 0.0
            else:
                if tick == args.stand_steps:
                    walk_start_x = float(mj_data.qpos[0])
                policy.stand_mode = False
                policy.lin_vel_x = float(args.speed)
                policy.lin_vel_y = 0.0
                policy.ang_vel_z = 0.0

            q_target = policy.compute_command(
                base_quat=mj_data.qpos[3:7],
                base_ang_vel=mj_data.qvel[3:6],
                q_all=mj_data.qpos[info.qpos_adr],
                dq_all=mj_data.qvel[info.dof_adr],
                depth=depth,
            )
            assert np.isfinite(q_target).all()
            max_action = max(max_action, float(np.abs(policy.runner.last_action).max()))

            for _ in range(CONTROL_DECIMATION):
                ctrl_buf[:NUM_ACTIONS] = (
                    kp * (q_target - mj_data.qpos[info.qpos_adr])
                    - kd * mj_data.qvel[info.dof_adr]
                )
                ctrl_buf[NUM_ACTIONS:] = (
                    fixed_kp * (fixed_q_target - mj_data.qpos[info.fixed_qpos_adr])
                    - fixed_kd * mj_data.qvel[info.fixed_dof_adr]
                )
                mj_data.ctrl[:NUM_TOTAL_JOINTS] = np.clip(ctrl_buf, -limit, limit)
                mujoco.mj_step(mj_model, mj_data)

            assert np.isfinite(mj_data.qpos).all() and np.isfinite(mj_data.qvel).all()
            gravity = quat_rotate_inverse(
                mj_data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32)
            )
            root_height.append(float(mj_data.qpos[2]))
            rows.append([float(mj_data.time), *mj_data.qpos[:3].tolist(), float(gravity[2])])
            if not args.allow_fall and (mj_data.qpos[2] < 0.30 or float(gravity[2]) > -0.4):
                fall_step = tick + 1
                break
    finally:
        camera.release()

    assert depth_variation and min(depth_variation) > 0.0, "Depth frame was constant"
    return {
        "model": model_path.name,
        "scene": str(args.scene),
        "mujoco": mujoco.__version__,
        "requested_steps": args.steps,
        "completed_steps": len(root_height),
        "fall_step": fall_step,
        "camera_preset": camera_preset,
        "camera_name": camera_name,
        "depth_frames": len(depth_variation),
        "min_depth_frame_std": min(depth_variation),
        "min_root_z": min(root_height),
        "walk_distance_x_m": (
            None if walk_start_x is None else float(mj_data.qpos[0] - walk_start_x)
        ),
        "max_abs_action": max_action,
        "trace_time_x_y_z_gravity_z": rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="Exported SSR .onnx model (or .pt checkpoint)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON summary path")
    parser.add_argument(
        "--scene",
        default="course",
        help="Scene preset ('course', 'flat') or custom XML path (default: course)",
    )
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Depth camera preset (auto-resolved from model metadata when omitted; default: waist)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for procedural course terrain")
    parser.add_argument("--steps", type=int, default=250, help="Control steps at 50 Hz")
    parser.add_argument("--stand-steps", type=int, default=50, help="Initial standing steps")
    parser.add_argument("--speed", type=float, default=0.8, help="Forward command velocity (m/s)")
    parser.add_argument(
        "--depth-fps", type=float, default=50.0, help="Depth camera refresh rate (Hz)"
    )
    parser.add_argument(
        "--action-delay", type=int, default=0, help="Policy action delay (50 Hz steps)"
    )
    parser.add_argument(
        "--spawn",
        type=float,
        nargs=3,
        default=list(DEFAULT_ROOT_POS),
        metavar=("X", "Y", "Z"),
        help="Spawn position on flat ground (default: 0.0 0.0 0.68 facing +X)",
    )
    parser.add_argument(
        "--allow-fall",
        action="store_true",
        help="Do not fail exit status if an untrained smoke policy falls",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if not 0 <= args.stand_steps < args.steps:
        parser.error("--stand-steps must satisfy 0 <= stand-steps < steps")
    if args.action_delay < 0:
        parser.error("--action-delay must be >= 0")

    with tempfile.TemporaryDirectory() as tmp_dir:
        onnx_path = resolve_onnx_model(args.model, Path(tmp_dir))
        result = run(args, onnx_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("trace_")}, indent=2))
    if result["fall_step"] is not None and not args.allow_fall:
        raise SystemExit(f"Policy fell at control step {result['fall_step']}")


if __name__ == "__main__":
    main()
