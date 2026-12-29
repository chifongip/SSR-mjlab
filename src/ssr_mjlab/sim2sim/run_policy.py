"""Run the standalone 50 Hz SSR ROS 2 policy against ``run_sim`` (or real AgiBot X2).

Usage::

    ./sim2sim-env.sh policy --model-path /path/to/model_020000.pt --input keyboard
    ./sim2sim-env.sh policy --model-path /path/to/policy.onnx --input joystick
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import tempfile

from ssr_mjlab.robots.x2_ultra.config import CAMERA_PRESETS, DEFAULT_CAMERA_PRESET
from ssr_mjlab.sim2sim.policy import SsrSim2SimConfig, SsrSim2SimPolicy, resolve_onnx_model
from ssr_mjlab.sim2sim.scene import get_sim2sim_config_path, load_config


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to exported SSR .onnx policy (or .pt checkpoint, auto-exported to temp .onnx)",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Sim2sim YAML config path (defaults to ssr_sim2sim.yaml or ssr_sim2sim_head.yaml)",
    )
    ap.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Select camera config preset ('waist' default, or 'head')",
    )
    ap.add_argument(
        "--input",
        choices=("joystick", "keyboard"),
        default="joystick",
        help="Control input source (default: joystick via ROS 2 /joy)",
    )
    ap.add_argument(
        "--domain-id",
        type=int,
        default=None,
        help="ROS 2 domain ID (handled by sim2sim-env.sh and rclpy.init)",
    )
    ap.add_argument(
        "--inherit-ros-env",
        action="store_true",
        help="Keep host ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY / DDS profile (parsed by sim2sim-env.sh)",
    )
    ap.add_argument("--rl-rate", type=float, default=None, help="Policy control rate in Hz (50)")
    ap.add_argument(
        "--action-delay", type=int, default=None, help="Policy action delay (50 Hz steps)"
    )
    ap.add_argument("--max-vx", type=float, default=None, help="Max forward speed (m/s)")
    ap.add_argument("--max-vx-bwd", type=float, default=None, help="Max backward speed (m/s)")
    ap.add_argument("--max-vy", type=float, default=None, help="Max lateral speed (m/s)")
    ap.add_argument("--max-wz", type=float, default=None, help="Max yaw rate (rad/s)")
    ap.add_argument(
        "--allow-missing-depth",
        action="store_true",
        help="Allow stepping POLICY with far-clip 1.0 depth frames before depth topic arrives",
    )
    return ap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    cfg_path = (
        args.config
        if args.config is not None
        else get_sim2sim_config_path(args.camera or DEFAULT_CAMERA_PRESET)
    )
    raw_cfg = load_config(cfg_path)
    ros_cfg = raw_cfg.get("ROS", {})
    cam_cfg = raw_cfg.get("CAMERA", {})
    pol_cfg = raw_cfg.get("POLICY", {})
    expected_cam = str(args.camera or cam_cfg.get("preset", DEFAULT_CAMERA_PRESET))

    domain_id = args.domain_id
    if domain_id is None and not args.inherit_ros_env:
        domain_id = ros_cfg.get("domain_id")

    with tempfile.TemporaryDirectory() as tmp_dir:
        onnx_path = resolve_onnx_model(args.model_path, Path(tmp_dir))
        cfg = SsrSim2SimConfig(
            model_path=onnx_path,
            input_mode=args.input,
            domain_id=int(domain_id) if domain_id is not None else None,
            topics=dict(ros_cfg.get("topics", {})),
            depth_required=not args.allow_missing_depth,
            near_clip=float(cam_cfg.get("near_clip", 0.1)),
            far_clip=float(cam_cfg.get("far_clip", 3.0)),
            rotate_depth_180=bool(cam_cfg.get("rotate_180", False)),
            rl_rate=float(args.rl_rate if args.rl_rate is not None else pol_cfg.get("rl_rate", 50.0)),
            init_steps=int(pol_cfg.get("init_steps", 250)),
            action_delay=int(
                args.action_delay
                if args.action_delay is not None
                else pol_cfg.get("action_delay", 0)
            ),
            max_vx_fwd=float(
                args.max_vx if args.max_vx is not None else pol_cfg.get("max_vx_fwd", 1.2)
            ),
            max_vx_bwd=float(
                args.max_vx_bwd
                if args.max_vx_bwd is not None
                else pol_cfg.get("max_vx_bwd", 1.0)
            ),
            max_vy=float(args.max_vy if args.max_vy is not None else pol_cfg.get("max_vy", 0.4)),
            max_wz=float(args.max_wz if args.max_wz is not None else pol_cfg.get("max_wz", 1.2)),
            stick_deadzone=float(pol_cfg.get("stick_deadzone", 0.05)),
        )
        policy = SsrSim2SimPolicy(cfg)
        model_cam = policy.runner.camera_preset
        if model_cam is not None and model_cam != expected_cam:
            logger.warning(
                "Camera preset mismatch: model metadata says '%s' but sim2sim config expects '%s'!",
                model_cam,
                expected_cam,
            )
        policy.run()


if __name__ == "__main__":
    main()
