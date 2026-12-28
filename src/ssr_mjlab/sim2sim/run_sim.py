"""Run the SSR-mjlab MuJoCo + ROS 2 (aimdk_msgs) sim2sim simulator.

Usage::

    ./sim2sim-env.sh sim                                # 5-terrain course, Xbox pad auto-detected
    ./sim2sim-env.sh sim --scene flat --no-joystick     # flat ground + keyboard policy
    ./sim2sim-env.sh sim --spawn 8.0 0 0.68             # start directly before stairs

Pair with ``./sim2sim-env.sh policy --model-path <model.pt|policy.onnx>``.
MuJoCo window: 7/8 raise/lower the elastic band, 9 toggles/releases it, 3-6 move its anchor,
R toggles follow-camera MP4 recording.
"""

from __future__ import annotations

import os

# Offscreen (depth / video) renderers on EGL, passive viewer on GLFW.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

from ssr_mjlab.sim2sim.scene import DEFAULT_CONFIG_PATH, load_config  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument(
        "--scene",
        default=None,
        help="Scene preset ('course', 'flat') or path to custom MuJoCo XML (default: config)",
    )
    ap.add_argument("--seed", type=int, default=None, help="Seed for procedural course terrain")
    ap.add_argument(
        "--no-joystick", action="store_true", help="Disable built-in Xbox /joy publisher"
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
    ap.add_argument(
        "--depth-fps",
        type=float,
        default=None,
        help="Override depth camera ROS 2 publish rate in Hz (default: config 50 Hz; D435i = 60)",
    )
    ap.add_argument(
        "--depth-delay",
        type=int,
        default=None,
        help="Override depth frame delay buffer (frames)",
    )
    ap.add_argument(
        "--spawn",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Pelvis spawn position; elastic band anchor shifts above it (default: 0.0 0.0 0.68)",
    )
    ap.add_argument(
        "--video",
        default="runs/sim2sim/simulation.mp4",
        help="Output path for R-toggled follow-camera video",
    )
    ap.add_argument(
        "--no-depth-overlay",
        action="store_true",
        help="Hide the top-right 36x36 depth + velocity overlay in the MuJoCo viewer",
    )
    ap.add_argument(
        "--no-camera-viz",
        action="store_true",
        help="Hide the 3D waist_depth_camera icon and FOV frustum in the MuJoCo viewer",
    )
    return ap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    config = load_config(args.config)

    if args.scene is not None:
        config["SCENE"] = args.scene
    if args.seed is not None:
        config["TERRAIN_SEED"] = int(args.seed)
    if args.no_joystick:
        config["USE_JOYSTICK"] = False
    if args.domain_id is not None:
        config.setdefault("ROS", {})["domain_id"] = int(args.domain_id)
    elif args.inherit_ros_env:
        config.setdefault("ROS", {})["domain_id"] = None
    if args.depth_fps is not None:
        config.setdefault("CAMERA", {})["frame_rate"] = float(args.depth_fps)
    if args.depth_delay is not None:
        config.setdefault("CAMERA", {})["depth_delay"] = int(args.depth_delay)
    if args.no_depth_overlay:
        config["SHOW_DEPTH_OVERLAY"] = False
    if args.no_camera_viz:
        config["SHOW_CAMERA_VIZ"] = False

    from ssr_mjlab.sim2sim.simulator import SsrSim2SimSimulator

    simulator = SsrSim2SimSimulator(
        config,
        video_path=args.video,
        spawn_pos=args.spawn,
    )
    try:
        simulator.start()
        simulator.sim_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        simulator.stop()


if __name__ == "__main__":
    main()
