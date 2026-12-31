"""ROS 2 Humble + aimdk_msgs bridge, codec, and closed-loop loopback integration tests."""

from __future__ import annotations

import os
from pathlib import Path
import time
from uuid import uuid4

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("aimdk_msgs.msg")

from ssr_mjlab.robots.x2_ultra.config import (  # noqa: E402
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    JOINT_KD,
    JOINT_KP,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
)
from ssr_mjlab.sim2sim.bridge import (  # noqa: E402
    AimdkRos2Bridge,
    DEFAULT_ROS_TOPICS,
    mujoco_quat_to_ros_xyzw,
    pygame_xbox_to_ros_joy,
    ros_xyzw_to_mujoco_wxyz,
)
from ssr_mjlab.sim2sim.depth import (  # noqa: E402
    meters_to_ros_image,
    normalize_depth_meters,
    ros_image_to_normalized_depth,
)
from ssr_mjlab.sim2sim.policy import (  # noqa: E402
    ControlMode,
    SsrSim2SimConfig,
    SsrSim2SimPolicy,
)
from ssr_mjlab.sim2sim.scene import build_sim2sim_model, reset_robot_to_standing  # noqa: E402


def test_quaternion_and_pygame_joy_conversions() -> None:
    q_wxyz = np.array([0.9238795, 0.0, 0.3826834, 0.0], dtype=np.float32)
    qx, qy, qz, qw = mujoco_quat_to_ros_xyzw(q_wxyz)
    assert (qx, qy, qz, qw) == pytest.approx((0.0, 0.3826834, 0.0, 0.9238795))
    np.testing.assert_allclose(ros_xyzw_to_mujoco_wxyz(qx, qy, qz, qw), q_wxyz, atol=1e-6)

    # Pygame: stick left=-1, up=-1, triggers released=-1 / pressed=+1, hat left=-1 / up=+1.
    axes, buttons = pygame_xbox_to_ros_joy(
        {"LX": -0.5, "LY": -1.0, "LT": -1.0, "RX": 0.25, "RY": 0.0, "RT": 1.0},
        (-1, 1),
        {"A": 1, "START": 1},
    )
    assert axes == pytest.approx([0.5, 1.0, 1.0, -0.25, 0.0, -1.0, 1.0, 1.0])
    assert buttons[0] == 1 and buttons[7] == 1 and sum(buttons) == 2


def test_ros_depth_image_32fc1_and_16uc1_roundtrip() -> None:
    from sensor_msgs.msg import Image

    rng = np.random.default_rng(7)
    depth_m = rng.uniform(0.15, 2.8, size=(36, 36)).astype(np.float32)
    msg = meters_to_ros_image(depth_m, frame_id="waist_depth_camera")
    assert msg.encoding == "32FC1" and msg.height == 36 and msg.width == 36 and msg.step == 144

    decoded = ros_image_to_normalized_depth(msg, target_size=36, near_clip=0.1, far_clip=3.0)
    np.testing.assert_allclose(decoded, normalize_depth_meters(depth_m), atol=1e-6)

    # Verify 16UC1 millimeter encoding (RealSense D435i raw stream).
    mm = np.round(depth_m * 1000.0).astype("<u2")
    msg16 = Image()
    msg16.height = 36
    msg16.width = 36
    msg16.encoding = "16UC1"
    msg16.is_bigendian = 0
    msg16.step = 72
    msg16.data = mm.tobytes()
    decoded16 = ros_image_to_normalized_depth(msg16, target_size=36, near_clip=0.1, far_clip=3.0)
    np.testing.assert_allclose(decoded16, normalize_depth_meters(depth_m), atol=1e-3)


def test_ros2_aimdk_closed_loop_exchange(ssr_onnx_path: Path) -> None:
    from rclpy.context import Context

    # Namespace topics uniquely per test invocation so no concurrent node can interfere.
    ns = f"/ssr_test_{uuid4().hex[:8]}"
    topics = {key: f"{ns}{path}" for key, path in DEFAULT_ROS_TOPICS.items()}

    ctx = Context()
    rclpy.init(context=ctx)
    bridge = None
    policy = None
    try:
        info = build_sim2sim_model("flat")
        data = mujoco.MjData(info.mj_model)
        reset_robot_to_standing(info, data, DEFAULT_ROOT_POS)

        bridge = AimdkRos2Bridge(
            info,
            ros_cfg={"topics": topics},
            node_name="ssr_test_sim",
            context=ctx,
        )
        policy = SsrSim2SimPolicy(
            SsrSim2SimConfig(model_path=ssr_onnx_path, input_mode="keyboard", topics=topics),
            connect_ros=True,
            node_name="ssr_test_policy",
            ros_context=ctx,
        )
        policy.mode = ControlMode.POLICY
        policy.stand_mode = False
        policy.lin_vel_x = 0.65
        policy.lin_vel_y = -0.15
        policy.ang_vel_z = 0.25

        depth_m = np.full((36, 36), 1.5, dtype=np.float32)

        # Pump state + depth until policy receives all required areas, IMU, and depth and replies.
        deadline = time.monotonic() + 5.0
        has_cmd = False
        while time.monotonic() < deadline:
            bridge.publish_low_state(
                data.qpos, data.qvel, data.qacc, data.actuator_force, float(data.time)
            )
            bridge.publish_depth_meters(depth_m, sim_time_s=float(data.time))
            policy.step()
            has_cmd, q_cmd, dq_cmd, tau_cmd, kp_cmd, kd_cmd = bridge.get_latest_command()
            if has_cmd and bridge.get_latest_cmd_vel() != (0.0, 0.0, 0.0):
                break
            time.sleep(0.02)

        assert has_cmd, "Simulator bridge did not receive AimDK JointCommandArray over ROS 2"
        assert q_cmd.shape == (NUM_ACTIONS,) and np.isfinite(q_cmd).all()
        np.testing.assert_allclose(dq_cmd, 0.0, atol=1e-6)
        np.testing.assert_allclose(tau_cmd, 0.0, atol=1e-6)
        np.testing.assert_allclose(kp_cmd, JOINT_KP, atol=1e-5)
        np.testing.assert_allclose(kd_cmd, JOINT_KD, atol=1e-5)
        assert bridge.get_latest_cmd_vel() == pytest.approx((0.65, -0.15, 0.25))

        # Verify all 10 PD-held fixed joints also received 0.0 targets with real deployment gains.
        has_fixed, fq_cmd, fdq_cmd, ftau_cmd, fkp_cmd, fkd_cmd = bridge.get_latest_fixed_command()
        assert bool(has_fixed.all()), f"Missing fixed-joint commands: {has_fixed}"
        np.testing.assert_allclose(fq_cmd, 0.0, atol=1e-6)
        np.testing.assert_allclose(fdq_cmd, 0.0, atol=1e-6)
        np.testing.assert_allclose(ftau_cmd, 0.0, atol=1e-6)
        np.testing.assert_allclose(fkp_cmd, FIXED_JOINT_KP, atol=1e-5)
        np.testing.assert_allclose(fkd_cmd, FIXED_JOINT_KD, atol=1e-5)

        # Verify policy received exact standing joint positions and upright IMU quaternion.
        ready, base_quat, _, q_meas, _ = policy._snapshot_state()
        assert ready
        np.testing.assert_allclose(base_quat, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(q_meas, DEFAULT_JOINT_POS, atol=1e-6)
    finally:
        if policy is not None:
            policy.close()
        if bridge is not None:
            bridge.close()
        if rclpy.ok(context=ctx):
            rclpy.shutdown(context=ctx)


def test_headless_simulator_and_policy_closed_loop(ssr_onnx_path: Path) -> None:
    from rclpy.context import Context

    from ssr_mjlab.sim2sim.scene import load_config
    from ssr_mjlab.sim2sim.simulator import SsrSim2SimSimulator

    ns = f"/ssr_sim_{uuid4().hex[:8]}"
    topics = {key: f"{ns}{path}" for key, path in DEFAULT_ROS_TOPICS.items()}

    ctx = Context()
    rclpy.init(context=ctx)
    sim = None
    policy = None
    try:
        cfg = load_config()
        cfg["SCENE"] = "flat"
        cfg["USE_JOYSTICK"] = False
        cfg["USE_RENDERER"] = False
        cfg["ROS"]["topics"] = topics
        cfg["ROS"]["domain_id"] = None

        sim = SsrSim2SimSimulator(cfg, headless=True, ros_context=ctx)
        policy = SsrSim2SimPolicy(
            SsrSim2SimConfig(model_path=ssr_onnx_path, input_mode="keyboard", topics=topics),
            connect_ros=True,
            node_name="ssr_sim_test_policy",
            ros_context=ctx,
        )
        policy.mode = ControlMode.POLICY
        policy.stand_mode = False
        policy.lin_vel_x = 0.50

        sim.start()
        deadline = time.monotonic() + 6.0
        got_cmd = False
        while time.monotonic() < deadline:
            policy.step()
            has_cmd, _, _, _, _, _ = sim.bridge.get_latest_command()
            vel = sim.bridge.get_latest_cmd_vel()
            if has_cmd and vel[0] == pytest.approx(0.50) and np.abs(sim.torques).max() > 0.0:
                got_cmd = True
                break
            time.sleep(0.02)

        assert got_cmd, "Headless SsrSim2SimSimulator did not receive policy commands & apply torques"
        assert sim.torques.shape == (NUM_TOTAL_JOINTS,)
        assert np.isfinite(sim.mj_data.qpos).all() and np.isfinite(sim.mj_data.qvel).all()
    finally:
        if policy is not None:
            policy.close()
        if sim is not None:
            sim.stop()
        if rclpy.ok(context=ctx):
            rclpy.shutdown(context=ctx)
