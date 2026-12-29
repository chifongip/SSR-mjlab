"""Unit tests for SSR sim2sim ONNX runner, proprioception, state machine, Xbox /joy, & keyboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ssr_mjlab.robots.x2_ultra.config import (
    DEFAULT_JOINT_POS,
    JOINT_SCALE,
    NUM_ACTIONS,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD,
    OBS_SCALE_DOF_VEL,
)
from ssr_mjlab.sim2sim.policy import (
    ControlMode,
    PolicyCommand,
    SsrSim2SimConfig,
    SsrSim2SimPolicy,
)
from ssr_mjlab.sim2sim.scene import quat_rotate_inverse


def _make_offline_policy(onnx_path: Path, **kwargs) -> SsrSim2SimPolicy:
    return SsrSim2SimPolicy(
        SsrSim2SimConfig(model_path=onnx_path, **kwargs),
        connect_ros=False,
    )


def _joy_packet(
    *,
    lx: float = 0.0,
    ly: float = 0.0,
    lt: float = 1.0,
    rx: float = 0.0,
    ry: float = 0.0,
    rt: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
    pressed: tuple[str, ...] = (),
) -> tuple[list[float], list[int]]:
    btn_map = {"A": 0, "B": 1, "X": 2, "Y": 3, "L1": 4, "R1": 5, "select": 6, "start": 7}
    buttons = [0] * 11
    for name in pressed:
        if name == "L2":
            lt = -1.0
        elif name == "R2":
            rt = -1.0
        elif name == "left":
            dx = 1.0
        elif name == "right":
            dx = -1.0
        elif name == "up":
            dy = 1.0
        elif name == "down":
            dy = -1.0
        else:
            buttons[btn_map[name]] = 1
    axes = [lx, ly, lt, rx, ry, rt, dx, dy]
    return axes, buttons


def test_quat_rotate_inverse_identity_pitch_and_yaw() -> None:
    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    np.testing.assert_allclose(
        quat_rotate_inverse(np.array([1.0, 0.0, 0.0, 0.0]), g_world), g_world, atol=1e-6
    )

    # +90 deg pitch around +Y: world -Z aligns with body +X.
    q_pitch_90 = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0], dtype=np.float32)
    np.testing.assert_allclose(
        quat_rotate_inverse(q_pitch_90, g_world), np.array([1.0, 0.0, 0.0]), atol=1e-6
    )

    # +90 deg yaw around +Z: world +X maps to body -Y.
    q_yaw_90 = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float32)
    np.testing.assert_allclose(
        quat_rotate_inverse(q_yaw_90, np.array([1.0, 0.0, 0.0])),
        np.array([0.0, -1.0, 0.0]),
        atol=1e-6,
    )


def test_proprio_layout_history_gru_and_21dof_action_mapping(ssr_onnx_path: Path) -> None:
    policy = _make_offline_policy(ssr_onnx_path)
    policy.mode = ControlMode.POLICY
    policy.stand_mode = False
    policy.lin_vel_x = 0.8
    policy.lin_vel_y = -0.2
    policy.ang_vel_z = 0.4

    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ang_vel = np.array([0.4, -0.8, 1.2], dtype=np.float32)
    q_all = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32) + 0.05
    dq_all = np.full(NUM_ACTIONS, 2.0, dtype=np.float32)

    proprio = policy.runner.build_proprio(
        quat, ang_vel, policy.effective_velocity_command(), q_all, dq_all
    )
    assert proprio.shape == (72,) and proprio.dtype == np.float32
    np.testing.assert_allclose(proprio[0:3], ang_vel * OBS_SCALE_ANG_VEL, atol=1e-6)
    np.testing.assert_allclose(proprio[3:6], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(
        proprio[6:9], np.array([0.8, -0.2, 0.4]) * np.asarray(OBS_SCALE_CMD), atol=1e-6
    )
    np.testing.assert_allclose(proprio[9:30], np.full(21, 0.05), atol=1e-6)
    np.testing.assert_allclose(proprio[30:51], np.full(21, 2.0 * OBS_SCALE_DOF_VEL), atol=1e-6)
    np.testing.assert_allclose(proprio[51:72], np.zeros(21), atol=1e-6)

    depth = np.full((36, 36), 0.5, dtype=np.float32)
    q_target = policy.compute_command(quat, ang_vel, q_all, dq_all, depth)
    assert q_target.shape == (NUM_ACTIONS,)
    assert np.isfinite(q_target).all()
    np.testing.assert_allclose(
        q_target,
        np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
        + policy.runner.last_action * np.asarray(JOINT_SCALE, dtype=np.float32),
        atol=1e-6,
    )
    # First step backfills all 5 history frames with the initial proprioception.
    for h_idx in range(policy.runner.history_len):
        np.testing.assert_allclose(policy.runner.proprio_history[0, h_idx], proprio, atol=1e-6)
    assert np.abs(policy.runner.gru_h).sum() > 0.0

    # STOP resets GRU, history, last_action, and velocities.
    policy.dispatch_command(PolicyCommand.STOP)
    assert policy.mode is ControlMode.HOLD
    np.testing.assert_array_equal(policy.runner.gru_h, 0.0)
    np.testing.assert_array_equal(policy.runner.proprio_history, 0.0)
    np.testing.assert_array_equal(policy.runner.last_action, 0.0)
    assert policy.effective_velocity_command() == (0.0, 0.0, 0.0)


def test_init_ramp_and_action_delay(ssr_onnx_path: Path) -> None:
    policy = _make_offline_policy(ssr_onnx_path, init_steps=4, action_delay=1)
    q_start = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy._q_measured[:] = q_start
    policy.dispatch_command(PolicyCommand.INIT)
    assert policy.mode is ControlMode.INIT

    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    zero3 = np.zeros(3, dtype=np.float32)
    zero21 = np.zeros(NUM_ACTIONS, dtype=np.float32)
    depth = np.ones((36, 36), dtype=np.float32)

    for step in range(1, 5):
        q_cmd = policy.compute_command(quat, zero3, q_start, zero21, depth)
        expected = q_start + (policy.q0_all - q_start) * (step / 4.0)
        np.testing.assert_allclose(q_cmd, expected, atol=1e-6)

    # With action_delay=1, first POLICY step applies zero action -> exact q0_all.
    policy.dispatch_command(PolicyCommand.START)
    q_delayed_0 = policy.compute_command(quat, zero3, policy.q0_all, zero21, depth)
    np.testing.assert_allclose(q_delayed_0, policy.q0_all, atol=1e-6)
    first_action = policy.runner.last_action.copy()
    q_delayed_1 = policy.compute_command(quat, zero3, policy.q0_all, zero21, depth)
    np.testing.assert_allclose(
        q_delayed_1,
        policy.q0_all + first_action * np.asarray(JOINT_SCALE, dtype=np.float32),
        atol=1e-6,
    )


def test_xbox_joy_combos_and_omnidirectional_velocity(ssr_onnx_path: Path) -> None:
    policy = _make_offline_policy(ssr_onnx_path)

    # A+X triggers INIT once on rising edge.
    assert policy.handle_joy_packet(*_joy_packet(pressed=("A", "X"))) == [PolicyCommand.INIT]
    assert policy.mode is ControlMode.INIT
    assert policy.handle_joy_packet(*_joy_packet(pressed=("A", "X"))) == []

    # Start -> POLICY, RT (R2) -> WALK.
    assert policy.handle_joy_packet(*_joy_packet(pressed=("start",))) == [PolicyCommand.START]
    assert policy.mode is ControlMode.POLICY
    assert policy.stand_mode is True
    assert policy.handle_joy_packet(*_joy_packet(pressed=("R2",))) == [PolicyCommand.STAND_TOGGLE]
    assert policy.stand_mode is False

    # Forward + left strafe + left CCW yaw.
    policy.handle_joy_packet(*_joy_packet(ly=0.5, lx=0.5, rx=0.5))
    assert policy.lin_vel_x == pytest.approx(0.6)
    assert policy.lin_vel_y == pytest.approx(0.2)
    assert policy.ang_vel_z == pytest.approx(0.6)

    # Backward + right strafe + right CW yaw.
    policy.handle_joy_packet(*_joy_packet(ly=-0.8, lx=-1.0, rx=-0.5))
    assert policy.lin_vel_x == pytest.approx(-0.8)
    assert policy.lin_vel_y == pytest.approx(-0.4)
    assert policy.ang_vel_z == pytest.approx(-0.6)

    # Deadzone suppresses small stick drift.
    policy.handle_joy_packet(*_joy_packet(ly=0.02, lx=-0.03, rx=0.04))
    assert (policy.lin_vel_x, policy.lin_vel_y, policy.ang_vel_z) == (0.0, 0.0, 0.0)

    # Fixed forward speed (A+up x3 then L1+R1).
    for _ in range(3):
        policy.handle_joy_packet(*_joy_packet(pressed=("A", "up")))
        policy.handle_joy_packet(*_joy_packet())
    policy.handle_joy_packet(*_joy_packet(pressed=("L1", "R1")))
    assert policy.fixed_x_enabled is True
    assert policy.lin_vel_x == pytest.approx(0.3)

    # KP tuning: Y+right (+0.10), A+right (+0.01), A+Y (reset to 1.0).
    policy.handle_joy_packet(*_joy_packet(pressed=("Y", "right")))
    assert policy.kp_level == pytest.approx(1.10)
    policy.handle_joy_packet(*_joy_packet(pressed=("A", "right")))
    assert policy.kp_level == pytest.approx(1.11)
    policy.handle_joy_packet(*_joy_packet(pressed=("A", "Y")))
    assert policy.kp_level == pytest.approx(1.00)

    # LT (L2) zeros velocity and disables fixed-x.
    policy.handle_joy_packet(*_joy_packet(pressed=("L2",)))
    assert policy.fixed_x_enabled is False
    assert (policy.lin_vel_x, policy.lin_vel_y, policy.ang_vel_z) == (0.0, 0.0, 0.0)


def test_keyboard_omnidirectional_controls(ssr_onnx_path: Path) -> None:
    policy = _make_offline_policy(ssr_onnx_path)

    policy.handle_key("i")
    assert policy.mode is ControlMode.INIT
    policy.handle_key("]")
    assert policy.mode is ControlMode.POLICY
    policy.handle_key("=")
    assert policy.stand_mode is False

    policy.handle_key("w")
    policy.handle_key("w")
    policy.handle_key("a")
    policy.handle_key("q")
    assert policy.effective_velocity_command() == pytest.approx((0.2, 0.1, 0.1))

    policy.handle_key("s")
    policy.handle_key("s")
    policy.handle_key("s")
    policy.handle_key("d")
    policy.handle_key("d")
    policy.handle_key("e")
    policy.handle_key("e")
    assert policy.effective_velocity_command() == pytest.approx((-0.1, -0.1, -0.1))

    policy.handle_key("z")
    assert policy.effective_velocity_command() == (0.0, 0.0, 0.0)
    policy.handle_key("o")
    assert policy.mode is ControlMode.HOLD
