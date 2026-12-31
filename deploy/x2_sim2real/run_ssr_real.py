#!/usr/bin/env python3
"""AgiBot X2 Ultra Head-Camera SSR 50 Hz Sim2Real Deployment Runner.

Standalone runtime with zero dependency on ``ssr_mjlab``, ``mujoco``, or ``rclpy``.
Communicates with the robot exclusively through the compiled C++17 ``_ssr_x2_real``
extension (AimDK 31-DoF state/command + Pelvis IMU + 60 Hz head depth + ROS /joy).

Usage:
  1. Dry-run preflight (act=False, zero /command publishers):
       python3 run_ssr_real.py --dry-run
  2. Live deployment (robot supported on gantry, E-stop in hand; starts in PASSIVE_DEFAULT):
       python3 run_ssr_real.py
  3. Live deployment with circular flight log saved on exit:
       python3 run_ssr_real.py --record
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from enum import Enum
import logging
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

# Ensure local modules resolve even when PYTHONPATH=""
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from flight_recorder import CircularFlightRecorder
from joy_controller import (
    DEFAULT_COMBINATION_INIT_BUTTONS,
    DEFAULT_TRIGGERS,
    KEYBOARD_GUIDE,
    InputTick,
    KeyboardController,
    RosJoyController,
    VelocityConfig,
)
from ssr_policy import SsrHeadOnnxPolicy, projected_gravity_b, robot_tilt_rad
from x2_constants import (
    CONTROL_DT,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    DEPTH_SIZE,
    FULL_JOINT_NAMES,
    HAL_ARM_JOINT_NAMES,
    HAL_HEAD_JOINT_NAMES,
    HAL_LEG_JOINT_NAMES,
    HAL_WAIST_JOINT_NAMES,
    HEAD_PITCH_IDX,
    HEAD_YAW_IDX,
    HOME_KEYFRAME_31,
    NUM_ACTIONS,
    NUM_FULL_JOINTS,
    POS_LOWER_31,
    POS_UPPER_31,
    ZERO_CMD_EPS,
    resolve_gains,
)

logger = logging.getLogger("ssr_x2_real")


class ControlMode(str, Enum):
    PASSIVE_DEFAULT = "PASSIVE_DEFAULT"
    DAMPING_DEFAULT = "DAMPING_DEFAULT"
    JOINT_DEFAULT = "JOINT_DEFAULT"
    RL_DEFAULT = "RL_DEFAULT"


MODE_TO_ID: dict[ControlMode, int] = {
    ControlMode.PASSIVE_DEFAULT: 0,
    ControlMode.DAMPING_DEFAULT: 1,
    ControlMode.JOINT_DEFAULT: 2,
    ControlMode.RL_DEFAULT: 3,
}

MODE_COMMANDS: dict[str, ControlMode] = {
    f"[{mode.value}]": mode for mode in ControlMode
}


@dataclass
class RuntimeConfig:
    """Resolved runtime configuration loaded from YAML + CLI overrides."""

    model_path: Path = _HERE / "policy.onnx"
    act: bool = True
    node_name: str = "ssr_x2_real_controller"
    domain_id: int = -1

    control_dt: float = CONTROL_DT
    publish_dt: float = 0.002
    startup_state_timeout: float = 10.0
    state_timeout: float = 0.1
    state_damping_timeout: float = 0.5
    command_timeout: float = 0.1
    command_damping_timeout: float = 0.5
    default_damping: float = 5.0
    shutdown_publish_duration: float = 0.2

    joint_default_duration: float = 1.5
    rl_entry_max_tilt_rad: float = 0.5
    fall_tilt_threshold_rad: float = 1.0
    depth_watchdog_timeout_s: float = 0.25

    leg_state_topic: str = "/aima/hal/joint/leg/state"
    waist_state_topic: str = "/aima/hal/joint/waist/state"
    arm_state_topic: str = "/aima/hal/joint/arm/state"
    head_state_topic: str = "/aima/hal/joint/head/state"
    leg_command_topic: str = "/aima/hal/joint/leg/command"
    waist_command_topic: str = "/aima/hal/joint/waist/command"
    arm_command_topic: str = "/aima/hal/joint/arm/command"
    head_command_topic: str = "/aima/hal/joint/head/command"
    imu_topic: str = "/aima/hal/imu/torso/state"
    depth_topic: str = "/aima/hal/sensor/rgbd_head_front/depth_image"
    joy_topic: str = "/joy"

    depth_target_size: int = DEPTH_SIZE
    depth_near_clip: float = DEPTH_MIN_M
    depth_far_clip: float = DEPTH_MAX_M
    rotate_depth_180: bool = True

    input_mode: str = "joy"  # "joy" or "keyboard"
    joy_profile: str = "ps5_bluetooth_jetson"
    joy_timeout_s: float = 0.5
    joy_queue_capacity: int = 64
    triggers: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TRIGGERS))
    combination_init_buttons: tuple[str, ...] = DEFAULT_COMBINATION_INIT_BUTTONS
    velocity: VelocityConfig = field(default_factory=VelocityConfig)

    kp_scale: float = 1.0
    kd_scale: float = 1.0
    kp_overrides: dict[str, float] = field(default_factory=dict)
    kd_overrides: dict[str, float] = field(default_factory=dict)

    ort_intra_threads: int = 4
    ort_inter_threads: int = 1
    ort_allow_spinning: bool = False
    ort_warmup_runs: int = 10

    status_hz: float = 5.0
    record: bool = False
    record_dir: Path = _HERE / "logs"
    record_steps: int = 15000


def load_yaml_config(config_path: Path) -> RuntimeConfig:
    """Load ``x2_head_real.yaml`` into a ``RuntimeConfig``."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load YAML configs. Install with: pip install pyyaml"
        ) from exc

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level YAML config must be a mapping: {config_path}")

    cfg = RuntimeConfig()
    base_dir = config_path.parent.parent if config_path.parent.name == "config" else config_path.parent

    if "model_path" in raw and raw["model_path"]:
        mp = Path(str(raw["model_path"]))
        if mp.is_absolute():
            cfg.model_path = mp
        elif (base_dir / mp).exists():
            cfg.model_path = base_dir / mp
        else:
            cfg.model_path = _HERE / mp

    ros = raw.get("ros", {}) or {}
    cfg.node_name = str(ros.get("node_name", cfg.node_name))
    cfg.domain_id = int(ros.get("domain_id", cfg.domain_id))
    topics = ros.get("topics", {}) or {}
    for attr in (
        "leg_state_topic",
        "waist_state_topic",
        "arm_state_topic",
        "head_state_topic",
        "leg_command_topic",
        "waist_command_topic",
        "arm_command_topic",
        "head_command_topic",
        "imu_topic",
        "depth_topic",
        "joy_topic",
    ):
        if attr in topics:
            setattr(cfg, attr, str(topics[attr]))

    timing = raw.get("timing", {}) or {}
    cfg.control_dt = float(timing.get("control_dt", cfg.control_dt))
    cfg.publish_dt = float(timing.get("publish_dt", cfg.publish_dt))
    cfg.startup_state_timeout = float(timing.get("startup_state_timeout", cfg.startup_state_timeout))
    cfg.joint_default_duration = float(timing.get("joint_default_duration", cfg.joint_default_duration))
    cfg.status_hz = float(timing.get("status_hz", cfg.status_hz))

    safety = raw.get("safety", {}) or {}
    cfg.state_timeout = float(safety.get("state_timeout", cfg.state_timeout))
    cfg.state_damping_timeout = float(safety.get("state_damping_timeout", cfg.state_damping_timeout))
    cfg.command_timeout = float(safety.get("command_timeout", cfg.command_timeout))
    cfg.command_damping_timeout = float(safety.get("command_damping_timeout", cfg.command_damping_timeout))
    cfg.default_damping = float(safety.get("default_damping", cfg.default_damping))
    cfg.shutdown_publish_duration = float(
        safety.get("shutdown_publish_duration", cfg.shutdown_publish_duration)
    )
    cfg.rl_entry_max_tilt_rad = float(safety.get("rl_entry_max_tilt_rad", cfg.rl_entry_max_tilt_rad))
    cfg.fall_tilt_threshold_rad = float(safety.get("fall_tilt_threshold_rad", cfg.fall_tilt_threshold_rad))
    cfg.depth_watchdog_timeout_s = float(
        safety.get("depth_watchdog_timeout_s", cfg.depth_watchdog_timeout_s)
    )

    depth = raw.get("depth", {}) or {}
    cfg.depth_target_size = int(depth.get("target_size", cfg.depth_target_size))
    if cfg.depth_target_size != DEPTH_SIZE:
        raise ValueError(
            f"Unsupported depth.target_size={cfg.depth_target_size}; SSR ONNX expects {DEPTH_SIZE}"
        )
    cfg.depth_near_clip = float(depth.get("near_clip_m", cfg.depth_near_clip))
    cfg.depth_far_clip = float(depth.get("far_clip_m", cfg.depth_far_clip))
    cfg.rotate_depth_180 = bool(depth.get("rotate_180", cfg.rotate_depth_180))

    gains = raw.get("gains", {}) or {}
    cfg.kp_scale = float(gains.get("kp_scale", cfg.kp_scale))
    cfg.kd_scale = float(gains.get("kd_scale", cfg.kd_scale))
    cfg.kp_overrides = {str(k): float(v) for k, v in (gains.get("kp_overrides") or {}).items()}
    cfg.kd_overrides = {str(k): float(v) for k, v in (gains.get("kd_overrides") or {}).items()}

    joy = raw.get("joystick", {}) or {}
    cfg.joy_profile = str(joy.get("profile", cfg.joy_profile))
    cfg.joy_timeout_s = float(joy.get("timeout_s", cfg.joy_timeout_s))
    cfg.joy_queue_capacity = int(joy.get("queue_capacity", cfg.joy_queue_capacity))
    if "triggers" in joy and joy["triggers"]:
        cfg.triggers = {str(k): str(v) for k, v in joy["triggers"].items()}
    if "combination_init_buttons" in joy and joy["combination_init_buttons"] is not None:
        cfg.combination_init_buttons = tuple(str(b) for b in joy["combination_init_buttons"])

    vel = raw.get("velocity", {}) or {}
    cfg.velocity = VelocityConfig(
        vx_min=float(vel.get("vx_min", -0.5)),
        vx_max=float(vel.get("vx_max", 0.8)),
        vy_max=float(vel.get("vy_max", 0.3)),
        wz_max=float(vel.get("wz_max", 0.8)),
        deadzone=float(vel.get("deadzone", 0.08)),
        zero_cmd_eps=float(vel.get("zero_cmd_eps", ZERO_CMD_EPS)),
        command_decay=float(vel.get("command_decay", 0.95)),
    )

    ort_cfg = raw.get("onnxruntime", {}) or {}
    cfg.ort_intra_threads = int(ort_cfg.get("intra_op_threads", cfg.ort_intra_threads))
    cfg.ort_inter_threads = int(ort_cfg.get("inter_op_threads", cfg.ort_inter_threads))
    cfg.ort_allow_spinning = bool(ort_cfg.get("allow_spinning", cfg.ort_allow_spinning))
    cfg.ort_warmup_runs = int(ort_cfg.get("warmup_runs", cfg.ort_warmup_runs))

    rec = raw.get("recording", {}) or {}
    cfg.record_steps = int(rec.get("max_steps", cfg.record_steps))
    if "output_dir" in rec and rec["output_dir"]:
        od = Path(str(rec["output_dir"]))
        cfg.record_dir = od if od.is_absolute() else (base_dir / od)

    return cfg


def build_cpp_controller(cfg: RuntimeConfig, kp_31: np.ndarray, kd_31: np.ndarray) -> Any:
    """Construct the native C++17 ``_ssr_x2_real.SsrX2Controller``."""
    try:
        import _ssr_x2_real as native
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import _ssr_x2_real C++ extension. Run './build.sh' first."
        ) from exc

    c = native.ControllerConfig()
    c.act = bool(cfg.act)
    c.node_name = cfg.node_name
    c.domain_id = int(cfg.domain_id)
    c.control_dt = float(cfg.control_dt)
    c.publish_dt = float(cfg.publish_dt)
    c.state_timeout = float(cfg.state_timeout)
    c.state_damping_timeout = float(cfg.state_damping_timeout)
    c.command_timeout = float(cfg.command_timeout)
    c.command_damping_timeout = float(cfg.command_damping_timeout)
    c.shutdown_damping = float(cfg.default_damping)
    c.shutdown_publish_duration = float(cfg.shutdown_publish_duration)

    c.leg_state_topic = cfg.leg_state_topic
    c.waist_state_topic = cfg.waist_state_topic
    c.arm_state_topic = cfg.arm_state_topic
    c.head_state_topic = cfg.head_state_topic
    c.leg_command_topic = cfg.leg_command_topic
    c.waist_command_topic = cfg.waist_command_topic
    c.arm_command_topic = cfg.arm_command_topic
    c.head_command_topic = cfg.head_command_topic
    c.imu_topic = cfg.imu_topic
    c.depth_topic = cfg.depth_topic
    c.joy_topic = cfg.joy_topic

    c.depth_target_size = int(cfg.depth_target_size)
    c.depth_near_clip = float(cfg.depth_near_clip)
    c.depth_far_clip = float(cfg.depth_far_clip)
    c.rotate_depth_180 = bool(cfg.rotate_depth_180)

    c.enable_joy = cfg.input_mode == "joy"
    c.joy_queue_capacity = int(cfg.joy_queue_capacity)

    c.joint_names = list(FULL_JOINT_NAMES)
    c.leg_joint_names = list(HAL_LEG_JOINT_NAMES)
    c.waist_joint_names = list(HAL_WAIST_JOINT_NAMES)
    c.arm_joint_names = list(HAL_ARM_JOINT_NAMES)
    c.head_joint_names = list(HAL_HEAD_JOINT_NAMES)
    c.stiffness = kp_31.tolist()
    c.damping = kd_31.tolist()

    return native.SsrX2Controller(c)


def format_freshness_report(report: Any) -> str:
    parts: list[str] = []
    if "imu_missing" in report.reasons:
        parts.append("IMU never received")
    elif "imu_stale" in report.reasons:
        parts.append(f"IMU stale ({report.imu_age_sec:.3f}s)")
    if report.missing_joint_names:
        parts.append(f"missing joints ({len(report.missing_joint_names)}): {', '.join(report.missing_joint_names[:6])}")
    if report.stale_joint_names:
        parts.append(f"stale joints ({len(report.stale_joint_names)}): {', '.join(report.stale_joint_names[:6])}")
    return "; ".join(parts) if parts else "all required streams fresh"


def unpack_snapshot(raw: dict[str, Any]) -> dict[str, Any]:
    """Decode zero-copy ``py::bytes`` snapshot payloads into float32 NumPy arrays."""
    out = dict(raw)
    out["q"] = np.frombuffer(raw["q_bytes"], dtype=np.float32).reshape(NUM_FULL_JOINTS)
    out["dq"] = np.frombuffer(raw["dq_bytes"], dtype=np.float32).reshape(NUM_FULL_JOINTS)
    out["tau_est"] = np.frombuffer(raw["tau_est_bytes"], dtype=np.float32).reshape(NUM_FULL_JOINTS)
    out["quat_wxyz"] = np.frombuffer(raw["quat_bytes"], dtype=np.float32).reshape(4)
    out["ang_vel"] = np.frombuffer(raw["ang_vel_bytes"], dtype=np.float32).reshape(3)
    out["depth_norm"] = np.frombuffer(raw["depth_norm_bytes"], dtype=np.float32).reshape(
        DEPTH_SIZE, DEPTH_SIZE
    )
    return out


class SsrRealRuntime:
    """50 Hz four-mode deployment state machine and safety supervisor."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        controller: Any,
        policy: SsrHeadOnnxPolicy,
        *,
        joy_ctrl: RosJoyController | None = None,
        keyboard_ctrl: KeyboardController | None = None,
        recorder: CircularFlightRecorder | None = None,
    ) -> None:
        self.cfg = cfg
        self.controller = controller
        self.policy = policy
        self.joy_ctrl = joy_ctrl
        self.keyboard_ctrl = keyboard_ctrl
        self.recorder = recorder

        self.kp_31, self.kd_31 = resolve_gains(
            kp_scale=cfg.kp_scale,
            kd_scale=cfg.kd_scale,
            kp_overrides=cfg.kp_overrides,
            kd_overrides=cfg.kd_overrides,
        )
        self.joint_default_steps = max(1, round(cfg.joint_default_duration / cfg.control_dt))

        self.mode = ControlMode.PASSIVE_DEFAULT
        self._manual_mode_override: ControlMode | None = ControlMode.PASSIVE_DEFAULT
        self._joint_default_start: np.ndarray | None = None
        self._joint_default_step = 0
        self._joint_default_complete = False
        self.should_exit = False

        self._last_safety_state: str | None = None
        self._last_clamp_log_at = float("-inf")
        self._last_depth_warn_at = float("-inf")
        self._depth_stalled = False
        self._last_status_at = float("-inf")
        self.tick_count = 0

    def startup(self) -> None:
        """Warm up ONNX Runtime, run startup sensor check, and enter PASSIVE_DEFAULT."""
        warmup_ms = self.policy.warmup(runs=self.cfg.ort_warmup_runs)
        logger.info(
            "ONNX policy ready: %s (camera_preset=%s, warmup %d runs in %.1f ms)",
            self.cfg.model_path.name,
            self.policy.camera_preset,
            self.cfg.ort_warmup_runs,
            warmup_ms,
        )

        # Poll freshness in short Python slices so Ctrl-C (SIGINT) responds in < 50 ms
        deadline = time.monotonic() + max(0.0, float(self.cfg.startup_state_timeout))
        fresh = False
        while not self.should_exit:
            if self.controller.get_state_freshness_report(self.cfg.state_timeout).required_streams_fresh:
                fresh = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)

        if self.should_exit:
            return

        report = self.controller.get_state_freshness_report(self.cfg.state_timeout)
        if not fresh:
            detail = format_freshness_report(report)
            if self.cfg.act:
                raise RuntimeError(
                    f"Startup state check failed after {self.cfg.startup_state_timeout:.1f}s: {detail}"
                )
            logger.warning(
                "[DRY-RUN] Sensors not yet fresh after %.1fs (%s); continuing in dry-run.",
                self.cfg.startup_state_timeout,
                detail,
            )
        else:
            logger.info("Startup sensor check PASSED (all 31 joints + pelvis IMU fresh).")

        # Flush any /joy packets queued during startup warmup/self-check
        if self.joy_ctrl is not None:
            if hasattr(self.controller, "poll_joy"):
                self.controller.poll_joy()
            self.joy_ctrl.reset()

        self.mode = ControlMode.PASSIVE_DEFAULT
        self._manual_mode_override = ControlMode.PASSIVE_DEFAULT
        self.controller.set_passive()
        mode_tag = "LIVE (act=True)" if self.cfg.act else "DRY-RUN (act=False, ZERO publishers)"
        logger.warning(
            "X2 SSR ready [%s] in PASSIVE_DEFAULT. Use RB+B (DAMPING), RB+Y (JOINT_DEFAULT), RB+X (RL_DEFAULT), RB+A (PASSIVE).",
            mode_tag,
        )

    def _reset_input_velocity(self) -> None:
        if self.joy_ctrl is not None:
            self.joy_ctrl.reset_velocity()
        if self.keyboard_ctrl is not None:
            self.keyboard_ctrl.reset_velocity()

    def _log_preflight_snapshot(self, snap: dict[str, Any]) -> None:
        g_b = projected_gravity_b(snap["quat_wxyz"])
        tilt_deg = math.degrees(robot_tilt_rad(snap["quat_wxyz"]))
        max_q_err = float(np.max(np.abs(snap["q"] - HOME_KEYFRAME_31)))
        top_m = float(snap["depth_top_mean_m"])
        bot_m = float(snap["depth_bottom_mean_m"])
        upright_ok = top_m > bot_m
        head_yaw_deg = math.degrees(float(snap["q"][HEAD_YAW_IDX]))
        head_pitch_deg = math.degrees(float(snap["q"][HEAD_PITCH_IDX]))
        logger.warning(
            "RL_DEFAULT preflight: g_b=[%+.3f,%+.3f,%+.3f] tilt=%.2fdeg max|q-HOME|=%.3frad "
            "depth(age=%.0fms valid_min=%.2fm top=%.2fm bot=%.2fm upright_ok=%s inv=%.1f%%) "
            "head=(yaw=%+.2fdeg, pitch=%+.2fdeg)",
            g_b[0],
            g_b[1],
            g_b[2],
            tilt_deg,
            max_q_err,
            float(snap["depth_age_sec"]) * 1000.0,
            float(snap["depth_valid_min_m"]),
            top_m,
            bot_m,
            upright_ok,
            float(snap["depth_zero_invalid_ratio"]) * 100.0,
            head_yaw_deg,
            head_pitch_deg,
        )

    def _force_damping(self, reason: str) -> None:
        logger.error("Forcing DAMPING_DEFAULT: %s", reason)
        self._manual_mode_override = None
        self._joint_default_complete = False
        self._joint_default_start = None
        self._depth_stalled = False
        self._reset_input_velocity()
        self.policy.reset()
        self.mode = ControlMode.DAMPING_DEFAULT
        self.controller.set_damping(self.cfg.default_damping)

    def _enter_mode(self, requested: ControlMode, snap: dict[str, Any]) -> bool:
        if requested == self.mode:
            return True

        previous = self.mode
        if requested == ControlMode.JOINT_DEFAULT:
            report = self.controller.get_state_freshness_report(self.cfg.state_timeout)
            if not report.required_streams_fresh:
                logger.error(
                    "Rejected JOINT_DEFAULT: sensor state not fresh (%s)",
                    format_freshness_report(report),
                )
                return False
            self._joint_default_start = snap["q"].copy()
            self._joint_default_step = 0
            self._joint_default_complete = False
            self._depth_stalled = False
            self._reset_input_velocity()
            self.policy.reset()
            self.controller.set_gains(self.kp_31.tolist(), self.kd_31.tolist())
            self.controller.arm_position_control()
            self.mode = ControlMode.JOINT_DEFAULT
            self._manual_mode_override = ControlMode.JOINT_DEFAULT
            logger.warning("Mode: %s -> %s (1.5s linear ramp to HOME_KEYFRAME)", previous.value, requested.value)
            return True

        if requested == ControlMode.RL_DEFAULT:
            if not (self.mode == ControlMode.JOINT_DEFAULT and self._joint_default_complete):
                logger.error("Rejected RL_DEFAULT: JOINT_DEFAULT interpolation has not completed")
                return False
            report = self.controller.get_state_freshness_report(self.cfg.state_timeout)
            if not report.required_streams_fresh:
                logger.error(
                    "Rejected RL_DEFAULT: sensor state not fresh (%s)",
                    format_freshness_report(report),
                )
                return False
            try:
                tilt = robot_tilt_rad(snap["quat_wxyz"])
            except FloatingPointError as exc:
                logger.error("Rejected RL_DEFAULT: %s", exc)
                return False
            if tilt > self.cfg.rl_entry_max_tilt_rad:
                logger.error(
                    "Rejected RL_DEFAULT: robot tilt %.3f rad (%.1f deg) exceeds entry limit %.2f rad",
                    tilt,
                    math.degrees(tilt),
                    self.cfg.rl_entry_max_tilt_rad,
                )
                return False
            depth_age = float(snap["depth_age_sec"])
            if not bool(snap["depth_valid"]) or depth_age > self.cfg.depth_watchdog_timeout_s:
                logger.error(
                    "Rejected RL_DEFAULT: head depth not fresh (valid=%s, age=%.3fs > %.2fs)",
                    snap["depth_valid"],
                    depth_age,
                    self.cfg.depth_watchdog_timeout_s,
                )
                return False

            self._log_preflight_snapshot(snap)
            self.policy.reset()
            self._reset_input_velocity()
            self._depth_stalled = False
            self.controller.set_gains(self.kp_31.tolist(), self.kd_31.tolist())
            self.controller.arm_position_control()
            self.mode = ControlMode.RL_DEFAULT
            self._manual_mode_override = None
            logger.warning("Mode: %s -> %s", previous.value, requested.value)
            return True

        if requested == ControlMode.PASSIVE_DEFAULT:
            self._joint_default_complete = False
            self._joint_default_start = None
            self._depth_stalled = False
            self._reset_input_velocity()
            self.policy.reset()
            self.controller.set_passive()
            self.mode = ControlMode.PASSIVE_DEFAULT
            self._manual_mode_override = ControlMode.PASSIVE_DEFAULT
            logger.warning("Mode: %s -> %s", previous.value, requested.value)
            return True

        if requested == ControlMode.DAMPING_DEFAULT:
            self._joint_default_complete = False
            self._joint_default_start = None
            self._depth_stalled = False
            self._reset_input_velocity()
            self.policy.reset()
            self.controller.set_damping(self.cfg.default_damping)
            self.mode = ControlMode.DAMPING_DEFAULT
            self._manual_mode_override = None
            logger.warning("Mode: %s -> %s", previous.value, requested.value)
            return True

        return False

    def _poll_input(self) -> InputTick:
        if self.joy_ctrl is not None:
            return self.joy_ctrl.step(self.controller.poll_joy())
        if self.keyboard_ctrl is not None:
            return self.keyboard_ctrl.poll()
        return InputTick(vel_cmd=(0.0, 0.0, 0.0), commands=[], fresh=False, age_s=float("inf"))

    def _clamp_and_submit_target(self, target_31: np.ndarray) -> np.ndarray:
        target64 = np.asarray(target_31, dtype=np.float64).reshape(NUM_FULL_JOINTS)
        if not np.isfinite(target64).all():
            raise FloatingPointError("PD target contains non-finite values")
        clipped = np.clip(target64, POS_LOWER_31, POS_UPPER_31)
        clamped_idx = np.flatnonzero(clipped != target64)
        now = time.monotonic()
        if clamped_idx.size and now - self._last_clamp_log_at >= 1.0:
            details = ", ".join(
                f"{FULL_JOINT_NAMES[i]}={target64[i]:.3f}->{clipped[i]:.3f}"
                for i in clamped_idx[:6]
            )
            logger.warning("Clamped %d joint target(s) to SSR limits: %s", clamped_idx.size, details)
            self._last_clamp_log_at = now
        self.controller.step(clipped.tolist())
        return clipped.astype(np.float32, copy=False)

    def _check_cpp_safety(self, snap: dict[str, Any]) -> None:
        if not self.cfg.act:
            return
        safety = snap["safety"]
        state = str(safety["state"])
        if state != self._last_safety_state:
            if state == "HOLD":
                logger.warning("C++ AimDK safety HOLD entered: fault=%s", safety["fault"])
            elif state == "ACTIVE" and self._last_safety_state == "HOLD":
                logger.info("C++ AimDK safety HOLD recovered -> ACTIVE")
            self._last_safety_state = state

        if bool(safety["latched"]) and self.mode in (
            ControlMode.JOINT_DEFAULT,
            ControlMode.RL_DEFAULT,
        ):
            self._force_damping(f"C++ AimDK watchdog latched ({safety['fault']})")

    def _check_tilt_safety(self, snap: dict[str, Any]) -> None:
        if self.mode == ControlMode.DAMPING_DEFAULT:
            return
        if self.mode == self._manual_mode_override:
            return
        if not bool(snap["has_imu"]):
            if self.cfg.act:
                self._force_damping("IMU not received")
            return
        try:
            tilt = robot_tilt_rad(snap["quat_wxyz"])
        except FloatingPointError as exc:
            self._force_damping(str(exc))
            return
        if tilt > self.cfg.fall_tilt_threshold_rad:
            self._force_damping(
                f"robot tilt {tilt:.3f} rad ({math.degrees(tilt):.1f} deg) exceeds "
                f"{self.cfg.fall_tilt_threshold_rad:.2f} rad"
            )

    def _print_status_if_due(
        self,
        snap: dict[str, Any],
        cmd_vel: tuple[float, float, float],
        infer_ms: float,
        tick_ms: float,
    ) -> None:
        if self.cfg.status_hz <= 0.0:
            return
        now = time.monotonic()
        if now - self._last_status_at < (1.0 / self.cfg.status_hz):
            return
        self._last_status_at = now
        try:
            tilt_deg = math.degrees(robot_tilt_rad(snap["quat_wxyz"])) if snap["has_imu"] else float("nan")
        except FloatingPointError:
            tilt_deg = float("nan")
        d_age_ms = float(snap["depth_age_sec"]) * 1000.0 if snap["depth_valid"] else float("inf")
        upright = bool(snap["depth_top_mean_m"] > snap["depth_bottom_mean_m"]) if snap["depth_valid"] else False
        dry_tag = "[DRY] " if not self.cfg.act else ""
        stall_tag = " DEPTH_STALL!" if self._depth_stalled else ""
        safety_str = f"{snap['safety']['state']}/{snap['safety']['fault']}"
        print(
            f"\r{dry_tag}{self.mode.value:15s} | {safety_str:14s} | "
            f"u=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}) | "
            f"tilt={tilt_deg:4.1f}deg | "
            f"dep={d_age_ms:4.0f}ms min={float(snap['depth_valid_min_m']):.2f}m up={int(upright)} | "
            f"ort={infer_ms:4.2f}ms tick={tick_ms:4.2f}ms{stall_tag}   ",
            end="",
            flush=True,
        )

    def step_once(self) -> dict[str, Any]:
        """Execute a single 50 Hz control tick."""
        t0 = time.perf_counter()
        snap = unpack_snapshot(self.controller.snapshot())
        inp = self._poll_input()

        # 1. Sync C++ watchdog state FIRST (before operator commands so RB+Y recovery is not clobbered)
        self._check_cpp_safety(snap)

        # 2. Process discrete mode/shutdown commands
        if "[SHUTDOWN]" in inp.commands:
            self._force_damping("operator shutdown requested")
            self.should_exit = True
            return {"mode": self.mode, "tick_ms": (time.perf_counter() - t0) * 1000.0}

        for cmd_str in inp.commands:
            requested = MODE_COMMANDS.get(cmd_str)
            if requested is not None:
                self._enter_mode(requested, snap)

        # 3. Enforce tilt safety for the active mode
        self._check_tilt_safety(snap)

        cmd_vel = inp.vel_cmd if self.mode == ControlMode.RL_DEFAULT else (0.0, 0.0, 0.0)
        target_31 = snap["q"].copy()
        clipped_act_21 = np.zeros(NUM_ACTIONS, dtype=np.float32)
        infer_ms = 0.0

        try:
            if self.mode == ControlMode.PASSIVE_DEFAULT:
                self.controller.set_passive()
            elif self.mode == ControlMode.DAMPING_DEFAULT:
                self.controller.set_damping(self.cfg.default_damping)
            elif self.mode == ControlMode.JOINT_DEFAULT:
                if self._joint_default_start is None:
                    self._joint_default_start = snap["q"].copy()
                self._joint_default_step = min(
                    self._joint_default_step + 1, self.joint_default_steps
                )
                alpha = float(self._joint_default_step) / float(self.joint_default_steps)
                ramp_target = (1.0 - alpha) * self._joint_default_start + alpha * HOME_KEYFRAME_31
                target_31 = self._clamp_and_submit_target(ramp_target)
                if self._joint_default_step == self.joint_default_steps and not self._joint_default_complete:
                    self._joint_default_complete = True
                    print()
                    logger.warning("JOINT_DEFAULT interpolation complete; RL_DEFAULT is now enabled (press RB+X).")
            elif self.mode == ControlMode.RL_DEFAULT:
                # SSR depth watchdog: stall > 0.25s zeros velocity & holds last valid depth (no auto-damping).
                depth_age = float(snap["depth_age_sec"])
                depth_stale = (not bool(snap["depth_valid"])) or (
                    depth_age > self.cfg.depth_watchdog_timeout_s
                )
                if depth_stale:
                    cmd_vel = (0.0, 0.0, 0.0)
                    self._reset_input_velocity()
                    now_m = time.monotonic()
                    if not self._depth_stalled or now_m - self._last_depth_warn_at >= 1.0:
                        print()
                        logger.warning(
                            "Head depth stalled (valid=%s, age=%.3fs > %.2fs): zeroing velocity command and holding last valid depth (RB+B for damping).",
                            snap["depth_valid"],
                            depth_age,
                            self.cfg.depth_watchdog_timeout_s,
                        )
                        self._last_depth_warn_at = now_m
                    self._depth_stalled = True
                elif self._depth_stalled:
                    self._depth_stalled = False
                    print()
                    logger.info("Head depth recovered (age=%.0f ms); velocity control resumed.", depth_age * 1000.0)

                raw_target_31, clipped_act_21, infer_ms = self.policy.step_31(
                    quat_wxyz=snap["quat_wxyz"],
                    ang_vel_b=snap["ang_vel"],
                    cmd_vel=cmd_vel,
                    q_31=snap["q"],
                    dq_31=snap["dq"],
                    depth_36x36=snap["depth_norm"],
                )
                target_31 = self._clamp_and_submit_target(raw_target_31)
        except (FloatingPointError, RuntimeError, TypeError, ValueError) as exc:
            print()
            self._force_damping(str(exc))

        tick_ms = (time.perf_counter() - t0) * 1000.0
        self.tick_count += 1

        if self.recorder is not None:
            self.recorder.record(
                t_mono=time.monotonic(),
                mode_id=MODE_TO_ID[self.mode],
                cmd_vel=cmd_vel,
                quat_wxyz=snap["quat_wxyz"],
                ang_vel=snap["ang_vel"],
                q_31=snap["q"],
                dq_31=snap["dq"],
                q_target_31=target_31,
                clipped_action_21=clipped_act_21,
                depth_age_s=float(snap["depth_age_sec"]),
                depth_valid_min_m=float(snap["depth_valid_min_m"]),
                depth_zero_ratio=float(snap["depth_zero_invalid_ratio"]),
                depth_stall=self._depth_stalled,
                infer_ms=infer_ms,
                tick_ms=tick_ms,
            )

        self._print_status_if_due(snap, cmd_vel, infer_ms, tick_ms)
        return {
            "mode": self.mode,
            "cmd_vel": cmd_vel,
            "target_31": target_31,
            "clipped_action_21": clipped_act_21,
            "infer_ms": infer_ms,
            "tick_ms": tick_ms,
            "depth_stalled": self._depth_stalled,
        }

    def run_loop(self, *, max_ticks: int | None = None) -> None:
        """Run the paced 50 Hz loop until signal, shutdown trigger, or ``max_ticks``."""
        period = float(self.cfg.control_dt)
        next_tick = time.perf_counter()
        while not self.should_exit:
            if max_ticks is not None and self.tick_count >= max_ticks:
                break
            self.step_once()
            next_tick += period
            now = time.perf_counter()
            if next_tick < now:
                # Anti-burst pacing after any OS hiccup
                next_tick = now
            else:
                sleep_s = next_tick - now
                if sleep_s > 0.001:
                    time.sleep(sleep_s - 0.0005)
                while not self.should_exit and time.perf_counter() < next_tick:
                    pass
        print()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AgiBot X2 Ultra Head-Camera SSR 50 Hz Sim2Real Controller"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_HERE / "config" / "x2_head_real.yaml",
        help="Path to head-camera deployment YAML config.",
    )
    parser.add_argument("--model", type=Path, default=None, help="Override ONNX policy path.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Safe preflight mode: act=False (C++ creates ZERO /command publishers).",
    )
    parser.add_argument(
        "--input",
        choices=("joy", "keyboard"),
        default=None,
        help="Operator input source (default: joy).",
    )
    parser.add_argument("--joy-profile", type=str, default=None, help="Override /joy profile name.")
    parser.add_argument("--kp-scale", type=float, default=None, help="Global Kp scale multiplier.")
    parser.add_argument("--kd-scale", type=float, default=None, help="Global Kd scale multiplier.")
    parser.add_argument("--publish-dt", type=float, default=None, help="Override C++ publish_dt (s).")
    parser.add_argument("--domain-id", type=int, default=None, help="Override ROS_DOMAIN_ID (-1 inherits env).")
    parser.add_argument("--ort-threads", type=int, default=None, help="Override ORT intra-op threads.")
    parser.add_argument("--ort-spin", action="store_true", help="Enable ORT thread spinning.")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Enable opt-in circular flight recorder (.npz + metadata.json saved on exit).",
    )
    parser.add_argument("--record-dir", type=Path, default=None, help="Directory for --record outputs.")
    parser.add_argument("--record-steps", type=int, default=None, help="Ring buffer capacity (steps).")
    parser.add_argument("--max-ticks", type=int, default=None, help="Stop after N ticks (for testing).")
    parser.add_argument("--status-hz", type=float, default=None, help="Terminal status print rate (0 disables).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)

    if args.model is not None:
        cfg.model_path = args.model.resolve()
    if args.dry_run:
        cfg.act = False
    if args.input is not None:
        cfg.input_mode = args.input
    if args.joy_profile is not None:
        cfg.joy_profile = args.joy_profile
    if args.kp_scale is not None:
        cfg.kp_scale = float(args.kp_scale)
    if args.kd_scale is not None:
        cfg.kd_scale = float(args.kd_scale)
    if args.publish_dt is not None:
        cfg.publish_dt = float(args.publish_dt)
    if args.domain_id is not None:
        cfg.domain_id = int(args.domain_id)
    if args.ort_threads is not None:
        cfg.ort_intra_threads = int(args.ort_threads)
    if args.ort_spin:
        cfg.ort_allow_spinning = True
    if args.record:
        cfg.record = True
    if args.record_dir is not None:
        cfg.record_dir = args.record_dir
    if args.record_steps is not None:
        cfg.record_steps = int(args.record_steps)
    if args.status_hz is not None:
        cfg.status_hz = float(args.status_hz)

    kp_31, kd_31 = resolve_gains(
        kp_scale=cfg.kp_scale,
        kd_scale=cfg.kd_scale,
        kp_overrides=cfg.kp_overrides,
        kd_overrides=cfg.kd_overrides,
    )

    policy = SsrHeadOnnxPolicy(
        cfg.model_path,
        intra_op_threads=cfg.ort_intra_threads,
        inter_op_threads=cfg.ort_inter_threads,
        allow_spinning=cfg.ort_allow_spinning,
        require_head_preset=True,
    )
    joy_ctrl: RosJoyController | None = None
    keyboard_ctrl: KeyboardController | None = None
    if cfg.input_mode == "joy":
        joy_ctrl = RosJoyController(
            profile=cfg.joy_profile,
            timeout_s=cfg.joy_timeout_s,
            triggers=cfg.triggers,
            combination_init_buttons=cfg.combination_init_buttons,
            velocity_cfg=cfg.velocity,
        )
    else:
        keyboard_ctrl = KeyboardController(velocity_cfg=cfg.velocity)
        print(KEYBOARD_GUIDE)

    recorder = CircularFlightRecorder(max_steps=cfg.record_steps) if cfg.record else None
    controller = build_cpp_controller(cfg, kp_31, kd_31)
    received_signal: list[int] = []

    try:
        runtime = SsrRealRuntime(
            cfg,
            controller,
            policy,
            joy_ctrl=joy_ctrl,
            keyboard_ctrl=keyboard_ctrl,
            recorder=recorder,
        )

        # Signal handler must be strictly async-signal-safe (never call logging/print here).
        def _on_signal(signum: int, _frame: Any) -> None:
            received_signal.append(signum)
            runtime.should_exit = True

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        if keyboard_ctrl is not None:
            keyboard_ctrl.start()
        runtime.startup()
        if not runtime.should_exit:
            runtime.run_loop(max_ticks=args.max_ticks)
    finally:
        if received_signal:
            print()
            logger.warning("Received signal %d; initiating safe damping shutdown...", received_signal[0])
        if keyboard_ctrl is not None:
            keyboard_ctrl.stop()
        logger.info("Shutting down C++ AimDK controller (emitting damping if act=True)...")
        controller.shutdown()
        if recorder is not None and recorder.total_recorded > 0:
            npz_path, meta_path = recorder.save(
                cfg.record_dir,
                metadata={
                    "model_path": str(cfg.model_path),
                    "camera_preset": policy.camera_preset,
                    "act": cfg.act,
                    "kp_scale": cfg.kp_scale,
                    "kd_scale": cfg.kd_scale,
                    "publish_dt": cfg.publish_dt,
                },
            )
            logger.info("Saved flight log (%d steps): %s", recorder.total_recorded, npz_path)
            logger.info("Saved metadata: %s", meta_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
