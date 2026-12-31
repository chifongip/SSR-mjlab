"""Standalone 50 Hz SSR sim2sim ONNX policy runner over ROS 2 (aimdk_msgs + sensor_msgs)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
import logging
from pathlib import Path
import select
import subprocess
import sys
import termios
import threading
import tty
from typing import Any

import numpy as np
import onnxruntime as ort

from ssr_mjlab.robots.x2_ultra.config import (
    ACTION_CLIP,
    DEFAULT_JOINT_POS,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    FIXED_JOINT_NAMES,
    JOINT_KD,
    JOINT_KP,
    JOINT_SCALE,
    NUM_ACTIONS,
    OBS_CLIP,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    OBS_SCALE_PREV_ACTION,
)
from ssr_mjlab.sim2sim.bridge import (
    ALL_JOINT_AREA_MAP,
    CANONICAL_JOINT_INDEX,
    DEFAULT_ROS_TOPICS,
    FIXED_JOINT_INDEX,
    JOINT_AREA_MAP,
    make_sensor_qos,
    ros_xyzw_to_mujoco_wxyz,
)
from ssr_mjlab.sim2sim.depth import (
    CROP_SIZE,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    ros_image_to_normalized_depth,
)
from ssr_mjlab.sim2sim.rate_limiter import RateLimiter
from ssr_mjlab.sim2sim.scene import quat_rotate_inverse

logger = logging.getLogger(__name__)


class ControlMode(Enum):
    """High-level policy execution state."""

    HOLD = auto()
    INIT = auto()
    POLICY = auto()


class PolicyCommand(Enum):
    """Discrete state & parameter commands from Xbox controller (/joy) or keyboard."""

    INIT = auto()
    START = auto()
    STOP = auto()
    STAND_TOGGLE = auto()
    ZERO_VELOCITY = auto()
    KP_UP = auto()
    KP_DOWN = auto()
    KP_UP_FINE = auto()
    KP_DOWN_FINE = auto()
    KP_RESET = auto()
    FIXED_X_UP = auto()
    FIXED_X_DOWN = auto()
    FIXED_X_TOGGLE = auto()


# Xbox controller combos matching CReF-mjlab / RPL-mjlab layout.
JOYSTICK_COMMANDS: dict[tuple[str, ...], PolicyCommand] = {
    ("A", "X"): PolicyCommand.INIT,
    ("start",): PolicyCommand.START,
    ("B", "Y"): PolicyCommand.STOP,
    ("R2",): PolicyCommand.STAND_TOGGLE,
    ("L2",): PolicyCommand.ZERO_VELOCITY,
    ("Y", "left"): PolicyCommand.KP_DOWN,
    ("Y", "right"): PolicyCommand.KP_UP,
    ("A", "left"): PolicyCommand.KP_DOWN_FINE,
    ("A", "right"): PolicyCommand.KP_UP_FINE,
    ("A", "Y"): PolicyCommand.KP_RESET,
    ("A", "B"): PolicyCommand.KP_RESET,
    ("A", "up"): PolicyCommand.FIXED_X_UP,
    ("A", "down"): PolicyCommand.FIXED_X_DOWN,
    ("L1", "R1"): PolicyCommand.FIXED_X_TOGGLE,
}

JOYSTICK_GUIDE = """\
SSR Xbox controls (ROS 2 /joy from run_sim or joy_node):
  A+X              - init pose (ramp to HOME_KEYFRAME & reset GRU/history)
  start            - start SSR policy
  B+Y              - stop policy (hold current pose & reset GRU/history)
  RT (R2)          - toggle stand / walk
  LT (L2)          - zero velocity & clear fixed-x
  left stick       - vx [-max_vx_bwd, +max_vx_fwd] m/s, vy [-max_vy, +max_vy] m/s
  right stick      - yaw rate [-max_wz, +max_wz] rad/s
  Y+left / Y+right - kp scale -/+ 0.10
  A+left / A+right - kp scale -/+ 0.01
  A+Y (or A+B)     - reset kp scale to 1.0
  A+up / A+down    - fixed forward speed +/- 0.1 m/s
  LB+RB (L1+R1)    - toggle fixed forward speed
MuJoCo window: 7/8 raise/lower elastic band, 9 releases it, 3-6 move anchor, R toggles video."""

KEYBOARD_GUIDE = """\
SSR keyboard controls (policy terminal):
  i       - init pose (ramp to HOME_KEYFRAME & reset GRU/history)
  ]       - start SSR policy
  o       - stop policy (hold current pose & reset GRU/history)
  =       - toggle stand / walk
  w / s   - forward/backward speed vx +/- 0.1 m/s
  a / d   - lateral speed vy +/- 0.1 m/s (left / right)
  q / e   - yaw rate wz +/- 0.1 rad/s (CCW / CW)
  z       - zero velocity
  Ctrl-C  - exit
MuJoCo window: 7/8 raise/lower elastic band, 9 releases it, 3-6 move anchor, R toggles video."""


def resolve_onnx_model(model_path: Path, tmp_dir: Path) -> Path:
    """Validate ``model_path``, auto-exporting ``.pt`` checkpoints via ``scripts/export_onnx.py``."""
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")
    if model_path.suffix.lower() != ".pt":
        return model_path

    repo_root = Path(__file__).resolve().parents[3]
    export_script = repo_root / "scripts" / "export_onnx.py"
    if not export_script.exists():
        raise SystemExit(
            f"'{model_path.name}' is a PyTorch checkpoint; export it to .onnx first:\n"
            f"  ./mjlab-env.sh run python scripts/export_onnx.py "
            f"--checkpoint {model_path} --output policy.onnx"
        )
    py_exe = repo_root / ".venv" / "bin" / "python"
    if not py_exe.exists():
        py_exe = Path(sys.executable)

    onnx_path = tmp_dir / f"{model_path.stem}.onnx"
    cmd = [
        str(py_exe),
        str(export_script),
        "--checkpoint",
        str(model_path),
        "--output",
        str(onnx_path),
    ]
    logger.info("Auto-exporting %s -> %s ...", model_path.name, onnx_path)
    subprocess.run(cmd, check=True)
    return onnx_path


def decode_ros_joy_xbox(
    axes: list[float] | tuple[float, ...],
    buttons: list[int] | tuple[int, ...],
) -> tuple[set[str], float, float, float]:
    """Decode canonical ROS 2 ``sensor_msgs/Joy`` Xbox packet into ``(pressed_buttons, lx, ly, rx)``."""

    def _btn(idx: int) -> bool:
        return idx < len(buttons) and bool(buttons[idx])

    def _ax(idx: int, default: float = 0.0) -> float:
        return float(axes[idx]) if idx < len(axes) else default

    pressed: set[str] = set()
    if _btn(0):
        pressed.add("A")
    if _btn(1):
        pressed.add("B")
    if _btn(2):
        pressed.add("X")
    if _btn(3):
        pressed.add("Y")
    if _btn(4):
        pressed.add("L1")
    if _btn(5):
        pressed.add("R1")
    if _btn(6):
        pressed.add("select")
    if _btn(7):
        pressed.add("start")

    # Canonical ROS 2 joy_node Xbox triggers rest at +1.0 (or 0.0 before first press) and go to -1.0.
    if _ax(2, 1.0) < -0.5:
        pressed.add("L2")
    if _ax(5, 1.0) < -0.5:
        pressed.add("R2")

    dx = _ax(6, 0.0)
    dy = _ax(7, 0.0)
    if dx > 0.5:
        pressed.add("left")
    elif dx < -0.5:
        pressed.add("right")
    if dy > 0.5:
        pressed.add("up")
    elif dy < -0.5:
        pressed.add("down")

    lx = _ax(0, 0.0)
    ly = _ax(1, 0.0)
    rx = _ax(3, 0.0)
    return pressed, lx, ly, rx


class SsrOnnxRunner:
    """Pure ONNX Runtime 50 Hz SSR inference wrapper with 5-frame history and GRU state."""

    def __init__(self, model_path: Path, *, action_delay: int = 0) -> None:
        if action_delay < 0:
            raise ValueError(f"action_delay must be >= 0, got {action_delay}")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        expected_inputs = {"proprio_history", "depth", "gru_h_in"}
        if set(inputs) != expected_inputs:
            raise ValueError(
                f"ONNX model {model_path} inputs {sorted(inputs)} do not match "
                f"SSR contract {sorted(expected_inputs)}"
            )
        outputs = {out.name for out in self.session.get_outputs()}
        expected_outputs = {"action_mean", "gru_h_out"}
        if not expected_outputs.issubset(outputs):
            raise ValueError(
                f"ONNX model {model_path} outputs {sorted(outputs)} missing "
                f"{sorted(expected_outputs)}"
            )

        self.history_len = int(inputs["proprio_history"].shape[1])
        self.gru_dim = int(inputs["gru_h_in"].shape[1])
        meta_map = self.session.get_modelmeta().custom_metadata_map or {}
        self.camera_preset: str | None = (
            str(meta_map["camera_preset"]) if "camera_preset" in meta_map else None
        )
        self.default_q = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
        self.action_scale = np.asarray(JOINT_SCALE, dtype=np.float32)
        self.cmd_scale = np.asarray(OBS_SCALE_CMD, dtype=np.float32)
        self.action_delay = int(action_delay)

        self.gru_h = np.zeros((1, self.gru_dim), dtype=np.float32)
        self.proprio_history = np.zeros((1, self.history_len, 72), dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self._action_queue: deque[np.ndarray] = deque(maxlen=self.action_delay + 1)
        self._history_initialized = False

    def reset(self) -> None:
        self.gru_h.fill(0.0)
        self.proprio_history.fill(0.0)
        self.last_action.fill(0.0)
        self._action_queue.clear()
        self._history_initialized = False

    def build_proprio(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_canon: np.ndarray,
        dq_canon: np.ndarray,
    ) -> np.ndarray:
        """Build SSR 72-D proprioception matching ``ssr_mjlab.tasks.observations``."""
        omega_b = np.asarray(base_ang_vel_b, dtype=np.float32) * float(OBS_SCALE_ANG_VEL)
        g_b = quat_rotate_inverse(base_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        cmd = np.asarray(cmd_vel, dtype=np.float32) * self.cmd_scale
        q_rel = (
            np.asarray(q_canon, dtype=np.float32) - self.default_q
        ) * float(OBS_SCALE_DOF_POS)
        dq = np.asarray(dq_canon, dtype=np.float32) * float(OBS_SCALE_DOF_VEL)
        prev_act = self.last_action * float(OBS_SCALE_PREV_ACTION)
        proprio = np.concatenate((omega_b, g_b, cmd, q_rel, dq, prev_act), axis=0)
        return np.clip(proprio, -float(OBS_CLIP), float(OBS_CLIP)).astype(np.float32, copy=False)

    def infer_target_q(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_canon: np.ndarray,
        dq_canon: np.ndarray,
        depth: np.ndarray,
    ) -> np.ndarray:
        """Push current proprioception, step ONNX policy, and return 21-DoF target positions."""
        proprio = self.build_proprio(base_quat_wxyz, base_ang_vel_b, cmd_vel, q_canon, dq_canon)
        if not self._history_initialized:
            self.proprio_history[0, :, :] = proprio[None, :]
            self._history_initialized = True
        else:
            if self.history_len > 1:
                self.proprio_history[:, :-1, :] = self.proprio_history[:, 1:, :]
            self.proprio_history[:, -1, :] = proprio

        depth_in = np.asarray(depth, dtype=np.float32).reshape(1, 1, CROP_SIZE, CROP_SIZE)
        action_mean, gru_h_out = self.session.run(
            ["action_mean", "gru_h_out"],
            {
                "proprio_history": self.proprio_history,
                "depth": depth_in,
                "gru_h_in": self.gru_h,
            },
        )
        self.gru_h = np.asarray(gru_h_out, dtype=np.float32)
        clipped = np.clip(action_mean[0], -float(ACTION_CLIP), float(ACTION_CLIP)).astype(
            np.float32, copy=False
        )
        self.last_action[:] = clipped

        if self.action_delay > 0:
            self._action_queue.append(clipped.copy())
            delayed = (
                self._action_queue[0]
                if len(self._action_queue) > self.action_delay
                else np.zeros_like(clipped)
            )
        else:
            delayed = clipped
        return (self.default_q + delayed * self.action_scale).astype(np.float32, copy=False)


@dataclass
class SsrSim2SimConfig:
    """Runtime configuration for ``SsrSim2SimPolicy``."""

    model_path: Path
    input_mode: str = "joystick"  # "joystick" or "keyboard"
    domain_id: int | None = None
    topics: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ROS_TOPICS))
    depth_required: bool = True
    near_clip: float = DEPTH_MIN_M
    far_clip: float = DEPTH_MAX_M
    rotate_depth_180: bool = False
    rl_rate: float = 50.0
    init_steps: int = 250
    action_delay: int = 0
    max_vx_fwd: float = 1.2
    max_vx_bwd: float = 1.0
    max_vy: float = 0.4
    max_wz: float = 1.2
    stick_deadzone: float = 0.05


class TerminalKeyboardReader:
    """Non-blocking single-character reader for Linux TTYs."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._old_settings = None

    def start(self) -> bool:
        if not sys.stdin.isatty():
            logger.warning("[Keyboard] stdin is not a TTY; keyboard input disabled.")
            return False
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return True

    def poll_keys(self) -> list[str]:
        if self._fd is None:
            return []
        keys: list[str] = []
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if not ch:
                break
            keys.append(ch)
        return keys

    def stop(self) -> None:
        if self._fd is not None and self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            self._fd = None
            self._old_settings = None


class SsrSim2SimPolicy:
    """Standalone 50 Hz SSR ONNX policy communicating over ROS 2 (aimdk_msgs + sensor_msgs)."""

    def __init__(
        self,
        config: SsrSim2SimConfig,
        *,
        connect_ros: bool = True,
        node_name: str = "ssr_sim2sim_policy",
        ros_context=None,
    ) -> None:
        self.config = config
        self.runner = SsrOnnxRunner(config.model_path, action_delay=config.action_delay)
        self.num_motors = NUM_ACTIONS
        self.q0_all = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
        self.kp_base = np.asarray(JOINT_KP, dtype=np.float32)
        self.kd_base = np.asarray(JOINT_KD, dtype=np.float32)
        self.kp_level: float = 1.0

        # Policy state machine & omnidirectional commands.
        self.mode = ControlMode.HOLD
        self.stand_mode = True
        self.init_step = 0
        self.init_start_q = self.q0_all.copy()
        self.lin_vel_x = 0.0
        self.lin_vel_y = 0.0
        self.ang_vel_z = 0.0
        self.fixed_x_speed = 0.0
        self.fixed_x_enabled = False

        # Latest robot state from ROS 2 AimDK topics.
        self._state_lock = threading.Lock()
        self._received_areas: set[str] = set()
        self._has_imu = False
        self._base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._base_ang_vel = np.zeros(3, dtype=np.float32)
        self._q_measured = self.q0_all.copy()
        self._dq_measured = np.zeros(NUM_ACTIONS, dtype=np.float32)

        # Latest depth frame from /camera/depth/image_rect_raw.
        self._depth_lock = threading.Lock()
        self._has_depth = False
        self._depth_norm = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)
        self._warned_missing_depth = False

        # Latest /joy packet.
        self._joy_lock = threading.Lock()
        self._joy_axes: list[float] = []
        self._joy_buttons: list[int] = []
        self._prev_combos: set[tuple[str, ...]] = set()

        # Optional ROS 2 transport (disable for offline unit tests).
        self._rclpy = None
        self._context = ros_context
        self._owns_rclpy_init = False
        self._node = None
        self._executor = None
        self._spin_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cmd_pubs: dict[str, Any] = {}
        self._vel_pub = None
        self._cmd_seq = 0
        if connect_ros:
            self._init_ros(node_name=node_name)

        self.rate = RateLimiter(config.rl_rate)
        self._keyboard: TerminalKeyboardReader | None = None

    # ------------------------------------------------------------------ ROS 2
    def _init_ros(self, *, node_name: str) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from aimdk_msgs.msg import (
            JointCommandArray,
            JointStateArray,
            McLocomotionVelocity,
        )
        from sensor_msgs.msg import Image, Imu, Joy

        self._rclpy = rclpy
        if not rclpy.ok(context=self._context):
            init_kwargs: dict[str, Any] = {}
            if self._context is not None:
                init_kwargs["context"] = self._context
            if self.config.domain_id is not None:
                init_kwargs["domain_id"] = int(self.config.domain_id)
            rclpy.init(**init_kwargs)
            self._owns_rclpy_init = True

        topics = dict(DEFAULT_ROS_TOPICS)
        topics.update(self.config.topics)

        self._node = Node(node_name, context=self._context)
        qos = make_sensor_qos()

        self._state_subs = [
            self._node.create_subscription(
                JointStateArray,
                topics[f"{area}_state"],
                lambda msg, a=area: self._on_joint_state(a, msg),
                qos,
            )
            for area in JOINT_AREA_MAP
        ]
        self._imu_sub = self._node.create_subscription(
            Imu, topics["imu_state"], self._on_imu, qos
        )
        self._depth_sub = self._node.create_subscription(
            Image, topics["depth_image"], self._on_depth, qos
        )
        self._joy_sub = self._node.create_subscription(
            Joy, topics["joy"], self._on_joy, qos
        )

        self._cmd_pubs = {
            area: self._node.create_publisher(JointCommandArray, topics[f"{area}_command"], qos)
            for area in JOINT_AREA_MAP
        }
        self._vel_pub = self._node.create_publisher(
            McLocomotionVelocity, topics["cmd_vel"], qos
        )

        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name="ssr_policy_ros_spin", daemon=True
        )
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        assert self._rclpy is not None and self._executor is not None
        while not self._stop_event.is_set() and self._rclpy.ok(context=self._context):
            try:
                self._executor.spin_once(timeout_sec=0.005)
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning("Policy ROS 2 spin error: %s", exc)
                break

    def _on_joint_state(self, area: str, msg) -> None:
        if msg is None:
            return
        with self._state_lock:
            for js in msg.joints:
                idx = CANONICAL_JOINT_INDEX.get(str(js.name))
                if idx is None:
                    continue
                self._q_measured[idx] = float(js.position)
                self._dq_measured[idx] = float(js.velocity)
            self._received_areas.add(area)

    def _on_imu(self, msg) -> None:
        if msg is None:
            return
        with self._state_lock:
            o = msg.orientation
            self._base_quat[:] = ros_xyzw_to_mujoco_wxyz(o.x, o.y, o.z, o.w)
            w = msg.angular_velocity
            self._base_ang_vel[:] = (float(w.x), float(w.y), float(w.z))
            self._has_imu = True

    def _on_depth(self, msg) -> None:
        if msg is None:
            return
        try:
            norm = ros_image_to_normalized_depth(
                msg,
                target_size=CROP_SIZE,
                near_clip=self.config.near_clip,
                far_clip=self.config.far_clip,
                rotate_180=self.config.rotate_depth_180,
            )
        except Exception as exc:
            logger.warning("Failed to decode depth image: %s", exc)
            return
        with self._depth_lock:
            self._depth_norm = norm
            self._has_depth = True
            self._warned_missing_depth = False

    def _on_joy(self, msg) -> None:
        if msg is None:
            return
        with self._joy_lock:
            self._joy_axes = [float(v) for v in msg.axes]
            self._joy_buttons = [int(v) for v in msg.buttons]

    def _snapshot_state(
        self,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._state_lock:
            ready = self._has_imu and {"leg", "waist", "arm"}.issubset(self._received_areas)
            return (
                ready,
                self._base_quat.copy(),
                self._base_ang_vel.copy(),
                self._q_measured.copy(),
                self._dq_measured.copy(),
            )

    def _snapshot_depth(self) -> tuple[bool, np.ndarray]:
        with self._depth_lock:
            return self._has_depth, self._depth_norm.copy()

    def reset_recurrent_state(self) -> None:
        self.runner.reset()

    # ---------------------------------------------------------------- control
    def _apply_deadzone(self, value: float) -> float:
        return 0.0 if abs(value) < self.config.stick_deadzone else value

    def handle_joy_packet(
        self,
        axes: list[float] | tuple[float, ...],
        buttons: list[int] | tuple[int, ...],
    ) -> list[PolicyCommand]:
        """Decode ROS 2 ``sensor_msgs/Joy`` Xbox axes/buttons and update commands."""
        pressed, lx, ly, rx = decode_ros_joy_xbox(axes, buttons)
        fired: list[PolicyCommand] = []
        active_combos: set[tuple[str, ...]] = set()
        for combo, cmd in JOYSTICK_COMMANDS.items():
            if all(btn in pressed for btn in combo):
                active_combos.add(combo)
                if combo not in self._prev_combos:
                    fired.append(cmd)
                    self.dispatch_command(cmd)
        self._prev_combos = active_combos

        if self.fixed_x_enabled:
            self.lin_vel_x = float(np.clip(self.fixed_x_speed, 0.0, self.config.max_vx_fwd))
        elif self.stand_mode:
            self.lin_vel_x = 0.0
        else:
            ly_dz = self._apply_deadzone(ly)
            raw_vx = ly_dz * (self.config.max_vx_fwd if ly_dz >= 0.0 else self.config.max_vx_bwd)
            self.lin_vel_x = float(
                np.clip(raw_vx, -self.config.max_vx_bwd, self.config.max_vx_fwd)
            )

        if self.stand_mode:
            self.lin_vel_y = 0.0
            self.ang_vel_z = 0.0
        else:
            raw_vy = self._apply_deadzone(lx) * self.config.max_vy
            self.lin_vel_y = float(np.clip(raw_vy, -self.config.max_vy, self.config.max_vy))
            raw_wz = self._apply_deadzone(rx) * self.config.max_wz
            self.ang_vel_z = float(np.clip(raw_wz, -self.config.max_wz, self.config.max_wz))

        return fired

    def handle_key(self, ch: str) -> None:
        """Handle a single terminal keyboard character."""
        key = ch.lower()
        if key == "i":
            self.dispatch_command(PolicyCommand.INIT)
        elif key == "]":
            self.dispatch_command(PolicyCommand.START)
        elif key == "o":
            self.dispatch_command(PolicyCommand.STOP)
        elif key == "=":
            self.dispatch_command(PolicyCommand.STAND_TOGGLE)
        elif key == "z":
            self.dispatch_command(PolicyCommand.ZERO_VELOCITY)
        elif key == "w":
            self.lin_vel_x = float(
                np.clip(
                    round(self.lin_vel_x + 0.1, 2),
                    -self.config.max_vx_bwd,
                    self.config.max_vx_fwd,
                )
            )
            self._log_cmd()
        elif key == "s":
            self.lin_vel_x = float(
                np.clip(
                    round(self.lin_vel_x - 0.1, 2),
                    -self.config.max_vx_bwd,
                    self.config.max_vx_fwd,
                )
            )
            self._log_cmd()
        elif key == "a":
            self.lin_vel_y = float(
                np.clip(round(self.lin_vel_y + 0.1, 2), -self.config.max_vy, self.config.max_vy)
            )
            self._log_cmd()
        elif key == "d":
            self.lin_vel_y = float(
                np.clip(round(self.lin_vel_y - 0.1, 2), -self.config.max_vy, self.config.max_vy)
            )
            self._log_cmd()
        elif key == "q":
            self.ang_vel_z = float(
                np.clip(round(self.ang_vel_z + 0.1, 2), -self.config.max_wz, self.config.max_wz)
            )
            self._log_cmd()
        elif key == "e":
            self.ang_vel_z = float(
                np.clip(round(self.ang_vel_z - 0.1, 2), -self.config.max_wz, self.config.max_wz)
            )
            self._log_cmd()

    def _log_cmd(self) -> None:
        logger.info(
            "cmd vx=%+.2f m/s, vy=%+.2f m/s, wz=%+.2f rad/s",
            self.lin_vel_x,
            self.lin_vel_y,
            self.ang_vel_z,
        )

    def dispatch_command(self, cmd: PolicyCommand) -> None:
        if cmd is PolicyCommand.INIT:
            with self._state_lock:
                self.init_start_q = self._q_measured.copy()
            self.init_step = 0
            self.mode = ControlMode.INIT
            self.stand_mode = True
            self.lin_vel_x = 0.0
            self.lin_vel_y = 0.0
            self.ang_vel_z = 0.0
            self.reset_recurrent_state()
            logger.info("Mode -> INIT (ramping to HOME_KEYFRAME, GRU/history reset)")
        elif cmd is PolicyCommand.START:
            self.mode = ControlMode.POLICY
            logger.info("Mode -> POLICY")
        elif cmd is PolicyCommand.STOP:
            self.mode = ControlMode.HOLD
            self.lin_vel_x = 0.0
            self.lin_vel_y = 0.0
            self.ang_vel_z = 0.0
            self.fixed_x_enabled = False
            self.reset_recurrent_state()
            logger.info("Mode -> HOLD (policy stopped, GRU/history reset)")
        elif cmd is PolicyCommand.STAND_TOGGLE:
            self.stand_mode = not self.stand_mode
            if self.stand_mode:
                self.lin_vel_x = 0.0
                self.lin_vel_y = 0.0
                self.ang_vel_z = 0.0
            logger.info("Locomotion -> %s", "STAND" if self.stand_mode else "WALK")
        elif cmd is PolicyCommand.ZERO_VELOCITY:
            self.lin_vel_x = 0.0
            self.lin_vel_y = 0.0
            self.ang_vel_z = 0.0
            self.fixed_x_enabled = False
            logger.info("Velocities zeroed")
        elif cmd is PolicyCommand.KP_UP:
            self.kp_level = min(2.0, round(self.kp_level + 0.1, 3))
            logger.info("kp_level = %.2f", self.kp_level)
        elif cmd is PolicyCommand.KP_DOWN:
            self.kp_level = max(0.1, round(self.kp_level - 0.1, 3))
            logger.info("kp_level = %.2f", self.kp_level)
        elif cmd is PolicyCommand.KP_UP_FINE:
            self.kp_level = min(2.0, round(self.kp_level + 0.01, 3))
            logger.info("kp_level = %.2f", self.kp_level)
        elif cmd is PolicyCommand.KP_DOWN_FINE:
            self.kp_level = max(0.1, round(self.kp_level - 0.01, 3))
            logger.info("kp_level = %.2f", self.kp_level)
        elif cmd is PolicyCommand.KP_RESET:
            self.kp_level = 1.0
            logger.info("kp_level reset to 1.00")
        elif cmd is PolicyCommand.FIXED_X_UP:
            self.fixed_x_speed = float(
                np.clip(round(self.fixed_x_speed + 0.1, 2), 0.0, self.config.max_vx_fwd)
            )
            logger.info(
                "fixed_x_speed = %+.2f m/s (%s)",
                self.fixed_x_speed,
                "on" if self.fixed_x_enabled else "off",
            )
        elif cmd is PolicyCommand.FIXED_X_DOWN:
            self.fixed_x_speed = float(
                np.clip(round(self.fixed_x_speed - 0.1, 2), 0.0, self.config.max_vx_fwd)
            )
            logger.info(
                "fixed_x_speed = %+.2f m/s (%s)",
                self.fixed_x_speed,
                "on" if self.fixed_x_enabled else "off",
            )
        elif cmd is PolicyCommand.FIXED_X_TOGGLE:
            self.fixed_x_enabled = not self.fixed_x_enabled
            logger.info(
                "fixed_x_speed = %+.2f m/s (%s)",
                self.fixed_x_speed,
                "on" if self.fixed_x_enabled else "off",
            )

    # ------------------------------------------------------- obs & inference
    def effective_velocity_command(self) -> tuple[float, float, float]:
        """Return active ``(vx, vy, wz)`` command fed to the policy."""
        if self.mode is not ControlMode.POLICY:
            return (0.0, 0.0, 0.0)
        vx = 0.0 if (self.stand_mode and not self.fixed_x_enabled) else self.lin_vel_x
        vy = 0.0 if self.stand_mode else self.lin_vel_y
        wz = 0.0 if self.stand_mode else self.ang_vel_z
        return (float(vx), float(vy), float(wz))

    def compute_command(
        self,
        base_quat: np.ndarray,
        base_ang_vel: np.ndarray,
        q_all: np.ndarray,
        dq_all: np.ndarray,
        depth: np.ndarray,
    ) -> np.ndarray:
        """Compute 21-DoF target joint positions according to the active ControlMode."""
        if self.mode is ControlMode.INIT:
            alpha = min(1.0, (self.init_step + 1) / max(1, self.config.init_steps))
            self.init_step = min(self.init_step + 1, self.config.init_steps)
            return (self.init_start_q + (self.q0_all - self.init_start_q) * alpha).astype(
                np.float32, copy=False
            )
        if self.mode is ControlMode.POLICY:
            return self.runner.infer_target_q(
                base_quat_wxyz=base_quat,
                base_ang_vel_b=base_ang_vel,
                cmd_vel=self.effective_velocity_command(),
                q_canon=q_all,
                dq_canon=dq_all,
                depth=depth,
            )
        return np.asarray(q_all, dtype=np.float32).copy()

    def _publish_commands(self, q_target: np.ndarray) -> None:
        if self._node is None or not self._cmd_pubs:
            return
        from aimdk_msgs.msg import JointCommand, JointCommandArray, McLocomotionVelocity

        stamp = self._node.get_clock().now().to_msg()
        self._cmd_seq += 1
        seq = self._cmd_seq
        kp = self.kp_base * self.kp_level
        kd = self.kd_base

        for area, joint_names in ALL_JOINT_AREA_MAP.items():
            msg = JointCommandArray()
            msg.header.stamp = stamp
            msg.header.meas_stamp = stamp
            msg.header.frame_id = area
            msg.header.sequence = seq
            cmds = []
            for name in joint_names:
                jc = JointCommand()
                jc.name = name
                jc.velocity = 0.0
                jc.effort = 0.0
                idx = CANONICAL_JOINT_INDEX.get(name)
                if idx is not None:
                    jc.position = float(q_target[idx])
                    jc.stiffness = float(kp[idx])
                    jc.damping = float(kd[idx])
                else:
                    fidx = FIXED_JOINT_INDEX[name]
                    jc.position = float(FIXED_DEFAULT_JOINT_POS[fidx])
                    jc.stiffness = float(FIXED_JOINT_KP[fidx])
                    jc.damping = float(FIXED_JOINT_KD[fidx])
                cmds.append(jc)
            msg.joints = cmds
            self._cmd_pubs[area].publish(msg)

        if self._vel_pub is not None:
            vx, vy, wz = self.effective_velocity_command()
            vel = McLocomotionVelocity()
            vel.header.stamp = stamp
            vel.header.meas_stamp = stamp
            vel.header.frame_id = "base_link"
            vel.header.sequence = seq
            vel.source = "ssr_sim2sim_policy"
            vel.forward_velocity = float(vx)
            vel.lateral_velocity = float(vy)
            vel.angular_velocity = float(wz)
            self._vel_pub.publish(vel)

    # ------------------------------------------------------------- main loop
    def step(self) -> bool:
        """Execute one 50 Hz policy tick; returns True if commands were published."""
        if self.config.input_mode == "joystick":
            with self._joy_lock:
                axes = list(self._joy_axes)
                buttons = list(self._joy_buttons)
            if axes or buttons:
                self.handle_joy_packet(axes, buttons)
        elif self._keyboard is not None:
            for ch in self._keyboard.poll_keys():
                self.handle_key(ch)

        ready, base_quat, base_ang_vel, q_all, dq_all = self._snapshot_state()
        if not ready:
            return False

        has_depth, depth = self._snapshot_depth()
        if self.mode is ControlMode.POLICY and self.config.depth_required and not has_depth:
            if not self._warned_missing_depth:
                logger.warning(
                    "Waiting for depth image on %s before stepping POLICY "
                    "(pass --allow-missing-depth to override).",
                    self.config.topics.get("depth_image", DEFAULT_ROS_TOPICS["depth_image"]),
                )
                self._warned_missing_depth = True
            return False

        q_target = self.compute_command(base_quat, base_ang_vel, q_all, dq_all, depth)
        self._publish_commands(q_target)
        return True

    def close(self) -> None:
        self._stop_event.set()
        if self._keyboard is not None:
            self._keyboard.stop()
            self._keyboard = None
        if self._spin_thread is not None and self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        if self._executor is not None and self._node is not None:
            try:
                self._executor.remove_node(self._node)
            except Exception:
                pass
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if (
            self._owns_rclpy_init
            and self._rclpy is not None
            and self._rclpy.ok(context=self._context)
        ):
            try:
                self._rclpy.shutdown(context=self._context)
            except Exception:
                pass

    def run(self) -> None:
        guide = JOYSTICK_GUIDE if self.config.input_mode == "joystick" else KEYBOARD_GUIDE
        for line in guide.splitlines():
            logger.info(line)
        if self.config.input_mode == "keyboard":
            self._keyboard = TerminalKeyboardReader()
            self._keyboard.start()
        try:
            while not self._stop_event.is_set():
                self.step()
                self.rate.sleep()
        except KeyboardInterrupt:
            logger.info("Policy stopped by user.")
        finally:
            self.close()
