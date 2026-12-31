"""ROS 2 AimDK bridge (aimdk_msgs + sensor_msgs), Xbox /joy publisher, and MuJoCo ElasticBand."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

import numpy as np

from ssr_mjlab.robots.x2_ultra.config import (
    ALL_JOINT_NAMES,
    CANONICAL_JOINT_NAMES,
    FIXED_JOINT_NAMES,
    NUM_ACTIONS,
    NUM_FIXED_JOINTS,
    NUM_TOTAL_JOINTS,
)
from ssr_mjlab.sim2sim.depth import DEPTH_CAMERA_NAME, meters_to_ros_image
from ssr_mjlab.sim2sim.scene import CourseModelInfo

logger = logging.getLogger(__name__)

# Canonical 21 policy joint groupings (preserved for policy observation/action consumers).
LEG_JOINT_NAMES: tuple[str, ...] = CANONICAL_JOINT_NAMES[0:12]
WAIST_JOINT_NAMES: tuple[str, ...] = CANONICAL_JOINT_NAMES[12:13]
ARM_JOINT_NAMES: tuple[str, ...] = CANONICAL_JOINT_NAMES[13:21]
HEAD_JOINT_NAMES: tuple[str, ...] = ()

JOINT_AREA_MAP: dict[str, tuple[str, ...]] = {
    "leg": LEG_JOINT_NAMES,
    "waist": WAIST_JOINT_NAMES,
    "arm": ARM_JOINT_NAMES,
    "head": HEAD_JOINT_NAMES,
}

# Full 31-DoF AimDK HAL joint groupings matching real X2 Ultra /aima/hal/joint/*/state & command.
ALL_WAIST_JOINT_NAMES: tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
)
ALL_ARM_JOINT_NAMES: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
)
ALL_HEAD_JOINT_NAMES: tuple[str, ...] = (
    "head_yaw_joint",
    "head_pitch_joint",
)
ALL_JOINT_AREA_MAP: dict[str, tuple[str, ...]] = {
    "leg": LEG_JOINT_NAMES,
    "waist": ALL_WAIST_JOINT_NAMES,
    "arm": ALL_ARM_JOINT_NAMES,
    "head": ALL_HEAD_JOINT_NAMES,
}

CANONICAL_JOINT_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_JOINT_NAMES)
}
FIXED_JOINT_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(FIXED_JOINT_NAMES)
}
ALL_JOINT_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(ALL_JOINT_NAMES)
}

DEFAULT_ROS_TOPICS: dict[str, str] = {
    "leg_state": "/aima/hal/joint/leg/state",
    "waist_state": "/aima/hal/joint/waist/state",
    "arm_state": "/aima/hal/joint/arm/state",
    "head_state": "/aima/hal/joint/head/state",
    "leg_command": "/aima/hal/joint/leg/command",
    "waist_command": "/aima/hal/joint/waist/command",
    "arm_command": "/aima/hal/joint/arm/command",
    "head_command": "/aima/hal/joint/head/command",
    "imu_state": "/aima/hal/imu/torso/state",
    "cmd_vel": "/aima/mc/locomotion/velocity",
    "depth_image": "/camera/depth/image_rect_raw",
    "joy": "/joy",
}

# Linux Xbox controller pygame indices (matching CReF-mjlab / xpad driver).
XBOX_AXIS_ID: dict[str, int] = {
    "LX": 0,
    "LY": 1,
    "LT": 2,
    "RX": 3,
    "RY": 4,
    "RT": 5,
}
XBOX_BUTTON_ORDER: tuple[str, ...] = (
    "A",
    "B",
    "X",
    "Y",
    "LB",
    "RB",
    "SELECT",
    "START",
    "XBOX",
    "LSB",
    "RSB",
)
XBOX_BUTTON_ID: dict[str, int] = {
    "A": 0,
    "B": 1,
    "X": 2,
    "Y": 3,
    "LB": 4,
    "RB": 5,
    "SELECT": 6,
    "START": 7,
    "XBOX": 8,
    "LSB": 9,
    "RSB": 10,
}


def mujoco_quat_to_ros_xyzw(quat_wxyz: np.ndarray) -> tuple[float, float, float, float]:
    """Convert MuJoCo quaternion ``[w, x, y, z]`` to ROS ``(x, y, z, w)``."""
    return (
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
        float(quat_wxyz[0]),
    )


def ros_xyzw_to_mujoco_wxyz(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert ROS quaternion ``(x, y, z, w)`` to MuJoCo ``[w, x, y, z]`` float32."""
    return np.array([float(w), float(x), float(y), float(z)], dtype=np.float32)


def pygame_xbox_to_ros_joy(
    axes_raw: dict[str, float],
    hat_xy: tuple[int, int],
    buttons_raw: dict[str, int],
) -> tuple[list[float], list[int]]:
    """Map Linux pygame Xbox readings into canonical ROS 2 ``joy_node`` ``(axes, buttons)``.

    Canonical ROS 2 ``joy_node`` Xbox convention:
      - ``axes[0]`` LX: +1 left, -1 right
      - ``axes[1]`` LY: +1 up, -1 down
      - ``axes[2]`` LT: +1 released, -1 fully pressed
      - ``axes[3]`` RX: +1 left, -1 right
      - ``axes[4]`` RY: +1 up, -1 down
      - ``axes[5]`` RT: +1 released, -1 fully pressed
      - ``axes[6]`` DX: +1 left, -1 right
      - ``axes[7]`` DY: +1 up, -1 down
      - ``buttons[0..10]``: A, B, X, Y, LB, RB, SELECT, START, XBOX, LSB, RSB
    """
    axes = [
        -float(axes_raw.get("LX", 0.0)),
        -float(axes_raw.get("LY", 0.0)),
        -float(axes_raw.get("LT", -1.0)),
        -float(axes_raw.get("RX", 0.0)),
        -float(axes_raw.get("RY", 0.0)),
        -float(axes_raw.get("RT", -1.0)),
        -float(hat_xy[0]),
        float(hat_xy[1]),
    ]
    buttons = [int(bool(buttons_raw.get(name, 0))) for name in XBOX_BUTTON_ORDER]
    return axes, buttons


def make_sensor_qos():
    """Return ROS 2 SensorDataQoS (BEST_EFFORT, KEEP_LAST(1), VOLATILE) matching AimDK."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )


def _sim_time_to_ros_stamp(sim_time_s: float):
    from builtin_interfaces.msg import Time

    sec = int(sim_time_s)
    nanosec = int(round((sim_time_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    stamp = Time()
    stamp.sec = max(0, sec)
    stamp.nanosec = max(0, nanosec)
    return stamp


class AimdkRos2Bridge:
    """ROS 2 Humble bridge publishing AimDK joint/IMU/depth/joy states and receiving commands."""

    def __init__(
        self,
        info: CourseModelInfo,
        ros_cfg: dict[str, Any] | None = None,
        *,
        node_name: str = "ssr_sim2sim_sim",
        domain_id: int | None = None,
        context=None,
    ) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from aimdk_msgs.msg import (
            JointCommandArray,
            JointStateArray,
            McLocomotionVelocity,
        )
        from sensor_msgs.msg import Image, Imu, Joy

        self.info = info
        self.num_motor = NUM_ACTIONS
        self._rclpy = rclpy
        self._context = context
        self._owns_rclpy_init = False
        if not rclpy.ok(context=context):
            init_kwargs: dict[str, Any] = {}
            if context is not None:
                init_kwargs["context"] = context
            if domain_id is not None:
                init_kwargs["domain_id"] = int(domain_id)
            rclpy.init(**init_kwargs)
            self._owns_rclpy_init = True

        topics = dict(DEFAULT_ROS_TOPICS)
        if ros_cfg and isinstance(ros_cfg.get("topics"), dict):
            topics.update(ros_cfg["topics"])
        self.topics = topics

        self.node = Node(node_name, context=context)
        qos = make_sensor_qos()

        # Publishers: Sim -> Policy
        self._state_pubs = {
            area: self.node.create_publisher(JointStateArray, topics[f"{area}_state"], qos)
            for area in JOINT_AREA_MAP
        }
        self._imu_pub = self.node.create_publisher(Imu, topics["imu_state"], qos)
        self._depth_pub = self.node.create_publisher(Image, topics["depth_image"], qos)
        self._joy_pub = self.node.create_publisher(Joy, topics["joy"], qos)

        # Latest command buffers (21 canonical policy joints + 10 PD-held fixed joints)
        self._cmd_lock = threading.Lock()
        self._has_cmd = False
        self._cmd_q = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self._cmd_dq = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self._cmd_tau = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self._cmd_kp = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self._cmd_kd = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self._has_fixed_cmd = np.zeros(NUM_FIXED_JOINTS, dtype=bool)
        self._fixed_cmd_q = np.zeros(NUM_FIXED_JOINTS, dtype=np.float64)
        self._fixed_cmd_dq = np.zeros(NUM_FIXED_JOINTS, dtype=np.float64)
        self._fixed_cmd_tau = np.zeros(NUM_FIXED_JOINTS, dtype=np.float64)
        self._fixed_cmd_kp = np.zeros(NUM_FIXED_JOINTS, dtype=np.float64)
        self._fixed_cmd_kd = np.zeros(NUM_FIXED_JOINTS, dtype=np.float64)
        self._cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Subscribers: Policy -> Sim
        self._cmd_subs = [
            self.node.create_subscription(
                JointCommandArray, topics[f"{area}_command"], self._on_joint_command, qos
            )
            for area in JOINT_AREA_MAP
        ]
        self._vel_sub = self.node.create_subscription(
            McLocomotionVelocity, topics["cmd_vel"], self._on_cmd_vel, qos
        )

        self._seq = 0
        self.joystick = None
        self._pygame = None

        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self.node)
        self._stop_event = threading.Event()
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name="ssr_sim_ros_spin", daemon=True
        )
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok(context=self._context):
            try:
                self._executor.spin_once(timeout_sec=0.005)
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning("ROS 2 bridge spin error: %s", exc)
                break

    def _on_joint_command(self, msg) -> None:
        if msg is None or not msg.joints:
            return
        with self._cmd_lock:
            updated = False
            for jcmd in msg.joints:
                name = str(jcmd.name)
                idx = CANONICAL_JOINT_INDEX.get(name)
                if idx is not None:
                    self._cmd_q[idx] = float(jcmd.position)
                    self._cmd_dq[idx] = float(jcmd.velocity)
                    self._cmd_tau[idx] = float(jcmd.effort)
                    self._cmd_kp[idx] = float(jcmd.stiffness)
                    self._cmd_kd[idx] = float(jcmd.damping)
                    updated = True
                    continue
                fidx = FIXED_JOINT_INDEX.get(name)
                if fidx is not None:
                    self._fixed_cmd_q[fidx] = float(jcmd.position)
                    self._fixed_cmd_dq[fidx] = float(jcmd.velocity)
                    self._fixed_cmd_tau[fidx] = float(jcmd.effort)
                    self._fixed_cmd_kp[fidx] = float(jcmd.stiffness)
                    self._fixed_cmd_kd[fidx] = float(jcmd.damping)
                    self._has_fixed_cmd[fidx] = True
            if updated:
                self._has_cmd = True

    def _on_cmd_vel(self, msg) -> None:
        if msg is None:
            return
        with self._cmd_lock:
            self._cmd_vel = (
                float(msg.forward_velocity),
                float(msg.lateral_velocity),
                float(msg.angular_velocity),
            )

    def get_latest_command(
        self,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._cmd_lock:
            return (
                self._has_cmd,
                self._cmd_q.copy(),
                self._cmd_dq.copy(),
                self._cmd_tau.copy(),
                self._cmd_kp.copy(),
                self._cmd_kd.copy(),
            )

    def get_latest_fixed_command(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._cmd_lock:
            return (
                self._has_fixed_cmd.copy(),
                self._fixed_cmd_q.copy(),
                self._fixed_cmd_dq.copy(),
                self._fixed_cmd_tau.copy(),
                self._fixed_cmd_kp.copy(),
                self._fixed_cmd_kd.copy(),
            )

    def get_latest_cmd_vel(self) -> tuple[float, float, float]:
        with self._cmd_lock:
            return self._cmd_vel

    def publish_low_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
        actuator_force: np.ndarray,
        sim_time_s: float,
    ) -> None:
        from aimdk_msgs.msg import JointState, JointStateArray
        from sensor_msgs.msg import Imu

        stamp = _sim_time_to_ros_stamp(sim_time_s)
        self._seq += 1
        seq = self._seq

        q_all = np.concatenate(
            [qpos[self.info.qpos_adr], qpos[self.info.fixed_qpos_adr]]
        )
        dq_all = np.concatenate(
            [qvel[self.info.dof_adr], qvel[self.info.fixed_dof_adr]]
        )
        tau_all = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float64)
        n_act = min(len(actuator_force), NUM_TOTAL_JOINTS)
        tau_all[:n_act] = actuator_force[:n_act]

        for area, joint_names in ALL_JOINT_AREA_MAP.items():
            msg = JointStateArray()
            msg.header.stamp = stamp
            msg.header.meas_stamp = stamp
            msg.header.frame_id = area
            msg.header.sequence = seq
            joints = []
            for name in joint_names:
                idx = ALL_JOINT_INDEX[name]
                js = JointState()
                js.name = name
                js.position = float(q_all[idx])
                js.velocity = float(dq_all[idx])
                js.effort = float(tau_all[idx])
                js.error_code = 0
                joints.append(js)
            msg.joints = joints
            self._state_pubs[area].publish(msg)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "pelvis"
        qx, qy, qz, qw = mujoco_quat_to_ros_xyzw(qpos[3:7])
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        imu.angular_velocity.x = float(qvel[3])
        imu.angular_velocity.y = float(qvel[4])
        imu.angular_velocity.z = float(qvel[5])
        imu.linear_acceleration.x = float(qacc[0])
        imu.linear_acceleration.y = float(qacc[1])
        imu.linear_acceleration.z = float(qacc[2])
        self._imu_pub.publish(imu)

    def publish_depth_meters(
        self,
        depth_m: np.ndarray,
        *,
        sim_time_s: float = 0.0,
        frame_id: str = DEPTH_CAMERA_NAME,
    ) -> None:
        stamp = _sim_time_to_ros_stamp(sim_time_s)
        msg = meters_to_ros_image(depth_m, stamp=stamp, frame_id=frame_id)
        self._depth_pub.publish(msg)

    def setup_joystick(self, device_id: int = 0, js_type: str = "xbox") -> bool:
        """Initialize optional Linux Xbox gamepad publisher; gracefully degrades if absent."""
        if js_type != "xbox" or not sys.platform.startswith("linux"):
            logger.warning(
                "Only Linux Xbox gamepad is mapped in run_sim (got js_type=%r on %s); "
                "disabling built-in joystick publisher (external ROS 2 joy_node still works).",
                js_type,
                sys.platform,
            )
            return False
        try:
            import pygame

            pygame.init()
            pygame.joystick.init()
            count = pygame.joystick.get_count()
            if count == 0 or device_id >= count:
                logger.warning(
                    "No Xbox gamepad detected at device_id=%d (found %d); continuing without "
                    "built-in /joy publisher (use --input keyboard or external joy_node).",
                    device_id,
                    count,
                )
                return False
            self._pygame = pygame
            self.joystick = pygame.joystick.Joystick(device_id)
            self.joystick.init()
            logger.info(
                "Connected Xbox gamepad [%d]: %s -> publishing ROS 2 %s",
                device_id,
                self.joystick.get_name(),
                self.topics["joy"],
            )
            return True
        except Exception as exc:
            logger.warning("Failed to initialize Xbox gamepad (%s); disabling /joy publisher.", exc)
            self.joystick = None
            return False

    def publish_joystick(self, sim_time_s: float = 0.0) -> None:
        if self.joystick is None or self._pygame is None:
            return
        from sensor_msgs.msg import Joy

        self._pygame.event.pump()
        num_axes = self.joystick.get_numaxes()
        axes_raw = {
            name: (self.joystick.get_axis(idx) if idx < num_axes else 0.0)
            for name, idx in XBOX_AXIS_ID.items()
        }
        hat = self.joystick.get_hat(0) if self.joystick.get_numhats() > 0 else (0, 0)
        num_buttons = self.joystick.get_numbuttons()
        buttons_raw = {
            name: (self.joystick.get_button(idx) if idx < num_buttons else 0)
            for name, idx in XBOX_BUTTON_ID.items()
        }
        axes, buttons = pygame_xbox_to_ros_joy(axes_raw, (int(hat[0]), int(hat[1])), buttons_raw)

        msg = Joy()
        msg.header.stamp = _sim_time_to_ros_stamp(sim_time_s)
        msg.header.frame_id = "joy"
        msg.axes = axes
        msg.buttons = buttons
        self._joy_pub.publish(msg)

    def close(self) -> None:
        self._stop_event.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        try:
            self._executor.remove_node(self.node)
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
        if self._owns_rclpy_init and self._rclpy.ok(context=self._context):
            try:
                self._rclpy.shutdown(context=self._context)
            except Exception:
                pass


class ElasticBand:
    """Virtual overhead gantry band (ref: unitree_mujoco / CReF-mjlab)."""

    def __init__(self) -> None:
        self.stiffness = 200.0
        self.damping = 100.0
        self.point = np.array([0.0, 0.0, 3.5], dtype=np.float64)
        self.length = 1.0
        self.enable = True
        self.video_recording = 0
        self.logger = logger

    def advance(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Compute spring-damper force from current position ``x`` and velocity ``dx``."""
        delta_x = self.point - x
        distance = float(np.linalg.norm(delta_x))
        if distance < 1e-8:
            return np.zeros(3, dtype=np.float64)
        direction = delta_x / distance
        vel = float(np.dot(dx, direction))
        return (self.stiffness * (distance - self.length) - self.damping * vel) * direction

    def key_callback(self, key: int) -> None:
        import glfw

        if key == glfw.KEY_7:
            self.length -= 0.1
        elif key == glfw.KEY_8:
            self.length += 0.1
        elif key == glfw.KEY_9:
            self.enable = not self.enable
            self.logger.info("Elastic band -> %s", "ENABLED" if self.enable else "RELEASED")
        elif key == glfw.KEY_R:
            self.logger.info(
                "Start recording video..."
                if self.video_recording == 0
                else "Stop recording video..."
            )
            self.video_recording = 1 - self.video_recording
        elif key == glfw.KEY_3:
            self.point[0] -= 0.25
        elif key == glfw.KEY_4:
            self.point[0] += 0.25
        elif key == glfw.KEY_5:
            self.point[1] -= 0.25
        elif key == glfw.KEY_6:
            self.point[1] += 0.25
