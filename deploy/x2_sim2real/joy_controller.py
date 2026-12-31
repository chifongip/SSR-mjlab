"""ROS 2 /joy translator, chord trigger processor, velocity command filter, and keyboard fallback.

Implements the five battle-tested joystick profiles from RoboJuDo-Plus (defaulting to
``ps5_bluetooth_jetson``) with chord-protected mode triggers (``RB+A/B/Y/X``), exact REP-103
stick velocity signs (forward +vx, left +vy, CCW +wz), bidirectional SSR ``zero_cmd_eps``
enforcement (no out-of-distribution 0 < ||u||_2 <= 0.15 commands), smooth stick-release decay,
and immediate zeroing on disconnect.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from numbers import Real
import select
import sys
import termios
import time
import tty
from typing import Any, Mapping, Sequence

import numpy as np

from x2_constants import ZERO_CMD_EPS

logger = logging.getLogger(__name__)

AXIS_NAMES: tuple[str, ...] = ("LeftX", "LeftY", "RightX", "RightY", "LT", "RT")

BUTTON_MAPS: dict[str, dict[int, str]] = {
    "xbox": {
        0: "A",
        1: "B",
        2: "X",
        3: "Y",
        4: "LB",
        5: "RB",
        6: "Back",
        7: "Start",
        8: "Xbox",
        9: "L",
        10: "R",
    },
    "xbox_bluetooth": {
        0: "A",
        1: "B",
        3: "X",
        4: "Y",
        6: "LB",
        7: "RB",
        11: "Start",
        13: "L",
        14: "R",
        15: "Back",
    },
    "ps5": {
        0: "A",
        1: "B",
        2: "Y",
        3: "X",
        4: "LB",
        5: "RB",
        6: "LT",
        7: "RT",
        8: "Back",
        9: "Start",
        10: "Xbox",
        11: "L",
        12: "R",
    },
    "ps5_bluetooth": {
        0: "A",
        1: "B",
        2: "Y",
        3: "X",
        4: "LB",
        5: "RB",
        6: "LT",
        7: "RT",
        8: "Back",
        9: "Start",
        10: "Xbox",
        11: "L",
        12: "R",
    },
    "ps5_bluetooth_jetson": {
        0: "A",      # Cross
        1: "B",      # Circle
        2: "X",      # Square
        3: "Y",      # Triangle
        4: "Back",   # Create
        6: "Start",  # Options
        7: "L",      # L3
        8: "R",      # R3
        9: "LB",     # L1
        10: "RB",    # R1
    },
}

DPAD_BUTTON_MAPS: dict[str, dict[int, str]] = {
    "ps5_bluetooth_jetson": {11: "Up", 12: "Down", 13: "Left", 14: "Right"},
}

# ROS joy_node sends Left=+1, Right=-1 on horizontal sticks; normalize to Right=+1 here
# so all profiles share the exact same canonical axis convention as RoboJuDo-Plus.
AXIS_SIGNS: dict[str, dict[str, float]] = {
    profile: {"LeftX": -1.0, "LeftY": 1.0, "RightX": -1.0, "RightY": 1.0}
    for profile in BUTTON_MAPS
}

AXIS_MAPS: dict[str, dict[str, int]] = {
    "xbox": {"LeftX": 0, "LeftY": 1, "LT": 2, "RightX": 3, "RightY": 4, "RT": 5, "DPadX": 6, "DPadY": 7},
    "xbox_bluetooth": {
        "LeftX": 0, "LeftY": 1, "RightX": 2, "RightY": 3, "RT": 4, "LT": 5, "DPadX": 6, "DPadY": 7
    },
    "ps5": {"LeftX": 0, "LeftY": 1, "LT": 2, "RightX": 3, "RightY": 4, "RT": 5, "DPadX": 6, "DPadY": 7},
    "ps5_bluetooth": {
        "LeftX": 0, "LeftY": 1, "LT": 2, "RightX": 3, "RightY": 4, "RT": 5, "DPadX": 6, "DPadY": 7
    },
    "ps5_bluetooth_jetson": {"LeftX": 0, "LeftY": 1, "RightX": 2, "RightY": 3, "LT": 4, "RT": 5},
}

DEFAULT_TRIGGERS: dict[str, str] = {
    "RB+A": "[PASSIVE_DEFAULT]",
    "RB+B": "[DAMPING_DEFAULT]",
    "RB+Y": "[JOINT_DEFAULT]",
    "RB+X": "[RL_DEFAULT]",
}

DEFAULT_COMBINATION_INIT_BUTTONS: tuple[str, ...] = ("LB", "RB")


def neutral_axes() -> dict[str, float]:
    return {name: 0.0 for name in AXIS_NAMES}


@dataclass
class TranslationResult:
    axes: dict[str, float]
    events: list[dict[str, Any]]
    invalid_fields: list[str]


class RosJoyTranslator:
    """Translate raw ``sensor_msgs/Joy`` arrays into canonical button edges and axes."""

    def __init__(self, profile: str = "ps5_bluetooth_jetson") -> None:
        if profile not in BUTTON_MAPS:
            raise ValueError(
                f"Unsupported ROS joystick profile {profile!r}; expected one of {sorted(BUTTON_MAPS)}"
            )
        self.profile = profile
        self.button_map = BUTTON_MAPS[profile]
        self.axis_signs = AXIS_SIGNS[profile]
        self.axis_map = AXIS_MAPS[profile]
        self.reset()

    def reset(self) -> None:
        self.axes = neutral_axes()
        self._pressed: dict[str, bool] = {
            **{name: False for name in self.button_map.values()},
            "Up": False,
            "Down": False,
            "Left": False,
            "Right": False,
        }

    @staticmethod
    def _axis(values: Sequence[Any], index: int, default: float, name: str, invalid: list[str]) -> float:
        if index >= len(values):
            invalid.append(name)
            return default
        val = values[index]
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(float(val)):
            invalid.append(name)
            return default
        return max(-1.0, min(1.0, float(val)))

    @staticmethod
    def _button(values: Sequence[Any], index: int, name: str, invalid: list[str]) -> bool:
        if index >= len(values):
            invalid.append(name)
            return False
        val = values[index]
        if isinstance(val, bool):
            return val
        if not isinstance(val, Real) or not math.isfinite(float(val)):
            invalid.append(name)
            return False
        return bool(val)

    @staticmethod
    def _trigger(value: float) -> float:
        return round((1.0 - value) * 0.5, 3)

    def translate(
        self, raw_axes: Sequence[Any], raw_buttons: Sequence[Any], timestamp: float
    ) -> TranslationResult:
        invalid: list[str] = []
        lx_i = self.axis_map["LeftX"]
        ly_i = self.axis_map["LeftY"]
        lt_i = self.axis_map["LT"]
        rx_i = self.axis_map["RightX"]
        ry_i = self.axis_map["RightY"]
        rt_i = self.axis_map["RT"]

        lx = self._axis(raw_axes, lx_i, 0.0, f"axes[{lx_i}]/LeftX", invalid)
        ly = self._axis(raw_axes, ly_i, 0.0, f"axes[{ly_i}]/LeftY", invalid)
        lt = self._axis(raw_axes, lt_i, 1.0, f"axes[{lt_i}]/LT", invalid)
        rx = self._axis(raw_axes, rx_i, 0.0, f"axes[{rx_i}]/RightX", invalid)
        ry = self._axis(raw_axes, ry_i, 0.0, f"axes[{ry_i}]/RightY", invalid)
        rt = self._axis(raw_axes, rt_i, 1.0, f"axes[{rt_i}]/RT", invalid)

        self.axes = {
            "LeftX": round(lx * self.axis_signs["LeftX"], 3),
            "LeftY": round(ly * self.axis_signs["LeftY"], 3),
            "RightX": round(rx * self.axis_signs["RightX"], 3),
            "RightY": round(ry * self.axis_signs["RightY"], 3),
            "LT": self._trigger(lt),
            "RT": self._trigger(rt),
        }

        current = {
            name: self._button(raw_buttons, idx, f"buttons[{idx}]/{name}", invalid)
            for idx, name in self.button_map.items()
        }
        dpad_btn = DPAD_BUTTON_MAPS.get(self.profile)
        if dpad_btn is not None:
            for idx, name in dpad_btn.items():
                current[name] = self._button(raw_buttons, idx, f"buttons[{idx}]/{name}", invalid)
        else:
            dx_i = self.axis_map["DPadX"]
            dy_i = self.axis_map["DPadY"]
            dx = self._axis(raw_axes, dx_i, 0.0, f"axes[{dx_i}]/DPadX", invalid)
            dy = self._axis(raw_axes, dy_i, 0.0, f"axes[{dy_i}]/DPadY", invalid)
            current["Left"] = dx > 0.5
            current["Right"] = dx < -0.5
            current["Up"] = dy > 0.5
            current["Down"] = dy < -0.5

        events: list[dict[str, Any]] = []
        for name, pressed in current.items():
            if pressed != self._pressed[name]:
                events.append(
                    {"type": "button", "name": name, "pressed": pressed, "timestamp": timestamp}
                )
        self._pressed = current
        return TranslationResult(self.axes.copy(), events, invalid)

    def release_all(self, timestamp: float) -> list[dict[str, Any]]:
        events = [
            {"type": "button", "name": name, "pressed": False, "timestamp": timestamp}
            for name, pressed in self._pressed.items()
            if pressed
        ]
        for name in self._pressed:
            self._pressed[name] = False
        self.axes = neutral_axes()
        return events


class ChordTriggerProcessor:
    """Chord-protected trigger matcher (``RB+A/B/Y/X``) matching RoboJuDo-Plus semantics."""

    def __init__(
        self,
        triggers: Mapping[str, str] | None = None,
        combination_init_buttons: Sequence[str] = DEFAULT_COMBINATION_INIT_BUTTONS,
    ) -> None:
        self.triggers: dict[str, str] = {}
        raw = dict(DEFAULT_TRIGGERS) if triggers is None else dict(triggers)
        for key, cmd in raw.items():
            parts = [p.strip() for p in str(key).split("+") if p.strip()]
            if len(parts) > 1:
                canonical = "+".join([*sorted(parts[:-1]), parts[-1]])
            else:
                canonical = parts[0]
            self.triggers[canonical] = str(cmd)
        self.combination_init_buttons = set(combination_init_buttons)
        self.reset()

    def reset(self) -> None:
        self.onhold_buttons: set[str] = set()
        self.used_combination_buttons: set[str] = set()

    def process(self, events: Sequence[dict[str, Any]]) -> list[str]:
        commands: list[str] = []
        if not self.triggers:
            return commands

        for event in events:
            if event.get("type") != "button":
                continue
            name = str(event["name"])
            pressed = bool(event["pressed"])
            if name in self.combination_init_buttons:
                if pressed:
                    self.onhold_buttons.add(name)
                    self.used_combination_buttons.discard(name)
                else:
                    self.onhold_buttons.discard(name)
                    if name in self.used_combination_buttons:
                        self.used_combination_buttons.discard(name)
                    else:
                        cmd = self.triggers.get(name)
                        if cmd is not None:
                            commands.append(cmd)
            elif pressed:
                if not self.onhold_buttons:
                    cmd = self.triggers.get(name)
                else:
                    combo = "+".join([*sorted(self.onhold_buttons), name])
                    cmd = self.triggers.get(combo)
                if cmd is not None:
                    commands.append(cmd)
                    self.used_combination_buttons.update(self.onhold_buttons)
        return commands


@dataclass
class VelocityConfig:
    vx_min: float = -0.5
    vx_max: float = 0.8
    vy_max: float = 0.3
    wz_max: float = 0.8
    deadzone: float = 0.08
    zero_cmd_eps: float = ZERO_CMD_EPS
    command_decay: float = 0.95


class VelocityCommandProcessor:
    """REP-103 stick velocity filter with bidirectional SSR ``zero_cmd_eps`` and smooth decay."""

    def __init__(self, cfg: VelocityConfig | None = None) -> None:
        self.cfg = cfg or VelocityConfig()
        if not (0.0 <= self.cfg.command_decay < 1.0):
            raise ValueError(f"command_decay must be in [0.0, 1.0), got {self.cfg.command_decay}")
        if self.cfg.vx_min > 0.0 or self.cfg.vx_max < 0.0:
            raise ValueError("vx_min must be <= 0 and vx_max must be >= 0")
        self.current_vel = np.zeros(3, dtype=np.float32)

    def reset(self) -> None:
        self.current_vel.fill(0.0)

    def _apply_deadzone(self, val: float) -> float:
        return 0.0 if abs(val) < self.cfg.deadzone else float(val)

    def update(self, axes: Mapping[str, float], *, fresh: bool) -> tuple[float, float, float]:
        """Update and return REP-103 ``(vx, vy, wz)`` in m/s and rad/s."""
        if not fresh:
            self.current_vel.fill(0.0)
            return (0.0, 0.0, 0.0)

        ly = self._apply_deadzone(float(axes.get("LeftY", 0.0)))
        lx = self._apply_deadzone(float(axes.get("LeftX", 0.0)))
        rx = self._apply_deadzone(float(axes.get("RightX", 0.0)))

        # REP-103 base frame: +X forward (LeftY +1), +Y left (LeftX -1), +Z CCW (RightX -1).
        vx = ly * (self.cfg.vx_max if ly >= 0.0 else abs(self.cfg.vx_min))
        vy = -lx * self.cfg.vy_max
        wz = -rx * self.cfg.wz_max

        target = np.array(
            [
                np.clip(vx, self.cfg.vx_min, self.cfg.vx_max),
                np.clip(vy, -self.cfg.vy_max, self.cfg.vy_max),
                np.clip(wz, -self.cfg.wz_max, self.cfg.wz_max),
            ],
            dtype=np.float32,
        )

        # Enforce SSR training contract (commands.py:148): never feed 0 < ||u||_2 <= zero_cmd_eps.
        if float(np.linalg.norm(target)) > self.cfg.zero_cmd_eps:
            self.current_vel[:] = target
        else:
            self.current_vel *= float(self.cfg.command_decay)
            if float(np.linalg.norm(self.current_vel)) <= self.cfg.zero_cmd_eps:
                self.current_vel.fill(0.0)

        return (
            float(self.current_vel[0]),
            float(self.current_vel[1]),
            float(self.current_vel[2]),
        )


@dataclass
class InputTick:
    vel_cmd: tuple[float, float, float]
    commands: list[str]
    fresh: bool
    age_s: float


class RosJoyController:
    """High-level ROS ``/joy`` controller consuming ``SsrX2Controller.poll_joy()`` results."""

    def __init__(
        self,
        *,
        profile: str = "ps5_bluetooth_jetson",
        timeout_s: float = 0.5,
        triggers: Mapping[str, str] | None = None,
        combination_init_buttons: Sequence[str] = DEFAULT_COMBINATION_INIT_BUTTONS,
        velocity_cfg: VelocityConfig | None = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.translator = RosJoyTranslator(profile=profile)
        self.trigger_processor = ChordTriggerProcessor(
            triggers=triggers, combination_init_buttons=combination_init_buttons
        )
        self.vel_processor = VelocityCommandProcessor(velocity_cfg)
        self._stale = False
        self._last_dropped_samples = 0
        self._invalid_log_at = float("-inf")
        self._drop_log_at = float("-inf")

    def reset_velocity(self) -> None:
        self.vel_processor.reset()

    def reset(self) -> None:
        self.translator.reset()
        self.trigger_processor.reset()
        self.vel_processor.reset()
        self._stale = False

    def step(self, poll_result: Any) -> InputTick:
        now_mono = time.monotonic()
        now_wall = time.time()

        dropped = int(getattr(poll_result, "dropped_samples", 0))
        if dropped > self._last_dropped_samples:
            if now_mono - self._drop_log_at >= 1.0:
                logger.warning(
                    "ROS /joy native queue dropped %d sample(s)", dropped - self._last_dropped_samples
                )
                self._drop_log_at = now_mono
            self._last_dropped_samples = dropped

        has_received = bool(getattr(poll_result, "has_received", False))
        age_s = float(getattr(poll_result, "age_s", float("inf")))
        fresh = has_received and age_s <= self.timeout_s

        commands: list[str] = []
        if fresh:
            init_btns = self.trigger_processor.combination_init_buttons
            for sample in getattr(poll_result, "samples", ()):
                stamp = float(sample.stamp_sec) + float(sample.stamp_nanosec) * 1e-9
                res = self.translator.translate(
                    sample.axes, sample.buttons, stamp if stamp > 0.0 else now_wall
                )
                if res.events:
                    # Within a single /joy packet, order simultaneous edges so modifier presses
                    # (LB/RB) precede face-button presses, and face-button releases precede
                    # modifier releases. Prevents dropping simultaneous RB+B emergency chords.
                    ordered_events = sorted(
                        res.events,
                        key=lambda ev: (
                            0
                            if (ev["pressed"] and ev["name"] in init_btns)
                            else 1
                            if ev["pressed"]
                            else 2
                            if ev["name"] not in init_btns
                            else 3
                        ),
                    )
                    commands.extend(self.trigger_processor.process(ordered_events))
                if res.invalid_fields and now_mono - self._invalid_log_at >= 1.0:
                    logger.warning(
                        "ROS /joy sample missing/invalid fields: %s",
                        ", ".join(sorted(set(res.invalid_fields))),
                    )
                    self._invalid_log_at = now_mono
            self._stale = False
        elif has_received and not self._stale:
            logger.warning("ROS /joy timed out (age=%.3fs > %.2fs); zeroing commands", age_s, self.timeout_s)
            commands.extend(self.trigger_processor.process(self.translator.release_all(now_wall)))
            self._stale = True

        axes = self.translator.axes if fresh else neutral_axes()
        vel_cmd = self.vel_processor.update(axes, fresh=fresh)
        return InputTick(vel_cmd=vel_cmd, commands=commands, fresh=fresh, age_s=age_s)


KEYBOARD_GUIDE = """\
SSR Real-Robot Keyboard Fallback (--input keyboard):
  k       - [PASSIVE_DEFAULT]  (Kp=0, Kd=0 on all 31 joints)
  l       - [DAMPING_DEFAULT]  (Kp=0, Kd=5 on all 31 joints)
  i       - [JOINT_DEFAULT]    (1.5s linear ramp to HOME_KEYFRAME)
  j       - [RL_DEFAULT]       (head-camera SSR policy, requires JOINT_DEFAULT complete)
  w / s   - vx +/- 0.1 m/s
  a / d   - vy +/- 0.1 m/s (left / right)
  q / e   - wz +/- 0.1 rad/s (CCW / CW)
  z       - zero velocity
  x       - [SHUTDOWN] (0.2s damping + exit)"""


class KeyboardController:
    """Non-blocking Linux TTY keyboard controller for bench / dry-run testing."""

    def __init__(self, velocity_cfg: VelocityConfig | None = None) -> None:
        self.cfg = velocity_cfg or VelocityConfig()
        self._fd: int | None = None
        self._old_settings: Any = None
        self.vel = np.zeros(3, dtype=np.float32)

    def start(self) -> bool:
        if not sys.stdin.isatty():
            logger.warning("stdin is not a TTY; keyboard input unavailable.")
            return False
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return True

    def stop(self) -> None:
        if self._fd is not None and self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            self._fd = None
            self._old_settings = None

    def reset_velocity(self) -> None:
        self.vel.fill(0.0)

    def feed_keys(self, keys: Sequence[str]) -> InputTick:
        commands: list[str] = []
        for ch in keys:
            k = ch.lower()
            if k == "k":
                commands.append("[PASSIVE_DEFAULT]")
            elif k == "l":
                commands.append("[DAMPING_DEFAULT]")
            elif k == "i":
                commands.append("[JOINT_DEFAULT]")
            elif k == "j":
                commands.append("[RL_DEFAULT]")
            elif k == "x":
                commands.append("[SHUTDOWN]")
            elif k == "z":
                self.vel.fill(0.0)
            elif k == "w":
                self.vel[0] = float(np.clip(round(float(self.vel[0]) + 0.1, 2), self.cfg.vx_min, self.cfg.vx_max))
            elif k == "s":
                self.vel[0] = float(np.clip(round(float(self.vel[0]) - 0.1, 2), self.cfg.vx_min, self.cfg.vx_max))
            elif k == "a":
                self.vel[1] = float(np.clip(round(float(self.vel[1]) + 0.1, 2), -self.cfg.vy_max, self.cfg.vy_max))
            elif k == "d":
                self.vel[1] = float(np.clip(round(float(self.vel[1]) - 0.1, 2), -self.cfg.vy_max, self.cfg.vy_max))
            elif k == "q":
                self.vel[2] = float(np.clip(round(float(self.vel[2]) + 0.1, 2), -self.cfg.wz_max, self.cfg.wz_max))
            elif k == "e":
                self.vel[2] = float(np.clip(round(float(self.vel[2]) - 0.1, 2), -self.cfg.wz_max, self.cfg.wz_max))

        out_vel = self.vel.copy()
        if float(np.linalg.norm(out_vel)) <= self.cfg.zero_cmd_eps:
            out_vel.fill(0.0)
        return InputTick(
            vel_cmd=(float(out_vel[0]), float(out_vel[1]), float(out_vel[2])),
            commands=commands,
            fresh=True,
            age_s=0.0,
        )

    def poll(self) -> InputTick:
        keys: list[str] = []
        if self._fd is not None:
            while select.select([sys.stdin], [], [], 0.0)[0]:
                ch = sys.stdin.read(1)
                if not ch:
                    break
                keys.append(ch)
        return self.feed_keys(keys)
