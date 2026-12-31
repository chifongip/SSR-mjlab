#!/usr/bin/env python3
"""Deployment-prep 50 Hz stress test for AgiBot X2 Ultra head-camera SSR policy.

Architecture (matching real sim2real deployment):
  - C++ rclcpp + pybind11 extension (`_ssr_ros2_bridge`) runs ROS 2 Humble subscriptions
    on a dedicated background std::thread completely outside Python GIL (100% READ-ONLY;
    zero ROS 2 publishers) and performs on-demand C++ -O3 Masked-Valid 36x36 depth
    preprocessing.
  - Python drives the 50 Hz control loop, builds 72-D proprioception + 5-frame history,
    and executes ONNX Runtime inference (CPU multi-thread sweep + auto-detected CUDA EP).

Usage (inside Orin NX Docker conda env `ssr_stress`):
  # 1. Inspect Jetson hardware, build toolchain, ORT providers, and live ROS 2 topics:
  python3 stress_test_head_policy.py --env-check

  # 2. Run 3-stage 50 Hz live stress test (Stage 1 sweep -> Stage 2 5-min soak -> Verdict):
  python3 stress_test_head_policy.py

  # 3. Head-camera-only test when leg/arm motor HAL is powered off:
  python3 stress_test_head_policy.py --allow-synthetic-proprio
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Exact SSR X2 Ultra 21-DoF constants (synced with ssr_mjlab.robots.x2_ultra.config)
# ---------------------------------------------------------------------------
CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    # Right leg (0..5)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Left leg (6..11)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Waist (12)
    "waist_yaw_joint",
    # Right arm (13..16)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    # Left arm (17..20)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
)

NUM_ACTIONS: int = len(CANONICAL_JOINT_NAMES)  # 21
PROPRIO_DIM: int = 72
CROP_SIZE: int = 36
DEPTH_MIN_M: float = 0.1
DEPTH_MAX_M: float = 3.0

DEFAULT_JOINT_POS = np.array(
    [
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        0.0,
        0.35, -0.1, 0.0, -0.87,
        0.35, 0.1, 0.0, -0.87,
    ],
    dtype=np.float32,
)
JOINT_SCALE = np.array(
    [
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
        0.2,
        0.2, 0.2, 0.2, 0.2,
        0.2, 0.2, 0.2, 0.2,
    ],
    dtype=np.float32,
)
OBS_SCALE_ANG_VEL: float = 0.25
OBS_SCALE_CMD = np.array([2.0, 2.0, 0.25], dtype=np.float32)
OBS_SCALE_DOF_POS: float = 1.0
OBS_SCALE_DOF_VEL: float = 0.05
OBS_SCALE_PREV_ACTION: float = 1.0
OBS_CLIP: float = 20.0
ACTION_CLIP: float = 10.0

DEFAULT_TOPICS: dict[str, str] = {
    "depth_image": "/aima/hal/sensor/rgbd_head_front/depth_image",
    "imu_state": "/aima/hal/imu/torso/state",
    "leg_state": "/aima/hal/joint/leg/state",
    "waist_state": "/aima/hal/joint/waist/state",
    "arm_state": "/aima/hal/joint/arm/state",
    "head_state": "/aima/hal/joint/head/state",
}


# ---------------------------------------------------------------------------
# Pure-NumPy math, proprioception, depth fallback, and absolute rate limiter
# ---------------------------------------------------------------------------
def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``v`` from world frame into body frame (matches MuJoCo wxyz convention)."""
    q = np.asarray(q_wxyz, dtype=np.float32)
    vec = np.asarray(v, dtype=np.float32)
    q_w = q[0]
    q_vec = q[1:4]
    a = vec * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, vec) * (2.0 * q_w)
    c = q_vec * (2.0 * float(np.dot(q_vec, vec)))
    return (a - b + c).astype(np.float32, copy=False)


def build_proprio(
    base_quat_wxyz: np.ndarray,
    base_ang_vel_b: np.ndarray,
    cmd_vel: tuple[float, float, float],
    q_canon: np.ndarray,
    dq_canon: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """Build exact SSR 72-D proprioception vector matching ``ssr_mjlab.sim2sim.policy``."""
    omega_b = np.asarray(base_ang_vel_b, dtype=np.float32) * float(OBS_SCALE_ANG_VEL)
    g_b = quat_rotate_inverse(base_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    cmd = np.asarray(cmd_vel, dtype=np.float32) * OBS_SCALE_CMD
    q_rel = (np.asarray(q_canon, dtype=np.float32) - DEFAULT_JOINT_POS) * float(OBS_SCALE_DOF_POS)
    dq = np.asarray(dq_canon, dtype=np.float32) * float(OBS_SCALE_DOF_VEL)
    prev_act = np.asarray(last_action, dtype=np.float32) * float(OBS_SCALE_PREV_ACTION)
    proprio = np.concatenate((omega_b, g_b, cmd, q_rel, dq, prev_act), axis=0)
    return np.clip(proprio, -float(OBS_CLIP), float(OBS_CLIP)).astype(np.float32, copy=False)


def preprocess_depth_python_fast(
    raw_bytes: bytes | memoryview,
    *,
    height: int,
    width: int,
    step: int = 0,
    encoding: str = "16UC1",
    is_bigendian: int = 0,
    target_size: int = CROP_SIZE,
    near_clip: float = DEPTH_MIN_M,
    far_clip: float = DEPTH_MAX_M,
    rotate_180: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Crop-first Masked-Valid depth preprocessing in pure NumPy (for --depth-preprocess python)."""
    enc = encoding.upper()
    endian = ">" if int(is_bigendian) else "<"
    if enc == "16UC1":
        dtype = np.dtype(f"{endian}u2")
        itemsize = 2
    elif enc == "32FC1":
        dtype = np.dtype(f"{endian}f4")
        itemsize = 4
    else:
        raise ValueError(f"Unsupported depth encoding: {encoding!r}")

    eff_step = int(step) if int(step) > 0 else width * itemsize
    buf = memoryview(raw_bytes)
    expected_bytes = height * eff_step
    if len(buf) < expected_bytes:
        raise ValueError(f"Depth buffer too short: {len(buf)} < {expected_bytes}")

    if eff_step == width * itemsize:
        img = np.frombuffer(buf[:expected_bytes], dtype=dtype).reshape(height, width)
    else:
        rows = np.frombuffer(buf[:expected_bytes], dtype=np.uint8).reshape(height, eff_step)
        img = np.ascontiguousarray(rows[:, : width * itemsize]).view(dtype).reshape(height, width)

    cw = height if width > height else width
    ch = height
    x0 = (width - height) // 2 if width > height else 0
    src_x0 = (width - x0 - cw) if rotate_180 else x0
    crop = img[:, src_x0 : src_x0 + cw]

    near = float(near_clip)
    far = float(far_clip)

    if ch % target_size == 0 and cw % target_size == 0:
        bh = ch // target_size
        bw = cw // target_size
        near_mm = int(round(near * 1000.0))
        far_mm = int(round(far * 1000.0))
        exact_u16 = (
            enc == "16UC1"
            and not int(is_bigendian)
            and abs(near * 1000.0 - near_mm) < 1e-4
            and abs(far * 1000.0 - far_mm) < 1e-4
        )
        if exact_u16:
            valid = crop > 0
            clamped = np.clip(crop, near_mm, far_mm)
            clamped = np.where(valid, clamped, 0)
            d_sum = clamped.reshape(target_size, bh, target_size, bw).sum(
                axis=(1, 3), dtype=np.uint32
            )
            v_cnt = valid.reshape(target_size, bh, target_size, bw).sum(
                axis=(1, 3), dtype=np.uint32
            )
            depth_m = np.where(
                v_cnt > 0, (d_sum.astype(np.float32) * 1e-3) / np.maximum(v_cnt, 1), far
            ).astype(np.float32, copy=False)
            has_valid = v_cnt > 0
        else:
            d_f = crop.astype(np.float32) * (1e-3 if enc == "16UC1" else 1.0)
            valid = np.isfinite(d_f) & (d_f > 0.0)
            d_val = np.where(valid, np.clip(d_f, near, far), 0.0).astype(np.float32, copy=False)
            d_sum = d_val.reshape(target_size, bh, target_size, bw).sum(axis=(1, 3))
            v_cnt = valid.reshape(target_size, bh, target_size, bw).sum(axis=(1, 3)).astype(
                np.float32
            )
            depth_m = np.where(v_cnt > 0.0, d_sum / np.maximum(v_cnt, 1.0), far).astype(
                np.float32, copy=False
            )
            has_valid = v_cnt > 0.0
        if rotate_180:
            depth_m = np.ascontiguousarray(depth_m[::-1, ::-1])
            has_valid = has_valid[::-1, ::-1]
    else:
        # Pure-NumPy area-box / nearest fallback for non-divisible resolutions
        d_f = crop.astype(np.float32) * (1e-3 if enc == "16UC1" else 1.0)
        if rotate_180:
            d_f = d_f[::-1, ::-1]
        valid = np.isfinite(d_f) & (d_f > 0.0)
        d_val = np.where(valid, np.clip(d_f, near, far), 0.0).astype(np.float32, copy=False)
        v_f = valid.astype(np.float32)
        ys = np.linspace(0, ch, target_size + 1)
        xs = np.linspace(0, cw, target_size + 1)
        depth_m = np.full((target_size, target_size), far, dtype=np.float32)
        has_valid = np.zeros((target_size, target_size), dtype=bool)
        for r in range(target_size):
            r0 = int(math.floor(ys[r]))
            r1 = max(r0 + 1, int(math.ceil(ys[r + 1])))
            for c in range(target_size):
                c0 = int(math.floor(xs[c]))
                c1 = max(c0 + 1, int(math.ceil(xs[c + 1])))
                vc = float(v_f[r0:r1, c0:c1].sum())
                if vc > 0.0:
                    depth_m[r, c] = float(d_val[r0:r1, c0:c1].sum()) / vc
                    has_valid[r, c] = True

    depth_m = np.clip(depth_m, near, far).astype(np.float32, copy=False)
    denom = max(far - near, 1e-6)
    norm = ((depth_m - near) / denom).astype(np.float32, copy=False)
    band = min(6, target_size)
    valid_vals = depth_m[has_valid]
    stats = {
        "zero_invalid_ratio": float(1.0 - float(has_valid.mean())),
        "valid_min_m": float(valid_vals.min()) if valid_vals.size > 0 else far,
        "top_mean_m": float(depth_m[:band, :].mean()),
        "bottom_mean_m": float(depth_m[-band:, :].mean()),
    }
    return norm, stats


class PreciseRateLimiter:
    """Absolute-schedule rate limiter matching ``ssr_mjlab.sim2sim.rate_limiter``."""

    def __init__(self, frequency: float, max_sleep_time: float = 0.1) -> None:
        self.frequency = max(float(frequency), 1e-6)
        self.period = 1.0 / self.frequency
        self.max_sleep_time = float(max_sleep_time)
        self._next_time: float | None = None

    def reset(self) -> None:
        self._next_time = None

    def sleep(self) -> float:
        now = time.perf_counter()
        if self._next_time is None:
            self._next_time = now + self.period
        sleep_time = self._next_time - now
        if sleep_time <= 0.0:
            self._next_time = now + self.period
            return 0.0
        slept = 0.0
        while sleep_time > 0.0:
            chunk = min(sleep_time, self.max_sleep_time)
            time.sleep(chunk)
            slept += chunk
            sleep_time = self._next_time - time.perf_counter()
        self._next_time += self.period
        return slept


# ---------------------------------------------------------------------------
# Docker-safe Jetson Orin NX hardware telemetry reader
# ---------------------------------------------------------------------------
def _read_text_safe(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").replace("\x00", "").strip()
    except OSError:
        return None


def _run_cmd_safe(cmd: list[str], timeout_s: float = 1.5) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        res = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (res.stdout or res.stderr or "").strip()
        return out if out else None
    except Exception:
        return None


class JetsonTelemetryReader:
    """Gracefully reads Jetson Orin NX thermal, clock, CPU, RAM, and GC stats inside Docker."""

    def __init__(self) -> None:
        self._prev_cpu_totals: tuple[int, int] | None = self._read_proc_stat_cpu()

    @staticmethod
    def _read_proc_stat_cpu() -> tuple[int, int] | None:
        txt = _read_text_safe(Path("/proc/stat"))
        if not txt:
            return None
        first = txt.splitlines()[0]
        parts = first.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        vals = [int(v) for v in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return idle, total

    def read_cpu_util_pct(self) -> float | None:
        cur = self._read_proc_stat_cpu()
        if cur is None:
            return None
        prev = self._prev_cpu_totals
        self._prev_cpu_totals = cur
        if prev is None:
            return None
        d_idle = cur[0] - prev[0]
        d_total = cur[1] - prev[1]
        if d_total <= 0:
            return None
        return round(100.0 * (1.0 - d_idle / float(d_total)), 2)

    @staticmethod
    def read_process_rss_mb() -> float | None:
        txt = _read_text_safe(Path("/proc/self/status"))
        if not txt:
            return None
        for line in txt.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / 1024.0, 2)
        return None

    @staticmethod
    def read_cpu_freqs() -> dict[str, Any]:
        cur_mhz: list[float] = []
        max_mhz: list[float] = []
        governors: set[str] = set()
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            for entry in sorted(cpu_root.glob("cpu[0-9]*")):
                cf = entry / "cpufreq"
                if not cf.is_dir():
                    continue
                cur = _read_text_safe(cf / "scaling_cur_freq")
                mx = _read_text_safe(cf / "scaling_max_freq")
                gov = _read_text_safe(cf / "scaling_governor")
                if cur and cur.isdigit():
                    cur_mhz.append(int(cur) / 1000.0)
                if mx and mx.isdigit():
                    max_mhz.append(int(mx) / 1000.0)
                if gov:
                    governors.add(gov)
        return {
            "governors": sorted(governors),
            "cur_mhz_min": round(min(cur_mhz), 1) if cur_mhz else None,
            "cur_mhz_avg": round(sum(cur_mhz) / len(cur_mhz), 1) if cur_mhz else None,
            "cur_mhz_max": round(max(cur_mhz), 1) if cur_mhz else None,
            "max_mhz": round(max(max_mhz), 1) if max_mhz else None,
        }

    @staticmethod
    def read_gpu_freq() -> dict[str, Any]:
        devfreq_root = Path("/sys/class/devfreq")
        if devfreq_root.is_dir():
            for entry in sorted(devfreq_root.iterdir()):
                if "gpu" in entry.name.lower():
                    cur = _read_text_safe(entry / "cur_freq")
                    mx = _read_text_safe(entry / "max_freq")
                    return {
                        "device": entry.name,
                        "cur_mhz": round(int(cur) / 1e6, 1) if (cur and cur.isdigit()) else None,
                        "max_mhz": round(int(mx) / 1e6, 1) if (mx and mx.isdigit()) else None,
                    }
        return {"device": None, "cur_mhz": None, "max_mhz": None}

    @staticmethod
    def read_thermals_c() -> dict[str, float]:
        out: dict[str, float] = {}
        t_root = Path("/sys/devices/virtual/thermal")
        if not t_root.is_dir():
            return out
        for entry in sorted(t_root.glob("thermal_zone*")):
            ztype = _read_text_safe(entry / "type") or entry.name
            raw = _read_text_safe(entry / "temp")
            if raw is None:
                continue
            try:
                val = float(raw)
                # Standard Linux thermal zones report millidegrees Celsius
                if abs(val) > 200.0:
                    val /= 1000.0
                out[ztype] = round(val, 2)
            except ValueError:
                continue
        return out

    @staticmethod
    def read_static_platform_info() -> dict[str, Any]:
        return {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "in_docker": Path("/.dockerenv").exists(),
            "device_model": _read_text_safe(Path("/proc/device-tree/model")),
            "tegra_release": _read_text_safe(Path("/etc/nv_tegra_release")),
            "cpu_count": os.cpu_count(),
            "nvpmodel": _run_cmd_safe(["nvpmodel", "-q"]),
            "jetson_clocks": _run_cmd_safe(["jetson_clocks", "--show"]),
        }

    def sample(self) -> dict[str, Any]:
        thermals = self.read_thermals_c()
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "cpu_util_pct": self.read_cpu_util_pct(),
            "process_rss_mb": self.read_process_rss_mb(),
            "cpu_freq": self.read_cpu_freqs(),
            "gpu_freq": self.read_gpu_freq(),
            "thermals_c": thermals,
            "cpu_temp_c": thermals.get("cpu-thermal"),
            "gpu_temp_c": thermals.get("gpu-thermal"),
            "tj_temp_c": thermals.get("tj-thermal"),
            "gc_collections": [int(s.get("collections", 0)) for s in gc.get_stats()],
        }


# ---------------------------------------------------------------------------
# ONNX Runtime session & candidate management
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OrtCandidate:
    """Description of one ONNX Runtime execution configuration to benchmark."""

    name: str
    provider: str  # "CPUExecutionProvider" or "CUDAExecutionProvider"
    intra_threads: int = 1
    allow_spinning: bool = True

    @classmethod
    def parse(cls, spec: str) -> "OrtCandidate":
        raw = spec.strip().lower()
        if raw == "cuda":
            return cls(
                name="cuda",
                provider="CUDAExecutionProvider",
                intra_threads=1,
                allow_spinning=True,
            )
        if raw.startswith("cpu:"):
            parts = raw.split(":")
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid CPU candidate spec {spec!r} (expected cpu:<N>[:nospin])")
            threads = int(parts[1])
            if threads < 1:
                raise ValueError(f"Thread count must be >= 1, got {threads}")
            allow_spin = True
            if len(parts) == 3:
                if parts[2] == "nospin":
                    allow_spin = False
                elif parts[2] == "spin":
                    allow_spin = True
                else:
                    raise ValueError(f"Unknown CPU option {parts[2]!r} in {spec!r}")
            canonical = f"cpu:{threads}" if allow_spin else f"cpu:{threads}:nospin"
            return cls(
                name=canonical,
                provider="CPUExecutionProvider",
                intra_threads=threads,
                allow_spinning=allow_spin,
            )
        raise ValueError(f"Unsupported candidate spec {spec!r}; use cpu:<N>[:nospin] or cuda")


def build_default_candidates(available_providers: list[str], cpu_count: int) -> list[OrtCandidate]:
    """Generate default ONNX Runtime sweep candidates for the current CPU / GPU."""
    cands: list[OrtCandidate] = []
    max_t = max(1, min(int(cpu_count or 4), 16))
    for t in (1, 2, 4, 6, 8):
        if t <= max_t:
            cands.append(OrtCandidate.parse(f"cpu:{t}"))
    if max_t not in (1, 2, 4, 6, 8) and max_t < 8:
        cands.append(OrtCandidate.parse(f"cpu:{max_t}"))
    if max_t >= 2:
        cands.append(OrtCandidate.parse("cpu:2:nospin"))
    if max_t >= 4:
        cands.append(OrtCandidate.parse("cpu:4:nospin"))
    if "CUDAExecutionProvider" in available_providers:
        cands.append(OrtCandidate.parse("cuda"))
    return cands


class OrtPolicySession:
    """Inference wrapper around exported SSR head-camera ONNX model."""

    def __init__(self, model_path: Path, candidate: OrtCandidate) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.candidate = candidate

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = int(candidate.intra_threads)
        try:
            opts.add_session_config_entry(
                "session.intra_op.allow_spinning", "1" if candidate.allow_spinning else "0"
            )
        except Exception:
            pass

        if candidate.provider == "CUDAExecutionProvider":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        self.active_providers = list(self.session.get_providers())
        if candidate.provider == "CUDAExecutionProvider" and "CUDAExecutionProvider" not in self.active_providers:
            raise RuntimeError(
                f"Requested CUDAExecutionProvider but ORT fell back to {self.active_providers}"
            )

        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        expected_in = {"proprio_history", "depth", "gru_h_in"}
        if set(inputs) != expected_in:
            raise ValueError(
                f"ONNX inputs {sorted(inputs)} do not match SSR contract {sorted(expected_in)}"
            )
        outputs = {out.name for out in self.session.get_outputs()}
        expected_out = {"action_mean", "gru_h_out"}
        if not expected_out.issubset(outputs):
            raise ValueError(
                f"ONNX outputs {sorted(outputs)} missing required {sorted(expected_out)}"
            )

        self.history_len = int(inputs["proprio_history"].shape[1])
        self.gru_dim = int(inputs["gru_h_in"].shape[1])
        meta_map = self.session.get_modelmeta().custom_metadata_map or {}
        self.camera_preset: str | None = (
            str(meta_map["camera_preset"]) if "camera_preset" in meta_map else None
        )

        # Pre-allocated inference buffers
        self.gru_h = np.zeros((1, self.gru_dim), dtype=np.float32)
        self.proprio_history = np.zeros((1, self.history_len, PROPRIO_DIM), dtype=np.float32)
        self.depth_in = np.ones((1, 1, CROP_SIZE, CROP_SIZE), dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self._history_initialized = False

    def reset(self) -> None:
        self.gru_h.fill(0.0)
        self.proprio_history.fill(0.0)
        self.last_action.fill(0.0)
        self._history_initialized = False

    def step_raw(
        self,
        proprio_history: np.ndarray,
        depth_4d: np.ndarray,
        gru_h_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        action_mean, gru_h_out = self.session.run(
            ["action_mean", "gru_h_out"],
            {
                "proprio_history": proprio_history,
                "depth": depth_4d,
                "gru_h_in": gru_h_in,
            },
        )
        return np.asarray(action_mean, dtype=np.float32), np.asarray(gru_h_out, dtype=np.float32)

    def infer_step(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_canon: np.ndarray,
        dq_canon: np.ndarray,
        depth_36x36: np.ndarray,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Run proprio build + ORT inference; returns (q_target, proprio_ms, infer_ms, all_finite)."""
        t0 = time.perf_counter()
        proprio = build_proprio(
            base_quat_wxyz, base_ang_vel_b, cmd_vel, q_canon, dq_canon, self.last_action
        )
        if not self._history_initialized:
            self.proprio_history[0, :, :] = proprio[None, :]
            self._history_initialized = True
        else:
            if self.history_len > 1:
                self.proprio_history[:, :-1, :] = self.proprio_history[:, 1:, :]
            self.proprio_history[:, -1, :] = proprio
        np.copyto(self.depth_in[0, 0], depth_36x36)
        t1 = time.perf_counter()

        action_mean, gru_h_out = self.session.run(
            ["action_mean", "gru_h_out"],
            {
                "proprio_history": self.proprio_history,
                "depth": self.depth_in,
                "gru_h_in": self.gru_h,
            },
        )
        t2 = time.perf_counter()

        gru_arr = np.asarray(gru_h_out, dtype=np.float32)
        act_arr = np.asarray(action_mean[0], dtype=np.float32)
        all_finite = bool(np.isfinite(act_arr).all() and np.isfinite(gru_arr).all())
        self.gru_h = gru_arr
        clipped = np.clip(act_arr, -float(ACTION_CLIP), float(ACTION_CLIP)).astype(
            np.float32, copy=False
        )
        self.last_action[:] = clipped
        q_target = (DEFAULT_JOINT_POS + clipped * JOINT_SCALE).astype(np.float32, copy=False)
        return q_target, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, all_finite


# ---------------------------------------------------------------------------
# Statistics & PASS / WARN / FAIL evaluator
# ---------------------------------------------------------------------------
def summarize_series(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


@dataclass
class VerdictThresholds:
    rate_hz: float = 50.0
    pass_compute_p99_ms: float = 12.0
    pass_compute_max_ms: float = 18.0
    warn_compute_p99_ms: float = 16.0
    warn_compute_overrun_rate: float = 0.001
    dt_overrun_margin_ms: float = 2.0
    pass_dt_overrun_rate: float = 0.001
    parity_max_abs_diff: float = 1e-3
    min_depth_rx_fps: float = 45.0
    max_consecutive_stale_ticks: int = 5


def evaluate_verdict(
    soak: dict[str, Any],
    parity: dict[str, Any],
    thresholds: VerdictThresholds,
    *,
    synthetic_proprio: bool = False,
) -> dict[str, Any]:
    """Compute deployment-readiness PASS / WARN / FAIL verdict with explicit reasons."""
    fails: list[str] = []
    warns: list[str] = []

    if not parity.get("passed", False):
        fails.append(
            f"Numerical parity failed vs cpu:1 (action_diff={parity.get('action_max_abs_diff')}, "
            f"gru_diff={parity.get('gru_max_abs_diff')}, all_finite={parity.get('all_finite')})"
        )

    if int(soak.get("non_finite_count", 0)) > 0:
        fails.append(f"Observed {soak['non_finite_count']} non-finite policy outputs during soak")

    if int(soak.get("depth_decode_errors", 0)) > 0:
        fails.append(f"Observed {soak['depth_decode_errors']} depth decode errors during soak")

    comp = soak["compute_ms"]
    comp_p99 = comp["p99"]
    comp_max = comp["max"]
    comp_overrun_cnt = int(soak["compute_overrun_count"])
    comp_overrun_rate = float(soak["compute_overrun_rate"])
    dt_overrun_rate = float(soak["dt_overrun_rate"])

    if comp_p99 is None or comp_max is None:
        fails.append("No compute samples recorded during soak")
    else:
        if comp_p99 > thresholds.warn_compute_p99_ms:
            fails.append(
                f"compute p99 ({comp_p99:.2f} ms) > fail threshold ({thresholds.warn_compute_p99_ms:.2f} ms)"
            )
        elif comp_p99 > thresholds.pass_compute_p99_ms:
            warns.append(
                f"compute p99 ({comp_p99:.2f} ms) > pass headroom ({thresholds.pass_compute_p99_ms:.2f} ms)"
            )

        if comp_overrun_rate > thresholds.warn_compute_overrun_rate:
            fails.append(
                f"compute overrun rate ({comp_overrun_rate * 100:.3f}%, {comp_overrun_cnt} ticks > "
                f"{1000.0 / thresholds.rate_hz:.1f} ms) exceeds {thresholds.warn_compute_overrun_rate * 100:.3f}%"
            )
        elif comp_overrun_cnt > 0:
            warns.append(
                f"compute overrun count = {comp_overrun_cnt} (strict PASS requires 0 overruns)"
            )

        if comp_max > thresholds.pass_compute_max_ms:
            warns.append(
                f"compute max ({comp_max:.2f} ms) > pass ceiling ({thresholds.pass_compute_max_ms:.2f} ms)"
            )

        if dt_overrun_rate > thresholds.pass_dt_overrun_rate:
            warns.append(
                f"loop_dt overrun rate ({dt_overrun_rate * 100:.3f}% > "
                f"{1000.0 / thresholds.rate_hz + thresholds.dt_overrun_margin_ms:.1f} ms) "
                f"exceeds {thresholds.pass_dt_overrun_rate * 100:.3f}%"
            )

    # Sensor stream health checks
    depth_fps = soak.get("sensor_health", {}).get("depth_rx_fps")
    max_stale = int(soak.get("sensor_health", {}).get("max_consecutive_stale_ticks", 0))
    if depth_fps is None or depth_fps < thresholds.min_depth_rx_fps * 0.5:
        fails.append(
            f"Depth stream stalled or severely slow (depth_rx_fps={depth_fps}, "
            f"expected >= {thresholds.min_depth_rx_fps:.1f} Hz)"
        )
    elif depth_fps < thresholds.min_depth_rx_fps:
        warns.append(
            f"Depth stream FPS below nominal ({depth_fps:.2f} Hz < {thresholds.min_depth_rx_fps:.1f} Hz)"
        )

    if max_stale > thresholds.max_consecutive_stale_ticks:
        warns.append(
            f"Max consecutive stale depth ticks = {max_stale} "
            f"(> {thresholds.max_consecutive_stale_ticks} ticks)"
        )

    orientation_ok = soak.get("sensor_health", {}).get("upright_orientation_ok")
    if orientation_ok is False:
        warns.append(
            "Depth orientation check failed (top_mean_m < bottom_mean_m) — verify --rotate-180 setting!"
        )

    if synthetic_proprio:
        warns.append(
            "Ran with --allow-synthetic-proprio (real IMU/joint HAL streams were not all active)"
        )

    if fails:
        verdict = "FAIL"
    elif warns:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "fail_reasons": fails,
        "warnings": warns,
        "thresholds": asdict(thresholds),
    }


# ---------------------------------------------------------------------------
# Bridge helper & live loop runner
# ---------------------------------------------------------------------------
def _import_bridge():
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        import _ssr_ros2_bridge as bridge_mod
    except ImportError as exc:
        raise SystemExit(
            f"Failed to import C++ extension '_ssr_ros2_bridge': {exc}\n"
            "Build it first in your active conda/Python environment:\n"
            f"  cd {script_dir} && ./build.sh"
        ) from exc
    return bridge_mod


def _unpack_snapshot(
    snap: dict[str, Any],
    *,
    depth_preprocess: str,
    rotate_180: bool,
    near_clip: float,
    far_clip: float,
    prev_py_depth_seq: int,
    cached_py_depth: np.ndarray,
    cached_py_stats: dict[str, float],
    synthetic_proprio: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    int,
    dict[str, float],
]:
    """Decode bytes returned by C++ bridge snapshot into zero-copy NumPy float32 views."""
    if synthetic_proprio and not snap["ready_proprio"]:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ang_vel = np.zeros(3, dtype=np.float32)
        q = DEFAULT_JOINT_POS.copy()
        dq = np.zeros(NUM_ACTIONS, dtype=np.float32)
    else:
        quat = np.frombuffer(snap["quat_bytes"], dtype=np.float32)
        ang_vel = np.frombuffer(snap["ang_vel_bytes"], dtype=np.float32)
        q = np.frombuffer(snap["q_bytes"], dtype=np.float32)
        dq = np.frombuffer(snap["dq_bytes"], dtype=np.float32)

    py_depth_ms = 0.0
    if depth_preprocess == "cpp":
        depth_36 = np.frombuffer(snap["depth_norm_bytes"], dtype=np.float32).reshape(
            CROP_SIZE, CROP_SIZE
        )
        d_stats = {
            "zero_invalid_ratio": float(snap.get("depth_zero_invalid_ratio", 0.0)),
            "valid_min_m": float(snap.get("depth_valid_min_m", far_clip)),
            "top_mean_m": float(snap.get("depth_top_mean_m", far_clip)),
            "bottom_mean_m": float(snap.get("depth_bottom_mean_m", far_clip)),
        }
        return quat, ang_vel, q, dq, depth_36, py_depth_ms, prev_py_depth_seq, d_stats

    # Python-side depth preprocessing comparison mode
    seq = int(snap["depth_seq"])
    if snap["has_depth"] and seq != prev_py_depth_seq and len(snap["depth_raw_bytes"]) > 0:
        t0 = time.perf_counter()
        depth_36, d_stats = preprocess_depth_python_fast(
            snap["depth_raw_bytes"],
            height=int(snap["depth_height"]),
            width=int(snap["depth_width"]),
            step=int(snap["depth_step"]),
            encoding=str(snap["depth_encoding"]),
            is_bigendian=int(snap["depth_is_bigendian"]),
            target_size=CROP_SIZE,
            near_clip=near_clip,
            far_clip=far_clip,
            rotate_180=rotate_180,
        )
        py_depth_ms = (time.perf_counter() - t0) * 1000.0
        return quat, ang_vel, q, dq, depth_36, py_depth_ms, seq, d_stats

    return quat, ang_vel, q, dq, cached_py_depth, py_depth_ms, prev_py_depth_seq, cached_py_stats


def capture_parity_sequence(
    bridge,
    *,
    num_steps: int,
    depth_preprocess: str,
    rotate_180: bool,
    near_clip: float,
    far_clip: float,
    synthetic_proprio: bool,
    cmd_vel: tuple[float, float, float],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Capture a short sequence of real sensor snapshots for deterministic cross-backend parity."""
    seq_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cached_py_depth = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    cached_py_stats: dict[str, float] = {}
    prev_py_seq = 0
    rng = np.random.default_rng(42)
    for _ in range(num_steps):
        snap = bridge.snapshot(depth_preprocess == "cpp")
        quat, ang_vel, q, dq, depth_36, _, prev_py_seq, cached_py_stats = _unpack_snapshot(
            snap,
            depth_preprocess=depth_preprocess,
            rotate_180=rotate_180,
            near_clip=near_clip,
            far_clip=far_clip,
            prev_py_depth_seq=prev_py_seq,
            cached_py_depth=cached_py_depth,
            cached_py_stats=cached_py_stats,
            synthetic_proprio=synthetic_proprio,
        )
        cached_py_depth = depth_36
        # Copy arrays and add tiny non-zero jitter if robot is stationary so GRU dynamics exercise cleanly
        seq_data.append(
            (
                quat.copy(),
                (ang_vel + rng.normal(0.0, 0.01, size=3)).astype(np.float32),
                (q + rng.normal(0.0, 0.002, size=NUM_ACTIONS)).astype(np.float32),
                (dq + rng.normal(0.0, 0.01, size=NUM_ACTIONS)).astype(np.float32),
                depth_36.copy(),
            )
        )
    _ = cmd_vel
    return seq_data


def run_parity_rollout(
    runner: OrtPolicySession,
    seq_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cmd_vel: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, bool]:
    runner.reset()
    acts = []
    hs = []
    all_finite = True
    for quat, ang_vel, q, dq, depth_36 in seq_data:
        _, _, _, ok = runner.infer_step(quat, ang_vel, cmd_vel, q, dq, depth_36)
        all_finite = all_finite and ok
        acts.append(runner.last_action.copy())
        hs.append(runner.gru_h.copy())
    return np.stack(acts, axis=0), np.stack(hs, axis=0), all_finite


def run_timed_loop(
    bridge,
    runner: OrtPolicySession,
    telemetry: JetsonTelemetryReader,
    *,
    duration_sec: float,
    paced: bool,
    rate_hz: float,
    depth_preprocess: str,
    rotate_180: bool,
    near_clip: float,
    far_clip: float,
    synthetic_proprio: bool,
    cmd_vel: tuple[float, float, float],
    dt_overrun_margin_ms: float = 2.0,
    record_minutes: bool = False,
    verbose_label: str | None = None,
) -> dict[str, Any]:
    """Run either an unthrottled burst or a paced 50 Hz loop against live C++ ROS 2 snapshots."""
    runner.reset()
    bridge.reset_stats()
    period_ms = 1000.0 / max(rate_hz, 1e-6)
    dt_overrun_ms = period_ms + dt_overrun_margin_ms
    limiter = PreciseRateLimiter(rate_hz) if paced else None

    cpp_snap_ms_list: list[float] = []
    cpp_depth_ms_list: list[float] = []
    py_depth_ms_list: list[float] = []
    proprio_ms_list: list[float] = []
    infer_ms_list: list[float] = []
    compute_ms_list: list[float] = []
    loop_dt_ms_list: list[float] = []
    sleep_ms_list: list[float] = []
    depth_transport_list: list[float] = []
    depth_age_list: list[float] = []
    imu_age_list: list[float] = []
    joint_age_list: list[float] = []
    zero_invalid_list: list[float] = []
    top_mean_list: list[float] = []
    bottom_mean_list: list[float] = []

    non_finite_count = 0
    unique_depth_ticks = 0
    duplicate_depth_ticks = 0
    consecutive_stale = 0
    max_consecutive_stale = 0
    last_depth_seq: int | None = None

    cached_py_depth = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    cached_py_stats: dict[str, float] = {}
    prev_py_seq = 0

    telemetry_start = telemetry.sample()
    gc_start = sum(int(s.get("collections", 0)) for s in gc.get_stats())

    t_loop_start = time.perf_counter()
    t_deadline = t_loop_start + max(duration_sec, 0.05)
    prev_tick_start: float | None = None

    # Per-minute tracking for Stage 2 thermal soak
    minute_buckets: list[dict[str, Any]] = []
    next_minute_mark = t_loop_start + 60.0
    bucket_start_idx = 0
    bucket_start_wall = t_loop_start
    bucket_start_rx_depth = 0
    bucket_start_gc = gc_start
    last_snap: dict[str, Any] = {}

    while True:
        tick_start = time.perf_counter()
        if tick_start >= t_deadline and len(compute_ms_list) > 0:
            break
        if prev_tick_start is not None:
            loop_dt_ms_list.append((tick_start - prev_tick_start) * 1000.0)
        prev_tick_start = tick_start

        snap = bridge.snapshot(depth_preprocess == "cpp")
        last_snap = snap
        quat, ang_vel, q, dq, depth_36, py_d_ms, prev_py_seq, d_stats = _unpack_snapshot(
            snap,
            depth_preprocess=depth_preprocess,
            rotate_180=rotate_180,
            near_clip=near_clip,
            far_clip=far_clip,
            prev_py_depth_seq=prev_py_seq,
            cached_py_depth=cached_py_depth,
            cached_py_stats=cached_py_stats,
            synthetic_proprio=synthetic_proprio,
        )
        cached_py_depth = depth_36
        cached_py_stats = d_stats

        _, proprio_ms, infer_ms, all_finite = runner.infer_step(
            quat, ang_vel, cmd_vel, q, dq, depth_36
        )
        tick_end = time.perf_counter()

        compute_ms = (tick_end - tick_start) * 1000.0
        cpp_snap_ms_list.append(float(snap["cpp_snapshot_ms"]))
        cpp_depth_ms_list.append(float(snap["cpp_depth_ms"]))
        py_depth_ms_list.append(float(py_d_ms))
        proprio_ms_list.append(float(proprio_ms))
        infer_ms_list.append(float(infer_ms))
        compute_ms_list.append(float(compute_ms))

        if not all_finite:
            non_finite_count += 1

        d_seq = int(snap["depth_seq"])
        if last_depth_seq is None or d_seq != last_depth_seq:
            unique_depth_ticks += 1
            consecutive_stale = 0
            last_depth_seq = d_seq
        else:
            duplicate_depth_ticks += 1
            consecutive_stale += 1
            if consecutive_stale > max_consecutive_stale:
                max_consecutive_stale = consecutive_stale

        if math.isfinite(float(snap["depth_transport_ms"])):
            depth_transport_list.append(float(snap["depth_transport_ms"]))
        if math.isfinite(float(snap["depth_age_ms"])):
            depth_age_list.append(float(snap["depth_age_ms"]))
        if math.isfinite(float(snap["imu_age_ms"])):
            imu_age_list.append(float(snap["imu_age_ms"]))
        if math.isfinite(float(snap["joint_age_ms"])):
            joint_age_list.append(float(snap["joint_age_ms"]))
        if "zero_invalid_ratio" in d_stats:
            zero_invalid_list.append(float(d_stats["zero_invalid_ratio"]))
            top_mean_list.append(float(d_stats["top_mean_m"]))
            bottom_mean_list.append(float(d_stats["bottom_mean_m"]))

        if record_minutes and tick_end >= next_minute_mark:
            minute_idx = len(minute_buckets) + 1
            slice_comp = compute_ms_list[bucket_start_idx:]
            slice_dt = loop_dt_ms_list[max(0, bucket_start_idx - 1) :]
            tel = telemetry.sample()
            cur_gc = sum(int(s.get("collections", 0)) for s in gc.get_stats())
            elapsed_bucket = max(tick_end - bucket_start_wall, 1e-6)
            cur_rx_depth = int(snap["depth_rx_count"])
            comp_sum = summarize_series(slice_comp)
            dt_sum = summarize_series(slice_dt)
            comp_ovr = int(sum(1 for x in slice_comp if x > period_ms))
            dt_ovr = int(sum(1 for x in slice_dt if x > dt_overrun_ms))
            bucket = {
                "minute": minute_idx,
                "ticks": len(slice_comp),
                "compute_p50_ms": comp_sum["p50"],
                "compute_p95_ms": comp_sum["p95"],
                "compute_p99_ms": comp_sum["p99"],
                "compute_max_ms": comp_sum["max"],
                "infer_p50_ms": summarize_series(infer_ms_list[bucket_start_idx:])["p50"],
                "infer_p99_ms": summarize_series(infer_ms_list[bucket_start_idx:])["p99"],
                "loop_dt_p99_ms": dt_sum["p99"],
                "loop_dt_max_ms": dt_sum["max"],
                "compute_overruns": comp_ovr,
                "dt_overruns": dt_ovr,
                "depth_rx_fps": round((cur_rx_depth - bucket_start_rx_depth) / elapsed_bucket, 2),
                "cpu_temp_c": tel.get("cpu_temp_c"),
                "gpu_temp_c": tel.get("gpu_temp_c"),
                "tj_temp_c": tel.get("tj_temp_c"),
                "cpu_freq_avg_mhz": tel.get("cpu_freq", {}).get("cur_mhz_avg"),
                "gpu_freq_mhz": tel.get("gpu_freq", {}).get("cur_mhz"),
                "cpu_util_pct": tel.get("cpu_util_pct"),
                "process_rss_mb": tel.get("process_rss_mb"),
                "gc_delta": cur_gc - bucket_start_gc,
            }
            minute_buckets.append(bucket)
            if verbose_label:
                total_mins = max(1, int(round(duration_sec / 60.0)))
                print(
                    f"  [{verbose_label} Min {minute_idx}/{total_mins}] "
                    f"compute p50/p99/max={bucket['compute_p50_ms']:.2f}/"
                    f"{bucket['compute_p99_ms']:.2f}/{bucket['compute_max_ms']:.2f} ms | "
                    f"dt p99/max={bucket['loop_dt_p99_ms'] or 0:.2f}/"
                    f"{bucket['loop_dt_max_ms'] or 0:.2f} ms | "
                    f"ovr={comp_ovr} | depth={bucket['depth_rx_fps']:.1f}Hz | "
                    f"cpuT={bucket['cpu_temp_c']}C gpu={bucket['gpu_freq_mhz']}MHz "
                    f"RSS={bucket['process_rss_mb']}MB",
                    flush=True,
                )
            bucket_start_idx = len(compute_ms_list)
            bucket_start_wall = tick_end
            bucket_start_rx_depth = cur_rx_depth
            bucket_start_gc = cur_gc
            next_minute_mark += 60.0

        if limiter is not None:
            sleep_ms_list.append(limiter.sleep() * 1000.0)

    total_elapsed = max(time.perf_counter() - t_loop_start, 1e-6)
    telemetry_end = telemetry.sample()
    gc_end = sum(int(s.get("collections", 0)) for s in gc.get_stats())

    # Capture final partial minute bucket if soak < 60s or has leftover >= 5s
    if record_minutes and (not minute_buckets or (len(compute_ms_list) - bucket_start_idx) >= 5):
        slice_comp = compute_ms_list[bucket_start_idx:]
        slice_dt = loop_dt_ms_list[max(0, bucket_start_idx - 1) :]
        elapsed_bucket = max(time.perf_counter() - bucket_start_wall, 1e-6)
        cur_rx_depth = int(last_snap.get("depth_rx_count", 0))
        comp_sum = summarize_series(slice_comp)
        dt_sum = summarize_series(slice_dt)
        minute_buckets.append(
            {
                "minute": len(minute_buckets) + 1,
                "ticks": len(slice_comp),
                "compute_p50_ms": comp_sum["p50"],
                "compute_p95_ms": comp_sum["p95"],
                "compute_p99_ms": comp_sum["p99"],
                "compute_max_ms": comp_sum["max"],
                "infer_p50_ms": summarize_series(infer_ms_list[bucket_start_idx:])["p50"],
                "infer_p99_ms": summarize_series(infer_ms_list[bucket_start_idx:])["p99"],
                "loop_dt_p99_ms": dt_sum["p99"],
                "loop_dt_max_ms": dt_sum["max"],
                "compute_overruns": int(sum(1 for x in slice_comp if x > period_ms)),
                "dt_overruns": int(sum(1 for x in slice_dt if x > dt_overrun_ms)),
                "depth_rx_fps": round((cur_rx_depth - bucket_start_rx_depth) / elapsed_bucket, 2),
                "cpu_temp_c": telemetry_end.get("cpu_temp_c"),
                "gpu_temp_c": telemetry_end.get("gpu_temp_c"),
                "tj_temp_c": telemetry_end.get("tj_temp_c"),
                "cpu_freq_avg_mhz": telemetry_end.get("cpu_freq", {}).get("cur_mhz_avg"),
                "gpu_freq_mhz": telemetry_end.get("gpu_freq", {}).get("cur_mhz"),
                "cpu_util_pct": telemetry_end.get("cpu_util_pct"),
                "process_rss_mb": telemetry_end.get("process_rss_mb"),
                "gc_delta": gc_end - bucket_start_gc,
            }
        )

    n_ticks = len(compute_ms_list)
    comp_overruns = int(sum(1 for x in compute_ms_list if x > period_ms))
    dt_overruns = int(sum(1 for x in loop_dt_ms_list if x > dt_overrun_ms))
    n_dt = len(loop_dt_ms_list)

    top_mean_avg = float(np.mean(top_mean_list)) if top_mean_list else None
    bottom_mean_avg = float(np.mean(bottom_mean_list)) if bottom_mean_list else None
    upright_ok: bool | None = None
    if top_mean_avg is not None and bottom_mean_avg is not None:
        # Ignore flat synthetic constant frames where top == bottom
        if abs(top_mean_avg - bottom_mean_avg) > 0.05:
            upright_ok = bool(top_mean_avg > bottom_mean_avg)

    drift_p99_ms: float | None = None
    if len(minute_buckets) >= 2:
        first_p99 = minute_buckets[0].get("compute_p99_ms")
        last_p99 = minute_buckets[-1].get("compute_p99_ms")
        if first_p99 is not None and last_p99 is not None:
            drift_p99_ms = round(float(last_p99) - float(first_p99), 4)

    return {
        "paced": paced,
        "target_rate_hz": rate_hz if paced else None,
        "elapsed_s": round(total_elapsed, 3),
        "ticks": n_ticks,
        "achieved_hz": round(n_ticks / total_elapsed, 2),
        "compute_ms": summarize_series(compute_ms_list),
        "cpp_snapshot_ms": summarize_series(cpp_snap_ms_list),
        "cpp_depth_ms": summarize_series([x for x in cpp_depth_ms_list if x > 0.0]),
        "py_depth_ms": summarize_series([x for x in py_depth_ms_list if x > 0.0]),
        "proprio_ms": summarize_series(proprio_ms_list),
        "ort_infer_ms": summarize_series(infer_ms_list),
        "loop_dt_ms": summarize_series(loop_dt_ms_list),
        "sleep_ms": summarize_series(sleep_ms_list),
        "compute_overrun_count": comp_overruns,
        "compute_overrun_rate": round(comp_overruns / max(n_ticks, 1), 6),
        "dt_overrun_count": dt_overruns,
        "dt_overrun_rate": round(dt_overruns / max(n_dt, 1), 6),
        "non_finite_count": non_finite_count,
        "depth_decode_errors": int(last_snap.get("depth_decode_errors", 0)),
        "gc_collections_delta": int(gc_end - gc_start),
        "drift_p99_ms": drift_p99_ms,
        "sensor_health": {
            "depth_resolution": f"{last_snap.get('depth_width', 0)}x{last_snap.get('depth_height', 0)}",
            "depth_encoding": str(last_snap.get("depth_encoding", "")),
            "depth_rx_count": int(last_snap.get("depth_rx_count", 0)),
            "depth_rx_fps": round(int(last_snap.get("depth_rx_count", 0)) / total_elapsed, 2),
            "unique_depth_ticks": unique_depth_ticks,
            "duplicate_depth_ticks": duplicate_depth_ticks,
            "duplicate_tick_ratio": round(duplicate_depth_ticks / max(n_ticks, 1), 4),
            "max_consecutive_stale_ticks": max_consecutive_stale,
            "depth_transport_ms": summarize_series(depth_transport_list),
            "depth_age_ms": summarize_series(depth_age_list),
            "depth_zero_invalid_mean": round(float(np.mean(zero_invalid_list)), 4)
            if zero_invalid_list
            else None,
            "depth_top_mean_m": round(top_mean_avg, 3) if top_mean_avg is not None else None,
            "depth_bottom_mean_m": round(bottom_mean_avg, 3) if bottom_mean_avg is not None else None,
            "upright_orientation_ok": upright_ok,
            "imu_rx_hz": round(int(last_snap.get("imu_rx_count", 0)) / total_elapsed, 2),
            "imu_age_ms": summarize_series(imu_age_list),
            "leg_rx_hz": round(int(last_snap.get("leg_rx_count", 0)) / total_elapsed, 2),
            "waist_rx_hz": round(int(last_snap.get("waist_rx_count", 0)) / total_elapsed, 2),
            "arm_rx_hz": round(int(last_snap.get("arm_rx_count", 0)) / total_elapsed, 2),
            "head_rx_hz": round(int(last_snap.get("head_rx_count", 0)) / total_elapsed, 2),
            "joint_age_ms": summarize_series(joint_age_list),
            "head_yaw_max_abs_deg": round(
                math.degrees(float(last_snap.get("head_yaw_max_abs_rad", 0.0))), 3
            ),
            "head_pitch_max_abs_deg": round(
                math.degrees(float(last_snap.get("head_pitch_max_abs_rad", 0.0))), 3
            ),
        },
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "per_minute": minute_buckets,
    }


# ---------------------------------------------------------------------------
# --env-check implementation
# ---------------------------------------------------------------------------
def run_env_check(args: argparse.Namespace) -> dict[str, Any]:
    telemetry = JetsonTelemetryReader()
    static_info = telemetry.read_static_platform_info()
    live_sample = telemetry.sample()

    # Check Python / ORT / pybind11
    pkg_info: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version.replace("\n", " "),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "numpy": np.__version__,
    }
    try:
        import onnxruntime as ort

        pkg_info["onnxruntime"] = {
            "installed": True,
            "version": ort.__version__,
            "available_providers": list(ort.get_available_providers()),
            "device": ort.get_device(),
        }
    except Exception as exc:
        pkg_info["onnxruntime"] = {"installed": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        import pybind11

        pkg_info["pybind11"] = {
            "installed": True,
            "version": pybind11.__version__,
            "cmake_dir": pybind11.get_cmake_dir(),
        }
    except Exception as exc:
        pkg_info["pybind11"] = {
            "installed": False,
            "system_header_exists": Path("/usr/include/pybind11/pybind11.h").exists(),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Toolchain & ROS 2 paths
    toolchain = {
        tool: _run_cmd_safe([tool, "--version"])
        for tool in ("g++", "cmake", "make")
    }
    ros_env = {
        k: os.environ.get(k)
        for k in (
            "ROS_DISTRO",
            "ROS_DOMAIN_ID",
            "ROS_LOCALHOST_ONLY",
            "FASTRTPS_DEFAULT_PROFILES_FILE",
            "CYCLONEDDS_URI",
            "RMW_IMPLEMENTATION",
        )
    }
    aimdk_prefixes = []
    for p in (os.environ.get("AMENT_PREFIX_PATH", "") + ":" + os.environ.get("CMAKE_PREFIX_PATH", "")).split(":"):
        if p and (Path(p) / "share" / "aimdk_msgs" / "cmake" / "aimdk_msgsConfig.cmake").is_file():
            if p not in aimdk_prefixes:
                aimdk_prefixes.append(p)

    # Check compiled C++ bridge and optionally run a 1.5s read-only topic audit
    bridge_status: dict[str, Any] = {"built": False}
    topic_audit: dict[str, Any] | None = None
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        import _ssr_ros2_bridge as bridge_mod

        bridge_status = {
            "built": True,
            "path": getattr(bridge_mod, "__file__", None),
            "read_only": bool(getattr(bridge_mod, "READ_ONLY", False)),
            "canonical_joint_count": len(getattr(bridge_mod, "CANONICAL_JOINT_NAMES", [])),
        }
        if not args.no_ros_probe:
            cfg = bridge_mod.BridgeConfig()
            cfg.depth_topic = args.depth_topic
            cfg.imu_topic = args.imu_topic
            cfg.leg_topic = args.leg_topic
            cfg.waist_topic = args.waist_topic
            cfg.arm_topic = args.arm_topic
            cfg.head_topic = args.head_topic
            cfg.rotate_depth_180 = bool(args.rotate_180)
            if args.domain_id is not None:
                cfg.domain_id = int(args.domain_id)
            with bridge_mod.SsrRos2ShadowBridge(cfg) as br:
                time.sleep(1.5)
                topic_audit = br.audit_topics()
    except Exception as exc:
        bridge_status = {"built": False, "error": f"{type(exc).__name__}: {exc}"}

    model_info: dict[str, Any] = {"path": str(args.model_path), "exists": args.model_path.is_file()}
    if args.model_path.is_file():
        model_info["size_mb"] = round(args.model_path.stat().st_size / (1024.0 * 1024.0), 2)

    report = {
        "mode": "env-check",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": static_info,
        "telemetry": live_sample,
        "packages": pkg_info,
        "toolchain": toolchain,
        "ros_env": ros_env,
        "aimdk_msgs_prefixes": aimdk_prefixes,
        "cpp_bridge": bridge_status,
        "topic_audit": topic_audit,
        "model": model_info,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "env_check.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("SSR Head Policy Orin NX Environment Check")
    print("=" * 72)
    print(f"Device    : {static_info.get('device_model')} (Docker={static_info.get('in_docker')})")
    print(f"CPUs      : {static_info.get('cpu_count')} | freq={live_sample['cpu_freq']}")
    print(f"GPU freq  : {live_sample['gpu_freq']}")
    print(
        f"Thermals  : cpu={live_sample['cpu_temp_c']}C, gpu={live_sample['gpu_temp_c']}C, "
        f"tj={live_sample['tj_temp_c']}C"
    )
    print(
        f"Python    : {pkg_info['python_executable']} (conda={pkg_info['conda_default_env']}, "
        f"numpy={pkg_info['numpy']})"
    )
    print(f"ORT       : {pkg_info['onnxruntime']}")
    print(f"pybind11  : {pkg_info['pybind11']}")
    print(f"aimdk_msgs: {aimdk_prefixes or 'NOT FOUND in AMENT_PREFIX_PATH'}")
    print(f"C++ bridge: {bridge_status}")
    print(f"Model     : {model_info}")
    if topic_audit is not None:
        print("Live ROS 2 Topic Audit (1.5s probe):")
        for k, v in topic_audit["topics"].items():
            pubs = ", ".join(
                f"{p['node_namespace'].rstrip('/')}/{p['node_name']}({p['reliability']}/{p['durability']})"
                for p in v["publishers"]
            )
            print(f"  {k:12s} {v['topic']:45s} rx={v['rx_count']:5d} pubs=[{pubs}]")
        print(
            f"  Canonical joints seen: {len(topic_audit['seen_canonical_joints'])}/{NUM_ACTIONS} "
            f"(missing={len(topic_audit['missing_canonical_joints'])})"
        )
    print(f"\nSaved: {out_path}")
    return report


# ---------------------------------------------------------------------------
# Report formatting (summary.txt + per_minute.csv + report.json)
# ---------------------------------------------------------------------------
def format_summary_text(report: dict[str, Any]) -> str:
    lines: list[str] = []
    v = report["verdict"]
    soak = report["stage2_soak"]
    sh = soak["sensor_health"]
    lines.append("=" * 78)
    lines.append("AgiBot X2 Ultra Head-Camera SSR Policy — 50 Hz Stress Test Summary")
    lines.append("=" * 78)
    lines.append(f"Verdict          : {v['verdict']}")
    if v["fail_reasons"]:
        for r in v["fail_reasons"]:
            lines.append(f"  [FAIL] {r}")
    if v["warnings"]:
        for w in v["warnings"]:
            lines.append(f"  [WARN] {w}")
    lines.append(f"Timestamp        : {report['timestamp']}")
    lines.append(
        f"Platform         : {report['platform'].get('device_model') or report['platform'].get('platform')} "
        f"(Docker={report['platform'].get('in_docker')}, CPUs={report['platform'].get('cpu_count')})"
    )
    lines.append(
        f"Model            : {report['model']['path']} "
        f"(camera_preset={report['model']['camera_preset']}, "
        f"history={report['model']['history_len']}, gru={report['model']['gru_dim']})"
    )
    lines.append(
        f"Depth Preprocess : {report['config']['depth_preprocess']} "
        f"(rotate_180={report['config']['rotate_180']}, clip=[{report['config']['near_clip']}, {report['config']['far_clip']}] m)"
    )
    lines.append(f"Selected Backend : {report['selected_candidate']} (providers={report['selected_providers']})")
    lines.append("")

    if report["stage1_sweep"]:
        lines.append("[Stage 1] ONNX Runtime Backend & Thread Sweep (Live C++ ROS 2 Snapshots)")
        lines.append(
            f"  {'Candidate':16s} {'Parity':7s} {'BurstFPS':9s} {'BurstP50':9s} "
            f"{'PacedP50':9s} {'PacedP99':9s} {'PacedMax':9s} {'Ovr':5s} {'InfP50':8s}"
        )
        for row in report["stage1_sweep"]:
            if row.get("error"):
                lines.append(f"  {row['candidate']:16s} ERROR: {row['error']}")
                continue
            p_ok = "OK" if row["parity"]["passed"] else "FAIL"
            b = row["burst"]
            p = row["paced"]
            lines.append(
                f"  {row['candidate']:16s} {p_ok:7s} "
                f"{b['achieved_hz']:8.1f}  "
                f"{(b['compute_ms']['p50'] or 0):8.2f}  "
                f"{(p['compute_ms']['p50'] or 0):8.2f}  "
                f"{(p['compute_ms']['p99'] or 0):8.2f}  "
                f"{(p['compute_ms']['max'] or 0):8.2f}  "
                f"{p['compute_overrun_count']:4d}  "
                f"{(p['ort_infer_ms']['p50'] or 0):7.2f}"
            )
        lines.append("")

    lines.append(
        f"[Stage 2] Sustained {report['config']['rate_hz']:.0f} Hz Thermal Soak "
        f"({soak['elapsed_s']:.1f} s, {soak['ticks']} ticks, achieved {soak['achieved_hz']:.2f} Hz)"
    )
    for label, key in (
        ("Total Compute (ms)", "compute_ms"),
        ("  C++ Snapshot (ms)", "cpp_snapshot_ms"),
        ("  C++ Depth (ms)", "cpp_depth_ms"),
        ("  Py Depth (ms)", "py_depth_ms"),
        ("  Proprio Build (ms)", "proprio_ms"),
        ("  ORT Inference (ms)", "ort_infer_ms"),
        ("Loop Period dt (ms)", "loop_dt_ms"),
        ("Sleep Margin (ms)", "sleep_ms"),
    ):
        s = soak[key]
        if s["count"] == 0:
            continue
        lines.append(
            f"  {label:20s}: p50={s['p50']:6.2f} | p95={s['p95']:6.2f} | "
            f"p99={s['p99']:6.2f} | max={s['max']:6.2f} (mean={s['mean']:6.2f}, n={s['count']})"
        )
    lines.append(
        f"  Overruns            : compute>{1000.0 / report['config']['rate_hz']:.1f}ms = "
        f"{soak['compute_overrun_count']} ({soak['compute_overrun_rate'] * 100:.4f}%) | "
        f"dt>{1000.0 / report['config']['rate_hz'] + report['config']['dt_overrun_margin_ms']:.1f}ms = "
        f"{soak['dt_overrun_count']} ({soak['dt_overrun_rate'] * 100:.4f}%)"
    )
    lines.append(
        f"  Thermal/Clock/GC    : drift_p99={soak['drift_p99_ms']} ms | "
        f"cpuT {soak['telemetry_start'].get('cpu_temp_c')}->{soak['telemetry_end'].get('cpu_temp_c')} C | "
        f"gpuT {soak['telemetry_start'].get('gpu_temp_c')}->{soak['telemetry_end'].get('gpu_temp_c')} C | "
        f"RSS {soak['telemetry_start'].get('process_rss_mb')}->{soak['telemetry_end'].get('process_rss_mb')} MB | "
        f"GC={soak['gc_collections_delta']}"
    )
    lines.append("")

    lines.append("[Sensor Stream Health (Real C++ rclcpp Reception)]")
    lines.append(
        f"  Depth Stream        : {sh['depth_resolution']} {sh['depth_encoding']} | "
        f"rx_fps={sh['depth_rx_fps']:.2f} Hz | dup_ticks={sh['duplicate_tick_ratio'] * 100:.1f}% | "
        f"max_stale={sh['max_consecutive_stale_ticks']} ticks | decode_err={soak['depth_decode_errors']}"
    )
    dt_tr = sh["depth_transport_ms"]
    dt_ag = sh["depth_age_ms"]
    lines.append(
        f"  Depth Latency (ms)  : transport p50/p95/max={dt_tr['p50']}/{dt_tr['p95']}/{dt_tr['max']} | "
        f"age_at_tick p50/p95/max={dt_ag['p50']}/{dt_ag['p95']}/{dt_ag['max']}"
    )
    lines.append(
        f"  Depth Quality       : zero_invalid={sh['depth_zero_invalid_mean']} | "
        f"top_mean={sh['depth_top_mean_m']} m vs bottom_mean={sh['depth_bottom_mean_m']} m "
        f"(upright_ok={sh['upright_orientation_ok']})"
    )
    lines.append(
        f"  Proprio Streams     : imu={sh['imu_rx_hz']:.1f}Hz (age_p95={sh['imu_age_ms']['p95']}ms) | "
        f"leg={sh['leg_rx_hz']:.1f}Hz | waist={sh['waist_rx_hz']:.1f}Hz | arm={sh['arm_rx_hz']:.1f}Hz "
        f"(joint_age_p95={sh['joint_age_ms']['p95']}ms)"
    )
    lines.append(
        f"  Head Joint Monitor  : head={sh['head_rx_hz']:.1f}Hz | "
        f"max|yaw|={sh['head_yaw_max_abs_deg']:.3f} deg | max|pitch|={sh['head_pitch_max_abs_deg']:.3f} deg"
    )
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


def write_per_minute_csv(path: Path, buckets: list[dict[str, Any]]) -> None:
    if not buckets:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(buckets[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in buckets:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Main 3-stage stress test entry point
# ---------------------------------------------------------------------------
def run_stress_test(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    bridge_mod = _import_bridge()
    if not args.model_path.is_file():
        raise SystemExit(f"ONNX model not found: {args.model_path}")

    telemetry = JetsonTelemetryReader()
    static_platform = telemetry.read_static_platform_info()
    avail_providers = list(ort.get_available_providers())

    # Resolve candidate list
    if args.candidates:
        candidates = [OrtCandidate.parse(tok) for tok in args.candidates.split(",") if tok.strip()]
    else:
        candidates = build_default_candidates(avail_providers, os.cpu_count() or 4)
    if not candidates:
        raise SystemExit("No ONNX Runtime candidates specified.")

    # Build C++ read-only ROS 2 shadow bridge config
    bcfg = bridge_mod.BridgeConfig()
    bcfg.node_name = args.node_name
    bcfg.depth_topic = args.depth_topic
    bcfg.imu_topic = args.imu_topic
    bcfg.leg_topic = args.leg_topic
    bcfg.waist_topic = args.waist_topic
    bcfg.arm_topic = args.arm_topic
    bcfg.head_topic = args.head_topic
    bcfg.target_size = CROP_SIZE
    bcfg.near_clip = float(args.near_clip)
    bcfg.far_clip = float(args.far_clip)
    bcfg.rotate_depth_180 = bool(args.rotate_180)
    if args.domain_id is not None:
        bcfg.domain_id = int(args.domain_id)

    cmd_vel = (float(args.cmd_vx), float(args.cmd_vy), float(args.cmd_wz))
    thresholds = VerdictThresholds(
        rate_hz=float(args.rate_hz),
        pass_compute_p99_ms=float(args.pass_p99_ms),
        pass_compute_max_ms=float(args.pass_max_ms),
        warn_compute_p99_ms=float(args.warn_p99_ms),
        warn_compute_overrun_rate=float(args.warn_overrun_rate),
        dt_overrun_margin_ms=float(args.dt_overrun_margin_ms),
        pass_dt_overrun_rate=float(args.pass_dt_overrun_rate),
        min_depth_rx_fps=float(args.min_depth_fps),
        max_consecutive_stale_ticks=int(args.max_stale_ticks),
    )

    print(f"[SSR Stress Test] Loading model: {args.model_path}")
    print(f"[SSR Stress Test] ORT v{ort.__version__}, available providers: {avail_providers}")
    print(
        f"[SSR Stress Test] Starting 100% READ-ONLY C++ rclcpp bridge "
        f"(depth={bcfg.depth_topic}, rotate_180={bcfg.rotate_depth_180}, "
        f"depth_preprocess={args.depth_preprocess}) ..."
    )

    with bridge_mod.SsrRos2ShadowBridge(bcfg) as bridge:
        # Wait for live depth (always required) + proprio (unless --allow-synthetic-proprio)
        t_wait0 = time.perf_counter()
        ready_depth = False
        ready_proprio = False
        while time.perf_counter() - t_wait0 < float(args.wait_timeout):
            snap = bridge.snapshot(args.depth_preprocess == "cpp")
            ready_depth = bool(snap["has_depth"])
            ready_proprio = bool(snap["ready_proprio"])
            if ready_depth and (ready_proprio or args.allow_synthetic_proprio):
                break
            time.sleep(0.05)

        topic_audit = bridge.audit_topics()
        print("\n[Topic & Joint Audit (100% Read-Only)]")
        for key, info in topic_audit["topics"].items():
            pubs = ", ".join(
                f"{p['node_namespace'].rstrip('/')}/{p['node_name']}({p['reliability']}/{p['durability']})"
                for p in info["publishers"]
            )
            print(f"  {key:12s} {info['topic']:46s} rx={info['rx_count']:5d} pubs=[{pubs}]")
        print(
            f"  Canonical 21 joints seen: {len(topic_audit['seen_canonical_joints'])}/{NUM_ACTIONS} "
            f"| missing={topic_audit['missing_canonical_joints']}"
        )
        if topic_audit["unknown_joint_names"]:
            print(f"  Non-policy joints observed (ignored): {topic_audit['unknown_joint_names']}")

        if not ready_depth:
            raise SystemExit(
                f"\nERROR: No depth frame received on {bcfg.depth_topic} within {args.wait_timeout:.1f}s.\n"
                "Ensure orbbec_camera is running and ROS 2 DDS env is sourced."
            )
        if not ready_proprio and not args.allow_synthetic_proprio:
            raise SystemExit(
                f"\nERROR: Proprioception topics not all ready within {args.wait_timeout:.1f}s "
                f"(imu={snap['has_imu']}, leg={snap['has_leg']}, waist={snap['has_waist']}, arm={snap['has_arm']}).\n"
                "Pass --allow-synthetic-proprio if motor HAL is powered off and you want to test "
                "live 60 Hz depth + inference only."
            )

        using_synthetic_proprio = bool(args.allow_synthetic_proprio and not ready_proprio)
        if using_synthetic_proprio:
            print(
                "[WARN] Motor/IMU HAL not all active; using synthetic standing proprioception "
                "with LIVE C++ ROS 2 depth stream."
            )

        # Build golden FP32 reference sequence using cpu:1
        ref_cand = OrtCandidate.parse("cpu:1")
        ref_runner = OrtPolicySession(args.model_path, ref_cand)
        if ref_runner.camera_preset is not None and ref_runner.camera_preset != "head":
            print(
                f"[WARN] Model metadata camera_preset={ref_runner.camera_preset!r} (expected 'head')!"
            )

        parity_seq = capture_parity_sequence(
            bridge,
            num_steps=20,
            depth_preprocess=args.depth_preprocess,
            rotate_180=bool(args.rotate_180),
            near_clip=float(args.near_clip),
            far_clip=float(args.far_clip),
            synthetic_proprio=using_synthetic_proprio,
            cmd_vel=cmd_vel,
        )
        ref_acts, ref_hs, ref_finite = run_parity_rollout(ref_runner, parity_seq, cmd_vel)
        if not ref_finite:
            raise SystemExit("ERROR: Golden cpu:1 FP32 reference produced non-finite outputs!")

        # ------------------------------------------------------------------
        # Stage 1: Backend & Thread Sweep
        # ------------------------------------------------------------------
        sweep_results: list[dict[str, Any]] = []
        parity_by_name: dict[str, dict[str, Any]] = {}
        active_providers_by_name: dict[str, list[str]] = {}

        if not args.skip_sweep:
            print(
                f"\n[Stage 1] Sweeping {len(candidates)} ONNX Runtime candidates "
                f"(warmup={args.warmup_steps}, burst={args.sweep_burst_sec:.1f}s, "
                f"paced={args.sweep_paced_sec:.1f}s @ {args.rate_hz:.0f} Hz) ..."
            )
            for cand in candidates:
                print(f"  -> Testing {cand.name} ...", flush=True)
                try:
                    runner = ref_runner if cand == ref_cand else OrtPolicySession(args.model_path, cand)
                    active_providers_by_name[cand.name] = runner.active_providers
                    cand_acts, cand_hs, cand_finite = run_parity_rollout(runner, parity_seq, cmd_vel)
                    act_diff = float(np.max(np.abs(cand_acts - ref_acts)))
                    h_diff = float(np.max(np.abs(cand_hs - ref_hs)))
                    parity_info = {
                        "all_finite": cand_finite,
                        "action_max_abs_diff": round(act_diff, 8),
                        "gru_max_abs_diff": round(h_diff, 8),
                        "passed": bool(
                            cand_finite
                            and act_diff <= thresholds.parity_max_abs_diff
                            and h_diff <= thresholds.parity_max_abs_diff
                        ),
                    }
                    parity_by_name[cand.name] = parity_info

                    # Warmup ticks
                    for _ in range(int(args.warmup_steps)):
                        s = bridge.snapshot(args.depth_preprocess == "cpp")
                        q_w, w_b, q_c, dq_c, d_36, _, _, _ = _unpack_snapshot(
                            s,
                            depth_preprocess=args.depth_preprocess,
                            rotate_180=bool(args.rotate_180),
                            near_clip=float(args.near_clip),
                            far_clip=float(args.far_clip),
                            prev_py_depth_seq=-1,
                            cached_py_depth=np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32),
                            cached_py_stats={},
                            synthetic_proprio=using_synthetic_proprio,
                        )
                        runner.infer_step(q_w, w_b, cmd_vel, q_c, dq_c, d_36)

                    burst = run_timed_loop(
                        bridge,
                        runner,
                        telemetry,
                        duration_sec=float(args.sweep_burst_sec),
                        paced=False,
                        rate_hz=float(args.rate_hz),
                        depth_preprocess=args.depth_preprocess,
                        rotate_180=bool(args.rotate_180),
                        near_clip=float(args.near_clip),
                        far_clip=float(args.far_clip),
                        synthetic_proprio=using_synthetic_proprio,
                        cmd_vel=cmd_vel,
                        dt_overrun_margin_ms=float(args.dt_overrun_margin_ms),
                    )
                    paced = run_timed_loop(
                        bridge,
                        runner,
                        telemetry,
                        duration_sec=float(args.sweep_paced_sec),
                        paced=True,
                        rate_hz=float(args.rate_hz),
                        depth_preprocess=args.depth_preprocess,
                        rotate_180=bool(args.rotate_180),
                        near_clip=float(args.near_clip),
                        far_clip=float(args.far_clip),
                        synthetic_proprio=using_synthetic_proprio,
                        cmd_vel=cmd_vel,
                        dt_overrun_margin_ms=float(args.dt_overrun_margin_ms),
                    )
                    sweep_results.append(
                        {
                            "candidate": cand.name,
                            "config": asdict(cand),
                            "active_providers": runner.active_providers,
                            "parity": parity_info,
                            "burst": burst,
                            "paced": paced,
                        }
                    )
                    print(
                        f"     burst={burst['achieved_hz']:.1f}Hz (p50={burst['compute_ms']['p50']:.2f}ms) | "
                        f"paced p50/p99/max={paced['compute_ms']['p50']:.2f}/"
                        f"{paced['compute_ms']['p99']:.2f}/{paced['compute_ms']['max']:.2f}ms | "
                        f"ovr={paced['compute_overrun_count']} | parity={'OK' if parity_info['passed'] else 'FAIL'}",
                        flush=True,
                    )
                except Exception as exc:
                    sweep_results.append({"candidate": cand.name, "error": str(exc)})
                    print(f"     [SKIP/ERROR] {cand.name}: {exc}", flush=True)

        # Select Stage 2 soak candidate
        if args.soak_candidate:
            selected_cand = OrtCandidate.parse(args.soak_candidate)
        else:
            valid_rows = [
                r
                for r in sweep_results
                if not r.get("error")
                and r["parity"]["passed"]
                and r["paced"]["compute_ms"]["p99"] is not None
            ]
            if valid_rows:
                best_row = min(
                    valid_rows,
                    key=lambda r: (
                        r["paced"]["compute_overrun_count"],
                        r["paced"]["compute_ms"]["p99"],
                        r["paced"]["compute_ms"]["max"],
                    ),
                )
                selected_cand = OrtCandidate.parse(best_row["candidate"])
            else:
                selected_cand = candidates[0]

        soak_runner = OrtPolicySession(args.model_path, selected_cand)
        if selected_cand.name not in parity_by_name:
            cand_acts, cand_hs, cand_finite = run_parity_rollout(soak_runner, parity_seq, cmd_vel)
            act_diff = float(np.max(np.abs(cand_acts - ref_acts)))
            h_diff = float(np.max(np.abs(cand_hs - ref_hs)))
            parity_by_name[selected_cand.name] = {
                "all_finite": cand_finite,
                "action_max_abs_diff": round(act_diff, 8),
                "gru_max_abs_diff": round(h_diff, 8),
                "passed": bool(
                    cand_finite
                    and act_diff <= thresholds.parity_max_abs_diff
                    and h_diff <= thresholds.parity_max_abs_diff
                ),
            }
        selected_parity = parity_by_name[selected_cand.name]
        selected_providers = soak_runner.active_providers

        # Warmup before soak
        for _ in range(int(args.warmup_steps)):
            s = bridge.snapshot(args.depth_preprocess == "cpp")
            q_w, w_b, q_c, dq_c, d_36, _, _, _ = _unpack_snapshot(
                s,
                depth_preprocess=args.depth_preprocess,
                rotate_180=bool(args.rotate_180),
                near_clip=float(args.near_clip),
                far_clip=float(args.far_clip),
                prev_py_depth_seq=-1,
                cached_py_depth=np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32),
                cached_py_stats={},
                synthetic_proprio=using_synthetic_proprio,
            )
            soak_runner.infer_step(q_w, w_b, cmd_vel, q_c, dq_c, d_36)

        # ------------------------------------------------------------------
        # Stage 2: Sustained 50 Hz Thermal Soak
        # ------------------------------------------------------------------
        print(
            f"\n[Stage 2] Sustained {args.rate_hz:.0f} Hz soak on '{selected_cand.name}' "
            f"for {args.soak_sec:.1f} s ..."
        )
        soak_result = run_timed_loop(
            bridge,
            soak_runner,
            telemetry,
            duration_sec=float(args.soak_sec),
            paced=True,
            rate_hz=float(args.rate_hz),
            depth_preprocess=args.depth_preprocess,
            rotate_180=bool(args.rotate_180),
            near_clip=float(args.near_clip),
            far_clip=float(args.far_clip),
            synthetic_proprio=using_synthetic_proprio,
            cmd_vel=cmd_vel,
            dt_overrun_margin_ms=float(args.dt_overrun_margin_ms),
            record_minutes=True,
            verbose_label=f"Soak {selected_cand.name}",
        )

    # ----------------------------------------------------------------------
    # Stage 3: Verdict & Reports
    # ----------------------------------------------------------------------
    verdict = evaluate_verdict(
        soak_result,
        selected_parity,
        thresholds,
        synthetic_proprio=using_synthetic_proprio,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": static_platform,
        "ort_version": ort.__version__,
        "ort_available_providers": avail_providers,
        "model": {
            "path": str(args.model_path.resolve()),
            "size_mb": round(args.model_path.stat().st_size / (1024.0 * 1024.0), 2),
            "camera_preset": soak_runner.camera_preset,
            "history_len": soak_runner.history_len,
            "gru_dim": soak_runner.gru_dim,
        },
        "config": {
            "rate_hz": float(args.rate_hz),
            "depth_preprocess": args.depth_preprocess,
            "rotate_180": bool(args.rotate_180),
            "near_clip": float(args.near_clip),
            "far_clip": float(args.far_clip),
            "allow_synthetic_proprio": bool(args.allow_synthetic_proprio),
            "using_synthetic_proprio": using_synthetic_proprio,
            "cmd_vel": list(cmd_vel),
            "dt_overrun_margin_ms": float(args.dt_overrun_margin_ms),
            "topics": {
                "depth_image": bcfg.depth_topic,
                "imu_state": bcfg.imu_topic,
                "leg_state": bcfg.leg_topic,
                "waist_state": bcfg.waist_topic,
                "arm_state": bcfg.arm_topic,
                "head_state": bcfg.head_topic,
            },
        },
        "topic_audit": topic_audit,
        "selected_candidate": selected_cand.name,
        "selected_providers": selected_providers,
        "selected_parity": selected_parity,
        "stage1_sweep": sweep_results,
        "stage2_soak": soak_result,
        "verdict": verdict,
    }

    summary_txt = format_summary_text(report)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "summary.txt").write_text(summary_txt, encoding="utf-8")
    write_per_minute_csv(run_dir / "per_minute.csv", soak_result.get("per_minute", []))

    print("\n" + summary_txt)
    print(f"Reports written to: {run_dir}")
    print(f"  - {run_dir / 'summary.txt'}")
    print(f"  - {run_dir / 'report.json'}")
    print(f"  - {run_dir / 'per_minute.csv'}")
    return report


def _str_to_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {val!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    default_model = Path(__file__).resolve().parent / "policy.onnx"
    default_out = Path(__file__).resolve().parent / "results"
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--env-check",
        action="store_true",
        help="Run hardware/toolchain/ORT/ROS 2 environment check and exit (no policy soak).",
    )
    ap.add_argument(
        "--no-ros-probe",
        action="store_true",
        help="In --env-check mode, skip the 1.5s live ROS 2 topic probe.",
    )
    ap.add_argument(
        "--model-path",
        type=Path,
        default=default_model,
        help="Path to head-camera policy.onnx (default: ./policy.onnx).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Directory for timestamped report outputs (default: ./results).",
    )
    ap.add_argument("--node-name", type=str, default="ssr_head_stress_bridge")
    ap.add_argument(
        "--domain-id",
        type=int,
        default=None,
        help="Optional ROS_DOMAIN_ID override (default: inherit active container ROS env).",
    )
    ap.add_argument("--depth-topic", type=str, default=DEFAULT_TOPICS["depth_image"])
    ap.add_argument("--imu-topic", type=str, default=DEFAULT_TOPICS["imu_state"])
    ap.add_argument("--leg-topic", type=str, default=DEFAULT_TOPICS["leg_state"])
    ap.add_argument("--waist-topic", type=str, default=DEFAULT_TOPICS["waist_state"])
    ap.add_argument("--arm-topic", type=str, default=DEFAULT_TOPICS["arm_state"])
    ap.add_argument("--head-topic", type=str, default=DEFAULT_TOPICS["head_state"])
    ap.add_argument(
        "--depth-preprocess",
        choices=("cpp", "python"),
        default="cpp",
        help="Run Masked-Valid 36x36 depth preprocessing in C++ (default) or Python.",
    )
    ap.add_argument(
        "--rotate-180",
        type=_str_to_bool,
        default=True,
        help="Rotate head depth image 180 deg upright (default: true for real X2 Gemini 335).",
    )
    ap.add_argument("--near-clip", type=float, default=DEPTH_MIN_M)
    ap.add_argument("--far-clip", type=float, default=DEPTH_MAX_M)
    ap.add_argument(
        "--allow-synthetic-proprio",
        action="store_true",
        help="Allow running with live depth only (using nominal standing proprio) when motor HAL is off.",
    )
    ap.add_argument("--wait-timeout", type=float, default=5.0, help="Seconds to wait for ROS topics.")
    ap.add_argument("--rate-hz", type=float, default=50.0, help="Target policy frequency (default: 50 Hz).")
    ap.add_argument("--cmd-vx", type=float, default=0.5, help="Fixed forward command fed to policy (m/s).")
    ap.add_argument("--cmd-vy", type=float, default=0.0)
    ap.add_argument("--cmd-wz", type=float, default=0.0)
    ap.add_argument(
        "--candidates",
        type=str,
        default=None,
        help="Comma-separated ORT candidates (e.g. 'cpu:1,cpu:2,cpu:4,cpu:4:nospin,cuda').",
    )
    ap.add_argument("--skip-sweep", action="store_true", help="Skip Stage 1 sweep and run Stage 2 soak directly.")
    ap.add_argument(
        "--soak-candidate",
        type=str,
        default=None,
        help="Force a specific ORT candidate for Stage 2 soak (default: best from Stage 1).",
    )
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--sweep-burst-sec", type=float, default=3.0)
    ap.add_argument("--sweep-paced-sec", type=float, default=10.0)
    ap.add_argument("--soak-sec", type=float, default=300.0, help="Stage 2 soak duration in seconds (default: 300s = 5 min).")
    # Verdict thresholds
    ap.add_argument("--pass-p99-ms", type=float, default=12.0)
    ap.add_argument("--pass-max-ms", type=float, default=18.0)
    ap.add_argument("--warn-p99-ms", type=float, default=16.0)
    ap.add_argument("--warn-overrun-rate", type=float, default=0.001)
    ap.add_argument("--dt-overrun-margin-ms", type=float, default=2.0)
    ap.add_argument("--pass-dt-overrun-rate", type=float, default=0.001)
    ap.add_argument("--min-depth-fps", type=float, default=45.0)
    ap.add_argument("--max-stale-ticks", type=int, default=5)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.env_check:
        run_env_check(args)
        return 0
    report = run_stress_test(args)
    return 0 if report["verdict"]["verdict"] in ("PASS", "WARN") else 2


if __name__ == "__main__":
    raise SystemExit(main())
