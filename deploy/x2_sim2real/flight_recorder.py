"""Opt-in pre-allocated circular flight recorder for real-robot SSR runs (``--record``).

Disabled by default for zero memory/CPU overhead during normal 50 Hz deployment.
When enabled, records each control tick into fixed-size NumPy ring buffers and writes
a chronological ``.npz`` + ``metadata.json`` pair on shutdown.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from x2_constants import FULL_JOINT_NAMES, NUM_ACTIONS, NUM_FULL_JOINTS


class CircularFlightRecorder:
    """Fixed-capacity pre-allocated NumPy circular telemetry recorder."""

    def __init__(self, max_steps: int = 15000) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.max_steps = int(max_steps)
        self.write_idx = 0
        self.total_recorded = 0

        self.t_mono = np.zeros(self.max_steps, dtype=np.float64)
        self.mode_id = np.zeros(self.max_steps, dtype=np.int8)
        self.cmd_vel = np.zeros((self.max_steps, 3), dtype=np.float32)
        self.quat_wxyz = np.zeros((self.max_steps, 4), dtype=np.float32)
        self.ang_vel = np.zeros((self.max_steps, 3), dtype=np.float32)
        self.q_31 = np.zeros((self.max_steps, NUM_FULL_JOINTS), dtype=np.float32)
        self.dq_31 = np.zeros((self.max_steps, NUM_FULL_JOINTS), dtype=np.float32)
        self.q_target_31 = np.zeros((self.max_steps, NUM_FULL_JOINTS), dtype=np.float32)
        self.clipped_action_21 = np.zeros((self.max_steps, NUM_ACTIONS), dtype=np.float32)
        self.depth_age_s = np.zeros(self.max_steps, dtype=np.float32)
        self.depth_valid_min_m = np.zeros(self.max_steps, dtype=np.float32)
        self.depth_zero_ratio = np.zeros(self.max_steps, dtype=np.float32)
        self.depth_stall = np.zeros(self.max_steps, dtype=np.bool_)
        self.infer_ms = np.zeros(self.max_steps, dtype=np.float32)
        self.tick_ms = np.zeros(self.max_steps, dtype=np.float32)

    def record(
        self,
        *,
        t_mono: float,
        mode_id: int,
        cmd_vel: tuple[float, float, float],
        quat_wxyz: np.ndarray,
        ang_vel: np.ndarray,
        q_31: np.ndarray,
        dq_31: np.ndarray,
        q_target_31: np.ndarray,
        clipped_action_21: np.ndarray,
        depth_age_s: float,
        depth_valid_min_m: float,
        depth_zero_ratio: float,
        depth_stall: bool,
        infer_ms: float,
        tick_ms: float,
    ) -> None:
        i = self.write_idx
        self.t_mono[i] = t_mono
        self.mode_id[i] = mode_id
        self.cmd_vel[i] = cmd_vel
        self.quat_wxyz[i] = quat_wxyz
        self.ang_vel[i] = ang_vel
        self.q_31[i] = q_31
        self.dq_31[i] = dq_31
        self.q_target_31[i] = q_target_31
        self.clipped_action_21[i] = clipped_action_21
        self.depth_age_s[i] = depth_age_s
        self.depth_valid_min_m[i] = depth_valid_min_m
        self.depth_zero_ratio[i] = depth_zero_ratio
        self.depth_stall[i] = depth_stall
        self.infer_ms[i] = infer_ms
        self.tick_ms[i] = tick_ms

        self.write_idx = (i + 1) % self.max_steps
        self.total_recorded += 1

    def _ordered_indices(self) -> np.ndarray:
        if self.total_recorded == 0:
            return np.empty(0, dtype=np.int64)
        if self.total_recorded <= self.max_steps:
            return np.arange(self.total_recorded, dtype=np.int64)
        first = np.arange(self.write_idx, self.max_steps, dtype=np.int64)
        second = np.arange(0, self.write_idx, dtype=np.int64)
        return np.concatenate((first, second))

    def save(
        self, output_dir: str | Path, metadata: dict[str, Any] | None = None
    ) -> tuple[Path, Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        npz_path = out_dir / f"{stamp}_ssr_real.npz"
        meta_path = out_dir / f"{stamp}_metadata.json"

        idx = self._ordered_indices()
        np.savez_compressed(
            npz_path,
            t_mono=self.t_mono[idx],
            mode_id=self.mode_id[idx],
            cmd_vel=self.cmd_vel[idx],
            quat_wxyz=self.quat_wxyz[idx],
            ang_vel=self.ang_vel[idx],
            q_31=self.q_31[idx],
            dq_31=self.dq_31[idx],
            q_target_31=self.q_target_31[idx],
            clipped_action_21=self.clipped_action_21[idx],
            depth_age_s=self.depth_age_s[idx],
            depth_valid_min_m=self.depth_valid_min_m[idx],
            depth_zero_ratio=self.depth_zero_ratio[idx],
            depth_stall=self.depth_stall[idx],
            infer_ms=self.infer_ms[idx],
            tick_ms=self.tick_ms[idx],
        )

        meta_payload: dict[str, Any] = {
            "timestamp": stamp,
            "steps_saved": int(idx.size),
            "total_steps_recorded": int(self.total_recorded),
            "ring_capacity": int(self.max_steps),
            "wrapped": bool(self.total_recorded > self.max_steps),
            "full_joint_names": list(FULL_JOINT_NAMES),
            "mode_enum": {
                "0": "PASSIVE_DEFAULT",
                "1": "DAMPING_DEFAULT",
                "2": "JOINT_DEFAULT",
                "3": "RL_DEFAULT",
            },
        }
        if metadata:
            meta_payload.update(metadata)
        meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
        return npz_path, meta_path
