"""Standalone ONNX Runtime 50 Hz head-camera SSR policy runner for AgiBot X2 Ultra.

Zero dependency on ``ssr_mjlab``, ``mujoco``, or ``torch``.
Uses the Orin NX benchmark-optimal ORT CPU configuration (``cpu:4:nospin`` by default)
and matches ``ssr_mjlab.tasks.observations`` and ``ssr_mjlab.sim2sim.policy.SsrOnnxRunner``
to float32 numerical precision (< 1e-5).
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

from x2_constants import (
    ACTION_CLIP,
    DEFAULT_JOINT_POS_21,
    DEPTH_SIZE,
    JOINT_SCALE_21,
    NUM_ACTIONS,
    NUM_FULL_JOINTS,
    OBS_CLIP,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    OBS_SCALE_PREV_ACTION,
    POLICY_TO_FULL_IDX_NP,
)


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector ``v`` by the inverse of unit quaternion ``q_wxyz = [w, x, y, z]``."""
    q = np.asarray(q_wxyz, dtype=np.float32).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-6:
        raise FloatingPointError("Base quaternion has near-zero or non-finite norm")
    q = q / norm
    w = q[0]
    xyz = q[1:4]
    vec = np.asarray(v, dtype=np.float32).reshape(3)
    t = 2.0 * np.cross(xyz, vec)
    return (vec - w * t + np.cross(xyz, t)).astype(np.float32, copy=False)


def projected_gravity_b(q_wxyz: np.ndarray) -> np.ndarray:
    """Return unit gravity vector ``[0, 0, -1]`` expressed in pelvis body frame."""
    return quat_rotate_inverse(q_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))


def robot_tilt_rad(q_wxyz: np.ndarray) -> float:
    """Return upright tilt angle in radians (0 when upright, pi when inverted)."""
    g_b = projected_gravity_b(q_wxyz)
    tilt = float(np.arccos(np.clip(float(-g_b[2]), -1.0, 1.0)))
    if not np.isfinite(tilt):
        raise FloatingPointError("Computed robot tilt is non-finite")
    return tilt


class SsrHeadOnnxPolicy:
    """50 Hz ONNX Runtime wrapper for the AgiBot X2 Ultra head-camera SSR policy."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        intra_op_threads: int = 4,
        inter_op_threads: int = 1,
        allow_spinning: bool = False,
        require_head_preset: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX policy not found: {self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = int(inter_op_threads)
        opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if allow_spinning else "0"
        )
        opts.add_session_config_entry(
            "session.inter_op.allow_spinning", "1" if allow_spinning else "0"
        )

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        expected_inputs = {"proprio_history", "depth", "gru_h_in"}
        if set(inputs) != expected_inputs:
            raise ValueError(
                f"ONNX model {self.model_path} inputs {sorted(inputs)} do not match "
                f"SSR contract {sorted(expected_inputs)}"
            )
        outputs = {out.name: out for out in self.session.get_outputs()}
        expected_outputs = {"action_mean", "gru_h_out"}
        if not expected_outputs.issubset(outputs):
            raise ValueError(
                f"ONNX model {self.model_path} outputs {sorted(outputs)} missing "
                f"{sorted(expected_outputs)}"
            )

        self.history_len = int(inputs["proprio_history"].shape[1])
        self.proprio_dim = int(inputs["proprio_history"].shape[2])
        self.gru_dim = int(inputs["gru_h_in"].shape[1])
        if self.proprio_dim != 72:
            raise ValueError(f"Expected 72-D proprio input, got {self.proprio_dim}")
        if int(outputs["action_mean"].shape[1]) != NUM_ACTIONS:
            raise ValueError(
                f"Expected {NUM_ACTIONS}-D action_mean output, got {outputs['action_mean'].shape}"
            )

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.camera_preset: str | None = (
            str(meta["camera_preset"]).strip().lower() if "camera_preset" in meta else None
        )
        if require_head_preset and self.camera_preset != "head":
            raise ValueError(
                f"Expected head-camera ONNX policy (camera_preset='head'), "
                f"got camera_preset={self.camera_preset!r} in {self.model_path}"
            )

        self.default_q_21 = np.asarray(DEFAULT_JOINT_POS_21, dtype=np.float32)
        self.action_scale_21 = np.asarray(JOINT_SCALE_21, dtype=np.float32)
        self.cmd_scale = np.asarray(OBS_SCALE_CMD, dtype=np.float32)

        self.gru_h = np.zeros((1, self.gru_dim), dtype=np.float32)
        self.proprio_history = np.zeros((1, self.history_len, 72), dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self._history_initialized = False

    def reset(self) -> None:
        """Reset GRU hidden state, 5-frame proprio history, and previous clipped action."""
        self.gru_h.fill(0.0)
        self.proprio_history.fill(0.0)
        self.last_action.fill(0.0)
        self._history_initialized = False

    def warmup(self, runs: int = 10) -> float:
        """Run startup warmup passes before the real-time loop and restore clean reset state."""
        dummy_p = np.zeros((1, self.history_len, 72), dtype=np.float32)
        dummy_d = np.ones((1, 1, DEPTH_SIZE, DEPTH_SIZE), dtype=np.float32)
        dummy_h = np.zeros((1, self.gru_dim), dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(max(1, int(runs))):
            _, dummy_h = self.session.run(
                ["action_mean", "gru_h_out"],
                {"proprio_history": dummy_p, "depth": dummy_d, "gru_h_in": dummy_h},
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.reset()
        return elapsed_ms

    def build_proprio(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_21: np.ndarray,
        dq_21: np.ndarray,
    ) -> np.ndarray:
        """Build exact 72-D SSR proprioception matching ``ssr_mjlab.tasks.observations``."""
        omega_b = np.asarray(ang_vel_b, dtype=np.float32).reshape(3) * float(OBS_SCALE_ANG_VEL)
        g_b = projected_gravity_b(quat_wxyz)
        cmd = np.asarray(cmd_vel, dtype=np.float32).reshape(3) * self.cmd_scale
        q_rel = (
            np.asarray(q_21, dtype=np.float32).reshape(NUM_ACTIONS) - self.default_q_21
        ) * float(OBS_SCALE_DOF_POS)
        dq = np.asarray(dq_21, dtype=np.float32).reshape(NUM_ACTIONS) * float(OBS_SCALE_DOF_VEL)
        prev_act = self.last_action * float(OBS_SCALE_PREV_ACTION)
        proprio = np.concatenate((omega_b, g_b, cmd, q_rel, dq, prev_act), axis=0)
        if not np.isfinite(proprio).all():
            raise FloatingPointError("72-D proprioception contains non-finite values")
        return np.clip(proprio, -float(OBS_CLIP), float(OBS_CLIP)).astype(np.float32, copy=False)

    def step_21(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_21: np.ndarray,
        dq_21: np.ndarray,
        depth_36x36: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run one 50 Hz policy step on 21 canonical joints.

        Returns ``(q_des_21, clipped_action_21, infer_ms)``.
        """
        proprio = self.build_proprio(quat_wxyz, ang_vel_b, cmd_vel, q_21, dq_21)
        if not self._history_initialized:
            self.proprio_history[0, :, :] = proprio[None, :]
            self._history_initialized = True
        else:
            if self.history_len > 1:
                self.proprio_history[:, :-1, :] = self.proprio_history[:, 1:, :]
            self.proprio_history[:, -1, :] = proprio

        depth_in = np.asarray(depth_36x36, dtype=np.float32).reshape(1, 1, DEPTH_SIZE, DEPTH_SIZE)
        if not np.isfinite(depth_in).all():
            raise FloatingPointError("Depth observation contains non-finite values")

        t0 = time.perf_counter()
        action_mean, gru_h_out = self.session.run(
            ["action_mean", "gru_h_out"],
            {
                "proprio_history": self.proprio_history,
                "depth": depth_in,
                "gru_h_in": self.gru_h,
            },
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        act_arr = np.asarray(action_mean, dtype=np.float32).reshape(NUM_ACTIONS)
        gru_arr = np.asarray(gru_h_out, dtype=np.float32).reshape(1, self.gru_dim)
        if not np.isfinite(act_arr).all() or not np.isfinite(gru_arr).all():
            raise FloatingPointError("ONNX policy produced non-finite action or GRU hidden state")

        self.gru_h = gru_arr
        clipped = np.clip(act_arr, -float(ACTION_CLIP), float(ACTION_CLIP)).astype(
            np.float32, copy=False
        )
        self.last_action[:] = clipped
        q_des_21 = (self.default_q_21 + clipped * self.action_scale_21).astype(
            np.float32, copy=False
        )
        return q_des_21, clipped.copy(), infer_ms

    def step_31(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_b: np.ndarray,
        cmd_vel: tuple[float, float, float],
        q_31: np.ndarray,
        dq_31: np.ndarray,
        depth_36x36: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run one 50 Hz policy step on 31-DoF grouped vectors and expand to 31 targets.

        The 10 non-policy joints actively hold ``0.0 rad``.
        """
        q_full = np.asarray(q_31, dtype=np.float32).reshape(NUM_FULL_JOINTS)
        dq_full = np.asarray(dq_31, dtype=np.float32).reshape(NUM_FULL_JOINTS)
        q_21 = q_full[POLICY_TO_FULL_IDX_NP]
        dq_21 = dq_full[POLICY_TO_FULL_IDX_NP]
        q_des_21, clipped, infer_ms = self.step_21(
            quat_wxyz, ang_vel_b, cmd_vel, q_21, dq_21, depth_36x36
        )
        q_target_31 = np.zeros(NUM_FULL_JOINTS, dtype=np.float32)
        q_target_31[POLICY_TO_FULL_IDX_NP] = q_des_21
        return q_target_31, clipped, infer_ms
