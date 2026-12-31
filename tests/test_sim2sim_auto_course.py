"""Unit and headless smoke tests for scripts/sim2sim_auto_course.py."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mujoco
import numpy as np
import torch

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra.config import (
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    FIXED_JOINT_NAMES,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
)
from ssr_mjlab.terrains.config import TERRAIN_GEOM_GROUP


def _load_auto_course_module():
    script_path = REPO_ROOT / "scripts" / "sim2sim_auto_course.py"
    spec = importlib.util.spec_from_file_location("sim2sim_auto_course", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_export_onnx_module():
    script_path = REPO_ROOT / "scripts" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("export_onnx", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSim2SimAutoCourse(unittest.TestCase):
    def test_course_model_joint_mapping_and_depth_alignment(self) -> None:
        mod = _load_auto_course_module()
        info = mod.build_auto_course_model(seed=42)
        m = info.mj_model

        self.assertEqual(m.nu, NUM_TOTAL_JOINTS)
        self.assertEqual(m.ncam, 1)
        self.assertGreater(int((m.geom_group == TERRAIN_GEOM_GROUP).sum()), 10)
        self.assertEqual(len(info.excluded_contact_body_ids), len(TERMINATION_EXCLUDED_BODIES))

        # Verify canonical right-first joint remapping + 10 fixed PD-held joints match actuator targets
        for i, jname in enumerate(CANONICAL_JOINT_NAMES):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.assertEqual(int(info.qpos_adr[i]), int(m.jnt_qposadr[jid]))
            self.assertEqual(int(info.dof_adr[i]), int(m.jnt_dofadr[jid]))
            act_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            self.assertEqual(act_name, jname)
        for i, jname in enumerate(FIXED_JOINT_NAMES):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.assertEqual(int(info.fixed_qpos_adr[i]), int(m.jnt_qposadr[jid]))
            self.assertEqual(int(info.fixed_dof_adr[i]), int(m.jnt_dofadr[jid]))
            act_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, NUM_ACTIONS + i)
            self.assertEqual(act_name, jname)

        data = mujoco.MjData(m)
        data.qpos[:3] = DEFAULT_ROOT_POS
        data.qpos[3:7] = DEFAULT_ROOT_QUAT_WXYZ
        data.qpos[info.qpos_adr] = DEFAULT_JOINT_POS
        mujoco.mj_forward(m, data)

        cam = mod.MujocoDepthCamera(m, str(WAIST_CAMERA_MOUNT["site_name"]))
        try:
            depth = cam.render_normalized(data)
            # Lower rows (seeing flat start pad + symmetric robot) are strictly left-right symmetric,
            # while top rows already perceive the asymmetric rough slope ahead at x >= 1.50 m.
            self.assertLess(float(np.abs(depth[12:] - depth[12:, ::-1]).max()), 1e-5)

            # Move back to x=-1.0 so entire 36x36 view lands on flat pad [-2.0, 1.50]
            data.qpos[0] = -1.0
            mujoco.mj_forward(m, data)
            flat_depth = cam.render_normalized(data)
        finally:
            cam.release()

        self.assertEqual(depth.shape, (36, 36))
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreaterEqual(float(depth.min()), 0.0)
        self.assertLessEqual(float(depth.max()), 1.0)
        self.assertGreater(float(depth.std()), 0.01)

        max_asym = float(np.abs(flat_depth - flat_depth[:, ::-1]).max())
        self.assertLess(max_asym, 1e-5, f"Flat-ground depth left-right asymmetry={max_asym}")

        # Center pixel must match analytical flat-floor slant distance ~0.842 / sin(50 deg)
        dmin = float(WAIST_CAMERA_MOUNT["depth_min_m"])
        dmax = float(WAIST_CAMERA_MOUNT["depth_max_m"])
        center_m = dmin + float(depth[18, 18]) * (dmax - dmin)
        expected_m = 0.842 / math.sin(math.radians(float(WAIST_CAMERA_MOUNT["pitch_down_deg"])))
        self.assertAlmostEqual(center_m, expected_m, delta=0.05)

        overlay = mod.depth_to_overlay_rgb(depth, scale=4, velocities=(0.8, 0.0, 0.0))
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertEqual(overlay.shape, (36 * 4 + 74, 36 * 4, 3))

    def test_stage1_command_projection_and_policy_history(self) -> None:
        mod = _load_auto_course_module()
        # Robot yawed +30 deg (+pi/6): world +X velocity projects to vx=cos(30), vy=-sin(30)
        yaw = math.pi / 6.0
        quat = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)
        vx, vy, wz = mod._stage1_straight_line_command(
            quat, pos_y=0.0, speed=1.0, heading_kp=1.0, lateral_kp=0.0
        )
        self.assertAlmostEqual(vx, math.cos(yaw), places=5)
        self.assertAlmostEqual(vy, -math.sin(yaw), places=5)
        self.assertAlmostEqual(wz, -yaw, places=5)

    def test_cli_headless_onnx_and_video_recording(self) -> None:
        export_mod = _load_export_onnx_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            onnx_path = tmp / "smoke_policy.onnx"
            out_json = tmp / "summary.json"
            out_mp4 = tmp / "course.mp4"

            encoder = EquivariantEncoder(5).eval()
            estimator = VelocityEstimator(5).eval()
            actor = MoEActor().eval()
            export_mod.export_ssr_onnx(encoder, estimator, actor, onnx_path, history_len=5)

            env_vars = os.environ.copy()
            env_vars.setdefault("MUJOCO_GL", "egl")
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "sim2sim_auto_course.py"),
                    str(onnx_path),
                    "--max-steps",
                    "40",
                    "--stand-steps",
                    "10",
                    "--allow-fall",
                    "--output",
                    str(out_json),
                    "--video",
                    str(out_mp4),
                ],
                cwd=REPO_ROOT,
                env=env_vars,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(out_json.exists())
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 1000)

            summary = json.loads(out_json.read_text())
            for key in (
                "passed",
                "course_completed",
                "completed_steps",
                "elapsed_sim_s",
                "fall_step",
                "fall_reasons",
                "max_x_m",
                "max_abs_y_m",
                "min_root_z",
                "non_foot_contact_steps",
                "max_non_foot_force_n",
                "depth_frames",
                "min_depth_frame_std",
                "sections",
                "video_path",
            ):
                self.assertIn(key, summary)
            self.assertEqual(set(summary["sections"]), {"slope", "stairs", "discrete", "gap", "platform"})
            self.assertGreater(summary["depth_frames"], 0)
            self.assertGreater(summary["min_depth_frame_std"], 0.0)

    def test_onnx_export_parity_deterministic_with_large_action_magnitude(self) -> None:
        export_mod = _load_export_onnx_module()
        encoder = EquivariantEncoder(5).eval()
        estimator = VelocityEstimator(5).eval()
        actor = MoEActor().eval()
        # Scale final expert layers so raw action_mean magnitudes reach ~50-200 without clipping;
        # deterministic seeded verification with rtol=1e-4, atol=1e-4 must still pass reliably.
        with torch.no_grad():
            for expert in actor.experts:
                expert[-1].weight.mul_(200.0)
                expert[-1].bias.fill_(50.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "large_mag.onnx"
            export_mod.export_ssr_onnx(
                encoder, estimator, actor, onnx_path, history_len=5, verify=True
            )
            self.assertTrue(onnx_path.exists())

    def test_head_camera_auto_course_and_metadata_auto_resolve(self) -> None:
        export_mod = _load_export_onnx_module()
        encoder = EquivariantEncoder(5).eval()
        estimator = VelocityEstimator(5).eval()
        actor = MoEActor().eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            onnx_path = tmp / "head_policy.onnx"
            out_json = tmp / "head_auto_course.json"
            export_mod.export_ssr_onnx(
                encoder,
                estimator,
                actor,
                onnx_path,
                history_len=5,
                camera_preset="head",
                verify=True,
            )

            # Without --camera, script auto-resolves head preset from ONNX metadata.
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "sim2sim_auto_course.py"),
                    str(onnx_path),
                    "--max-steps",
                    "25",
                    "--stand-steps",
                    "10",
                    "--allow-fall",
                    "--output",
                    str(out_json),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            summary = json.loads(out_json.read_text())
            self.assertEqual(summary["camera_preset"], "head")
            self.assertEqual(summary["camera_name"], "head_depth_camera")
            self.assertGreater(summary["depth_frames"], 0)
            self.assertGreater(summary["min_depth_frame_std"], 0.0)

            # Explicitly requesting --camera waist on a head ONNX must fail loudly.
            bad = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "sim2sim_auto_course.py"),
                    str(onnx_path),
                    "--camera",
                    "waist",
                    "--max-steps",
                    "10",
                    "--stand-steps",
                    "5",
                    "--allow-fall",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Camera preset mismatch", bad.stderr)


if __name__ == "__main__":
    unittest.main()
