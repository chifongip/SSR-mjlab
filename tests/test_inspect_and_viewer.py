"""Tests for SSR visual inspection helpers, viewer adapters, and CLI headless tools."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch
import viser
from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra import NUM_ACTIONS
from ssr_mjlab.tasks import (
    SsrEnv,
    SsrPolicyAdapter,
    SsrViserViewer,
    ZeroActionPolicy,
    make_ssr_env_cfg,
    pin_env_to_tile,
    render_terrain_atlas_overview,
    save_depth_and_height_snapshot,
)
from ssr_mjlab.tasks.commands import SsrCommandManager
from ssr_mjlab.terrains import SsrTerrainCfg


class _MockArrowVisualizer:
    def __init__(self, env_idx: int = 0) -> None:
        self.env_idx = env_idx
        self.arrows: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float]] = []

    def get_env_indices(self, num_envs: int) -> list[int]:
        return [self.env_idx] if self.env_idx < num_envs else []

    def add_arrow(
        self,
        start: np.ndarray,
        end: np.ndarray,
        color: tuple[float, float, float, float],
        width: float = 0.015,
        label: str | None = None,
    ) -> None:
        del label
        self.arrows.append((np.asarray(start).copy(), np.asarray(end).copy(), color, width))


class TestInspectAndViewer(unittest.TestCase):
    def test_env_get_observations_policy_adapter_and_headless_snapshots(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for SsrEnv inspection test")

        device = "cuda:0"
        tcfg = SsrTerrainCfg(num_levels=4, seed=7)
        env_cfg = make_ssr_env_cfg(
            num_envs=1,
            terrain_cfg=tcfg,
            enable_depth=True,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            seed=7,
        )
        env = SsrEnv(env_cfg, device=device)
        try:
            # Verify canonical 7-column names and backward-compatible slope/stairs aliases
            col_idx, lvl_idx = pin_env_to_tile(env, "stairs", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_idx, 2)  # stairs -> stairs_up (col 2)
            self.assertEqual(lvl_idx, 2)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 2)

            col_down, lvl_down = pin_env_to_tile(env, "stairs_down", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_down, 3)
            self.assertEqual(lvl_down, 2)
            col_rough, _ = pin_env_to_tile(env, "slope_rough", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_rough, 1)
            col_smooth, _ = pin_env_to_tile(env, "slope", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_smooth, 0)
            with self.assertRaises(ValueError):
                pin_env_to_tile(env, "nonexistent_terrain", 2)

            # Pin back to stairs_up for remaining snapshot assertions
            col_idx, lvl_idx = pin_env_to_tile(env, "stairs_up", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_idx, 2)

            # Verify curriculum stays pinned across reset
            env.reset()
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 2)

            obs = env.get_observations()
            for key in ("proprio", "proprio_history", "depth", "privileged", "amp_obs"):
                self.assertIn(key, obs)

            zero_policy = ZeroActionPolicy(1, device)
            zero_act = zero_policy(obs)
            self.assertEqual(zero_act.shape, (1, NUM_ACTIONS))
            self.assertTrue(torch.all(zero_act == 0.0))

            encoder = EquivariantEncoder(env_cfg.proprio_history_len).to(device).eval()
            estimator = VelocityEstimator(env_cfg.proprio_history_len).to(device).eval()
            actor = MoEActor().to(device).eval()
            policy = SsrPolicyAdapter(
                encoder, estimator, actor, num_envs=1, device=device, fixed_speed=1.0, env=env
            )
            act = policy(obs)
            self.assertEqual(act.shape, (1, NUM_ACTIONS))
            self.assertTrue(torch.isfinite(act).all())
            self.assertGreater(float(policy.gru_h.abs().sum().item()), 0.0)

            policy.reset(torch.tensor([True], device=device))
            self.assertEqual(float(policy.gru_h.abs().sum().item()), 0.0)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                depth_png = save_depth_and_height_snapshot(
                    env, tmp / "depth_snapshot.png", title="Test Snapshot"
                )
                atlas_png = render_terrain_atlas_overview(env, tmp / "atlas_overview.png")
                self.assertTrue(depth_png.exists())
                self.assertGreater(depth_png.stat().st_size, 1000)
                self.assertTrue(atlas_png.exists())
                self.assertGreater(atlas_png.stat().st_size, 1000)

            # Verify env.update_visualizers emits velocity arrows into MJLab native & Viser debug visualizers
            scn = mujoco.MjvScene(env.sim.mj_model, maxgeom=100)
            native_vis = MujocoNativeDebugVisualizer(scn, env.sim.mj_model, env_idx=0)
            env.update_visualizers(native_vis)
            self.assertGreaterEqual(scn.ngeom, 1)
            self.assertEqual(int(scn.geoms[0].type), int(mujoco.mjtGeom.mjGEOM_ARROW.value))

            server = viser.ViserServer(host="127.0.0.1", port=0, label="SSR Test Viewer")
            viewer = SsrViserViewer(env, zero_policy, viser_server=server)
            try:
                viewer.setup()
                viewer._queue_debug_visualizers()
                self.assertGreaterEqual(len(viewer._scene._queued_arrows), 1)
            finally:
                viewer.close()
                server.stop()
        finally:
            env.close()

    def test_velocity_command_debug_vis_arrows(self) -> None:
        cmd_mgr = SsrCommandManager(num_envs=1, device="cpu", viz_z_offset=1.4, viz_scale=0.5)
        cmd_mgr.commands[0] = torch.tensor([1.0, 0.0, 0.5])

        yaw = math.pi / 2.0
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_link_pos_w=torch.tensor([[1.0, 2.0, 0.68]]),
                root_link_quat_w=torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]),
                root_link_lin_vel_b=torch.tensor([[0.8, -0.2, 0.0]]),
                root_link_ang_vel_b=torch.tensor([[0.0, 0.0, -0.4]]),
            )
        )

        vis = _MockArrowVisualizer()
        cmd_mgr.debug_vis(vis, robot)  # type: ignore[arg-type]
        self.assertEqual(len(vis.arrows), 4)

        expected_origin = np.array([1.0, 2.0, 0.68 + 0.70])
        for start, _, _, width in vis.arrows:
            np.testing.assert_allclose(start, expected_origin, atol=1e-6)
            self.assertAlmostEqual(width, 0.015)

        # Body +X rotated by +90 deg yaw maps to world +Y; body +Y maps to world -X
        np.testing.assert_allclose(vis.arrows[0][1] - expected_origin, [0.0, 0.5, 0.0], atol=1e-6)
        self.assertEqual(vis.arrows[0][2], (0.2, 0.2, 0.6, 0.6))
        np.testing.assert_allclose(vis.arrows[1][1] - expected_origin, [0.0, 0.0, 0.25], atol=1e-6)
        self.assertEqual(vis.arrows[1][2], (0.2, 0.6, 0.2, 0.6))
        np.testing.assert_allclose(vis.arrows[2][1] - expected_origin, [0.1, 0.4, 0.0], atol=1e-6)
        self.assertEqual(vis.arrows[2][2], (0.0, 0.6, 1.0, 0.7))
        np.testing.assert_allclose(vis.arrows[3][1] - expected_origin, [0.0, 0.0, -0.2], atol=1e-6)
        self.assertEqual(vis.arrows[3][2], (0.0, 1.0, 0.4, 0.7))

        # Zero-length components are skipped, and disabling debug_vis emits nothing
        cmd_mgr.commands[0] = torch.zeros(3)
        robot.data.root_link_lin_vel_b[0] = torch.zeros(3)
        robot.data.root_link_ang_vel_b[0] = torch.zeros(3)
        vis_zero = _MockArrowVisualizer()
        cmd_mgr.debug_vis(vis_zero, robot)  # type: ignore[arg-type]
        self.assertEqual(len(vis_zero.arrows), 0)

        cmd_mgr.commands[0] = torch.tensor([1.0, 0.0, 0.0])
        cmd_mgr.debug_vis_enabled = False
        vis_off = _MockArrowVisualizer()
        cmd_mgr.debug_vis(vis_off, robot)  # type: ignore[arg-type]
        self.assertEqual(len(vis_off.arrows), 0)

    def test_inspect_scene_and_play_cli_headless(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for CLI headless inspection test")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            env_vars = os.environ.copy()
            env_vars.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))

            cam_png = tmp / "robot_camera.png"
            res_robot = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_scene.py"),
                    "--mode",
                    "robot",
                    "--viewer",
                    "none",
                    "--camera-png",
                    str(cam_png),
                ],
                cwd=REPO_ROOT,
                env=env_vars,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_robot.returncode, 0, msg=res_robot.stderr)
            self.assertTrue(cam_png.exists())
            self.assertGreater(cam_png.stat().st_size, 1000)

            depth_png = tmp / "scene_depth.png"
            atlas_png = tmp / "scene_atlas.png"
            res_scene = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_scene.py"),
                    "--mode",
                    "scene",
                    "--viewer",
                    "none",
                    "--terrain",
                    "slope_rough",
                    "--level",
                    "2",
                    "--num-levels",
                    "4",
                    "--depth-png",
                    str(depth_png),
                    "--atlas-png",
                    str(atlas_png),
                ],
                cwd=REPO_ROOT,
                env=env_vars,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_scene.returncode, 0, msg=res_scene.stderr)
            self.assertIn("terrain=slope_rough (col=1)", res_scene.stdout)
            self.assertTrue(depth_png.exists())
            self.assertTrue(atlas_png.exists())
            self.assertGreater(depth_png.stat().st_size, 1000)
            self.assertGreater(atlas_png.stat().st_size, 1000)

            play_depth_png = tmp / "play_depth.png"
            res_play = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "play.py"),
                    "--viewer",
                    "none",
                    "--terrain",
                    "stairs_down",
                    "--level",
                    "2",
                    "--num-levels",
                    "4",
                    "--steps",
                    "5",
                    "--depth-png",
                    str(play_depth_png),
                ],
                cwd=REPO_ROOT,
                env=env_vars,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_play.returncode, 0, msg=res_play.stderr)
            self.assertIn("terrain=stairs_down (col=3)", res_play.stdout)
            self.assertTrue(play_depth_png.exists())


if __name__ == "__main__":
    unittest.main()
