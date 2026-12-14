"""Tests for SSR visual inspection helpers, viewer adapters, and CLI headless tools."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra import NUM_ACTIONS
from ssr_mjlab.tasks import (
    SsrEnv,
    SsrPolicyAdapter,
    ZeroActionPolicy,
    make_ssr_env_cfg,
    pin_env_to_tile,
    render_terrain_atlas_overview,
    save_depth_and_height_snapshot,
)
from ssr_mjlab.terrains import SsrTerrainCfg


class TestInspectAndViewer(unittest.TestCase):
    def test_env_get_observations_policy_adapter_and_headless_snapshots(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for SsrEnv inspection test")

        device = "cuda:0"
        tcfg = SsrTerrainCfg(num_levels=4, cols_per_type=1, seed=7)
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
            col_idx, lvl_idx = pin_env_to_tile(env, "stairs", 2, speed=1.0, jitter=0.0)
            self.assertEqual(col_idx, 1)
            self.assertEqual(lvl_idx, 2)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 2)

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
        finally:
            env.close()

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
                    "platform",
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
                    "stairs",
                    "--level",
                    "2",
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
            self.assertTrue(play_depth_png.exists())


if __name__ == "__main__":
    unittest.main()
