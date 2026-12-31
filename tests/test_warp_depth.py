"""Unit tests and throughput benchmark for SSR Algorithm 1 Warp depth camera."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from ssr_mjlab.robots.x2_ultra import (
    CANONICAL_JOINT_NAMES,
    CONTROL_DECIMATION,
    DEFAULT_JOINT_POS,
    HEAD_CAMERA_MOUNT,
    NUM_ACTIONS,
    PHYSICS_DT,
    SsrJointControlCfg,
    make_x2_ultra_cfg,
)
from ssr_mjlab.sensors import SsrDepthCamera, SsrDepthCameraCfg
from ssr_mjlab.terrains import SsrTerrainCfg, generate_ssr_terrain


class TestWarpDepthCamera(unittest.TestCase):
    def _make_env(self, *, num_envs: int, with_ssr_terrain: bool = False):
        holder: dict[str, object] = {}

        def _spec_fn(spec: mujoco.MjSpec) -> None:
            if with_ssr_terrain:
                holder["gen"] = generate_ssr_terrain(
                    spec, SsrTerrainCfg(num_levels=4, seed=5)
                )
            else:
                plane = spec.geom("terrain")
                plane.contype = 0
                plane.conaffinity = 1

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(
                num_envs=num_envs,
                terrain=None if with_ssr_terrain else TerrainEntityCfg(terrain_type="plane"),
                entities={"robot": make_x2_ultra_cfg()},
                spec_fn=_spec_fn,
            ),
            actions={
                "joint_control": SsrJointControlCfg(
                    entity_name="robot", randomize_delay=False
                )
            },
            observations={
                "actor": ObservationGroupCfg(
                    terms={
                        "q": ObservationTermCfg(
                            func=lambda env: env.scene["robot"].data.joint_pos
                        )
                    }
                )
            },
            terminations={"timeout": TerminationTermCfg(func=time_out, time_out=True)},
            seed=1,
            episode_length_s=5.0,
            decimation=CONTROL_DECIMATION,
            sim=SimulationCfg(
                nconmax=64, njmax=256, mujoco=MujocoCfg(timestep=PHYSICS_DT)
            ),
        )
        env = ManagerBasedRlEnv(cfg, device=device)
        return env, holder.get("gen")

    def test_analytical_depth_mirror_symmetry_and_self_occlusion_noise(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Warp depth tests")

        env, gen = self._make_env(num_envs=2, with_ssr_terrain=True)
        try:
            env.reset()
            cam = SsrDepthCamera(
                env, SsrDepthCameraCfg(enable_randomization=False, self_occluded_noise_std_m=0.1)
            )
            # Place env 0 on flat start pad of slope col=0 (x=0, y=ymid) with symmetric HOME pose;
            # Place env 1 with right hip pitched high (-1.2 rad) & knee bent (+1.2 rad) to occlude camera.
            robot = env.scene["robot"]
            sx, sy, sz = gen.tile_origins[0, 0]  # type: ignore[union-attr]
            root_state = torch.zeros(2, 13, device=env.device)
            root_state[:, 0] = float(sx)
            root_state[:, 1] = float(sy)
            root_state[:, 2] = float(sz) + 0.68
            root_state[:, 3] = 1.0
            robot.write_root_state_to_sim(root_state)

            ids, _ = robot.find_joints(CANONICAL_JOINT_NAMES, preserve_order=True)
            jpos = torch.tensor(DEFAULT_JOINT_POS, device=env.device).unsqueeze(0).repeat(2, 1)
            # Lift right thigh & shin into front waist view for env 1
            jpos[1, 0] = -1.3  # right_hip_pitch_joint
            jpos[1, 3] = 1.3  # right_knee_joint
            robot.write_joint_state_to_sim(
                jpos, torch.zeros_like(jpos), joint_ids=torch.tensor(ids, device=env.device)
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            norm_d1, occ1 = cam.render(add_self_occlusion_noise=False)
            self.assertEqual(norm_d1.shape, (2, 1, 36, 36))
            self.assertEqual(occ1.shape, (2, 1, 36, 36))
            self.assertTrue((norm_d1 >= 0.0).all() and (norm_d1 <= 1.0).all())

            # 1. Analytical center-pixel z-depth check on env 0 standing upright over z=0 ground
            # cam_pos_z ~ 0.842 m, optical axis pitched 50 deg down -> slant distance 0.842 / sin(50 deg) = 1.099 m
            # Wait: check whether center ray hits terrain ahead of start pad (at x ~ sx + 0.842 / tan(50 deg) = sx + 0.706 m, still on flat pad!)
            # Note ray at center pixel has tz ~ 0; distance along optical axis is EXACT z_depth = 0.842 / sin(50 deg)
            expected_center_z = 0.842 / math.sin(math.radians(50.0))
            center_m = float(cam.last_depth_m[0, 18, 18].item())
            self.assertAlmostEqual(center_m, expected_center_z, delta=0.05)

            # 2. Horizontal mirror symmetry on symmetric flat pose (env 0)
            depth_env0 = norm_d1[0, 0]
            mirrored = torch.flip(depth_env0, dims=[-1])
            max_asym = float((depth_env0 - mirrored).abs().max().item())
            self.assertLess(max_asym, 1e-3, f"Symmetric depth map asymmetry={max_asym}")

            # 3. Raised right leg on env 1 must trigger self-occlusion ONLY on the right/center side of frame
            n_occ1 = int((occ1[1] > 0).sum().item())
            self.assertGreater(n_occ1, 20, f"Expected >20 self-occluded pixels on raised leg, got {n_occ1}")

            # 4. Self-occluded pixel noise N(0, 0.1^2) must apply ONLY where occ_mask == 1
            d_clean = cam.last_depth_m[1].clone()
            norm_noisy, _ = cam.render(add_self_occlusion_noise=True)
            d_noisy = cam.last_depth_m[1]
            diff = (d_noisy - d_clean).abs()
            unocc_mask = occ1[1, 0] == 0
            occ_bool = occ1[1, 0] > 0
            self.assertLess(float(diff[unocc_mask].max().item()), 1e-6)
            self.assertGreater(float(diff[occ_bool].std().item()), 0.02)

            # Save diagnostic visualization PNG inside a temporary directory
            with tempfile.TemporaryDirectory() as tmpdir:
                out_png = Path(tmpdir) / "depth_render_check.png"
                fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=140)
                axes[0].imshow(norm_d1[0, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
                axes[0].set_title("Symmetric Standing Depth (36x36)")
                axes[1].imshow(norm_noisy[1, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
                axes[1].set_title("Raised Right Leg + Noise (36x36)")
                axes[2].imshow(occ1[1, 0].cpu().numpy(), cmap="Reds", vmin=0, vmax=1)
                axes[2].set_title(f"Self-Occlusion Mask ({n_occ1} px)")
                for ax in axes:
                    ax.set_xticks([]); ax.set_yticks([])
                fig.tight_layout()
                fig.savefig(out_png)
                plt.close(fig)
                self.assertTrue(out_png.exists())
                self.assertGreater(out_png.stat().st_size, 0)
        finally:
            env.close()

    def test_depth_renderer_throughput_512_envs(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for throughput benchmark")
        env, _ = self._make_env(num_envs=512, with_ssr_terrain=True)
        try:
            env.reset()
            cam = SsrDepthCamera(env, SsrDepthCameraCfg(enable_randomization=True))
            # Warmup
            for _ in range(5):
                cam.render()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                cam.render()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
            print(f"\n[benchmark] SsrDepthCamera 512 envs x 36x36 = {dt_ms:.3f} ms/frame")
            self.assertLess(dt_ms, 50.0)
        finally:
            env.close()

    def test_frustum_culling_exact_parity_against_all_links(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Warp depth tests")
        import numpy as np
        import warp as wp
        from ssr_mjlab.sensors.warp_kernels import ssr_depth_self_occlusion_kernel

        env, gen = self._make_env(num_envs=4, with_ssr_terrain=True)
        try:
            env.reset()
            cam = SsrDepthCamera(
                env, SsrDepthCameraCfg(enable_randomization=False, self_occluded_noise_std_m=0.0)
            )
            robot = env.scene["robot"]
            sx, sy, sz = gen.tile_origins[0, 0]  # type: ignore[union-attr]
            torch.manual_seed(42)
            root_state = torch.zeros(4, 13, device=env.device)
            root_state[:, 0] = float(sx)
            root_state[:, 1] = float(sy)
            root_state[:, 2] = float(sz) + 0.68
            root_state[:, 3] = 1.0
            # Env 3 gets an arbitrary tilted 3D root orientation
            q3 = torch.randn(4, device=env.device)
            root_state[3, 3:7] = q3 / q3.norm()
            robot.write_root_state_to_sim(root_state)

            ids, _ = robot.find_joints(CANONICAL_JOINT_NAMES, preserve_order=True)
            jpos = torch.tensor(DEFAULT_JOINT_POS, device=env.device).unsqueeze(0).repeat(4, 1)
            # Env 0: standing; Env 1: raised right leg; Env 2: raised left leg + arms forward; Env 3: random
            jpos[1, 0] = -1.3
            jpos[1, 3] = 1.3
            jpos[2, 6] = -1.3
            jpos[2, 9] = 1.3
            jpos[2, 13] = -1.2
            jpos[2, 17] = -1.2
            jpos[3] = torch.empty(21, device=env.device).uniform_(-1.4, 1.4)
            robot.write_joint_state_to_sim(
                jpos, torch.zeros_like(jpos), joint_ids=torch.tensor(ids, device=env.device)
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            n_links = len(cam._link_wp_meshes)
            all_links_np = np.tile(np.arange(n_links, dtype=np.int32), (4, 1))
            all_counts_np = np.full(4, n_links, dtype=np.int32)
            ref_d = torch.empty_like(cam._depth_m)
            ref_o = torch.empty_like(cam._occ_mask)

            for d_max in (cam.cfg.depth_max_m, 0.3):
                cam.cfg.depth_max_m = d_max
                cam.render(add_self_occlusion_noise=False)
                culled_d = cam.last_depth_m.clone()
                culled_o = cam.last_occlusion_mask.clone()
                self.assertGreater(int((culled_o > 0).sum().item()), 40)

                # Brute-force all 23 links using the exact same prepared camera/link poses
                with wp.ScopedDevice(cam.wp_device):
                    stream = wp.stream_from_torch(torch.cuda.current_stream(cam.device))
                    wp.launch(
                        ssr_depth_self_occlusion_kernel,
                        dim=(4, cam.cfg.height, cam.cfg.width),
                        inputs=[
                            cam._terrain_wp.id,
                            cam._link_mesh_ids_wp,
                            cam._link_pos_wp,
                            cam._link_quat_wp,
                            cam._sphere_pos_wp,
                            cam._link_radii_wp,
                            wp.array(all_links_np, dtype=wp.int32),
                            wp.array(all_counts_np, dtype=wp.int32),
                            cam._cam_pos_wp,
                            cam._cam_quat_wp,
                            wp.from_torch(cam._tan_x, dtype=wp.float32),
                            wp.from_torch(cam._tan_y, dtype=wp.float32),
                            float(cam.cfg.depth_min_m),
                            float(d_max),
                        ],
                        outputs=[wp.from_torch(ref_d), wp.from_torch(ref_o)],
                        device=cam.wp_device,
                        stream=stream,
                    )
                torch.cuda.synchronize()
                self.assertEqual(float((culled_d - ref_d).abs().max().item()), 0.0)
                self.assertEqual(int((culled_o != ref_o).sum().item()), 0)
        finally:
            env.close()

    def test_head_camera_analytical_depth_symmetry_and_no_housing_clip(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Warp depth tests")

        env, gen = self._make_env(num_envs=2, with_ssr_terrain=True)
        try:
            env.reset()
            cam = SsrDepthCamera(
                env, SsrDepthCameraCfg.from_preset("head", enable_randomization=False)
            )
            robot = env.scene["robot"]
            sx, sy, sz = gen.tile_origins[0, 0]  # type: ignore[union-attr]
            root_state = torch.zeros(2, 13, device=env.device)
            root_state[:, 0] = float(sx)
            root_state[:, 1] = float(sy)
            root_state[:, 2] = float(sz) + 0.68
            root_state[:, 3] = 1.0
            robot.write_root_state_to_sim(root_state)

            ids, _ = robot.find_joints(CANONICAL_JOINT_NAMES, preserve_order=True)
            jpos = torch.tensor(DEFAULT_JOINT_POS, device=env.device).unsqueeze(0).repeat(2, 1)
            # Raise right arm forward & across center directly in front of head camera on env 1
            jpos[1, 13] = -0.80  # right_shoulder_pitch_joint
            jpos[1, 14] = 0.05   # right_shoulder_roll_joint
            jpos[1, 15] = 0.80   # right_shoulder_yaw_joint
            jpos[1, 16] = -1.40  # right_elbow_joint
            robot.write_joint_state_to_sim(
                jpos, torch.zeros_like(jpos), joint_ids=torch.tensor(ids, device=env.device)
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            norm_d, occ = cam.render(add_self_occlusion_noise=False)
            self.assertEqual(norm_d.shape, (2, 1, 36, 36))
            self.assertTrue((norm_d >= 0.0).all() and (norm_d <= 1.0).all())

            # 1. Analytical center-pixel z-depth on flat pad: head_cam_z = 0.68 + 0.505 = 1.185 m
            expected_center_z = 1.185 / math.sin(math.radians(float(HEAD_CAMERA_MOUNT["pitch_down_deg"])))
            center_m = float(cam.last_depth_m[0, 18, 18].item())
            self.assertAlmostEqual(center_m, expected_center_z, delta=0.06)

            # 2. Strict horizontal mirror symmetry and zero housing/chest self-occlusion on standing env 0
            depth_env0 = norm_d[0, 0]
            max_asym = float((depth_env0 - torch.flip(depth_env0, dims=[-1])).abs().max().item())
            self.assertLess(max_asym, 1e-3, f"Head depth asymmetry={max_asym}")
            self.assertEqual(int((occ[0] > 0).sum().item()), 0)

            # 3. Even under worst-case backward/downward pos DR (-1.5 cm x/z, +2 deg pitch),
            # excluded torso_link housing/collar must still yield 0 false self-occlusion pixels.
            from mjlab.utils.lab_api.math import quat_from_euler_xyz

            cam._local_pos[0] = torch.tensor(
                [
                    float(HEAD_CAMERA_MOUNT["pos"][0]) - 0.015,  # type: ignore[index]
                    0.0,
                    float(HEAD_CAMERA_MOUNT["pos"][2]) - 0.015,  # type: ignore[index]
                ],
                device=env.device,
            )
            cam._local_quat_wxyz[0] = quat_from_euler_xyz(
                torch.zeros(1, device=env.device),
                torch.tensor([math.radians(float(HEAD_CAMERA_MOUNT["pitch_down_deg"]) + 2.0)], device=env.device),
                torch.zeros(1, device=env.device),
            )[0]
            _, occ_dr = cam.render(add_self_occlusion_noise=False, update_delay_queue=False)
            self.assertEqual(int((occ_dr[0] > 0).sum().item()), 0)

            # 4. Moving arm raised into head view on env 1 must still trigger real self-occlusion + noise
            n_occ1 = int((occ[1] > 0).sum().item())
            self.assertGreater(n_occ1, 10, f"Expected raised arm occlusion >10 px, got {n_occ1}")
            d_clean = cam.last_depth_m[1].clone()
            cam.render(add_self_occlusion_noise=True, update_delay_queue=False)
            diff = (cam.last_depth_m[1] - d_clean).abs()
            self.assertLess(float(diff[occ[1, 0] == 0].max().item()), 1e-6)
            self.assertGreater(float(diff[occ[1, 0] > 0].std().item()), 0.02)

            # 5. Because head camera is mounted on articulated head_pitch_link, pitching head_pitch_joint
            # downward (+0.25 rad) must pitch the camera ray steeper and reduce center slant depth.
            hp_ids, _ = robot.find_joints(["head_pitch_joint"], preserve_order=True)
            hp_id = torch.tensor(hp_ids, dtype=torch.long, device=env.device)
            cam._local_pos[0] = torch.tensor(
                HEAD_CAMERA_MOUNT["pos"], dtype=torch.float32, device=env.device
            )
            cam._local_quat_wxyz[0] = quat_from_euler_xyz(
                torch.zeros(1, device=env.device),
                torch.tensor([math.radians(float(HEAD_CAMERA_MOUNT["pitch_down_deg"]))], device=env.device),
                torch.zeros(1, device=env.device),
            )[0]
            robot.write_joint_state_to_sim(
                torch.full((2, 1), 0.25, device=env.device),
                torch.zeros((2, 1), device=env.device),
                joint_ids=hp_id,
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            cam.render(add_self_occlusion_noise=False, update_delay_queue=False)
            pitched_center_m = float(cam.last_depth_m[0, 18, 18].item())
            self.assertLess(
                pitched_center_m,
                center_m - 0.20,
                f"Expected head_pitch_joint=+0.25 rad to shorten slant depth ({center_m:.3f} -> {pitched_center_m:.3f})",
            )
        finally:
            env.close()

    def test_head_camera_depth_delay_queue_and_reset_isolation(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Warp depth tests")

        env, gen = self._make_env(num_envs=2, with_ssr_terrain=True)
        try:
            env.reset()
            cfg = SsrDepthCameraCfg.from_preset("head", enable_randomization=False)
            cfg.delay_steps_range = (2, 2)
            cam = SsrDepthCamera(env, cfg)
            self.assertEqual(cam.delay_steps.tolist(), [2, 2])

            robot = env.scene["robot"]
            sx, sy, sz = gen.tile_origins[0, 0]  # type: ignore[union-attr]

            def _set_height_and_render(z_offset: float) -> tuple[torch.Tensor, torch.Tensor]:
                root_state = torch.zeros(2, 13, device=env.device)
                root_state[:, 0] = float(sx)
                root_state[:, 1] = float(sy)
                root_state[:, 2] = float(sz) + z_offset
                root_state[:, 3] = 1.0
                robot.write_root_state_to_sim(root_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                delayed, _ = cam.render(add_self_occlusion_noise=False)
                return delayed.clone(), cam.last_instant_norm_depth.clone()

            # Step 0 (after reset): entire queue is pre-filled with initial z=0.68 frame
            d0, inst0 = _set_height_and_render(0.68)
            self.assertTrue(torch.allclose(d0, inst0, atol=1e-6))

            # Step 1 (z=1.08): delay=2 -> still returns inst0 while instant frame changed noticeably
            d1, inst1 = _set_height_and_render(1.08)
            self.assertGreater(float((inst1 - inst0).abs().mean().item()), 0.05)
            self.assertTrue(torch.allclose(d1, inst0, atol=1e-6))

            # Step 2 (z=1.28): delay=2 -> still returns inst0
            d2, inst2 = _set_height_and_render(1.28)
            self.assertTrue(torch.allclose(d2, inst0, atol=1e-6))

            # Partial reset on env 1 only before Step 3 (z=0.88):
            # env 0 must receive 2-step delayed inst1 (z=1.08);
            # env 1 must immediately receive fresh inst3 (z=0.88) with zero pre-reset leakage.
            cam.reset(torch.tensor([1], device=env.device, dtype=torch.long))
            d3, inst3 = _set_height_and_render(0.88)
            self.assertTrue(torch.allclose(d3[0], inst1[0], atol=1e-6))
            self.assertTrue(torch.allclose(d3[1], inst3[1], atol=1e-6))
            self.assertGreater(float((d3[1] - inst1[1]).abs().mean().item()), 0.02)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
