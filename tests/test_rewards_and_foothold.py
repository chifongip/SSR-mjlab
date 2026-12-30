"""Unit tests for SsrEnv observations, 20 locomotion rewards, foothold reward, and terminations."""

from __future__ import annotations

import unittest

import torch

from ssr_mjlab.robots.x2_ultra.config import NUM_ACTIONS
from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg
from ssr_mjlab.terrains.config import (
    TERRAIN_COLUMN_TO_ID,
    TERRAIN_SUBTYPE_COLUMNS,
    TERRAIN_TYPE_TO_ID,
    SsrTerrainCfg,
)


class TestSsrEnvRewardsAndFoothold(unittest.TestCase):
    def test_env_obs_20_rewards_foothold_and_terminations(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=4, seed=11)
        cfg = make_ssr_env_cfg(
            num_envs=8,
            terrain_cfg=tcfg,
            enable_depth=True,
            enable_dr=True,
            use_amp=False,
            spatial_broadphase=False,
            seed=1,
            episode_length_s=20.0,
        )
        env = SsrEnv(cfg, device=device)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs["proprio"].shape, (8, 72))
            self.assertEqual(obs["proprio_history"].shape, (8, 5, 72))
            self.assertEqual(obs["depth"].shape, (8, 1, 36, 36))
            self.assertEqual(obs["privileged"].shape, (8, 375))
            self.assertEqual(obs["amp_obs"].shape, (8, 315))
            self.assertEqual(obs["terrain_type"].shape, (8,))

            # Step 5 times with mild ankle trim
            act = torch.zeros(8, NUM_ACTIONS, device=device)
            act[:, 4] = 0.82
            act[:, 10] = 0.82
            for _ in range(5):
                obs, rewards, dones, extras = env.step(act)

            self.assertEqual(rewards["locomotion"].shape, (8,))
            self.assertEqual(rewards["foothold"].shape, (8,))
            self.assertEqual(rewards["style"].shape, (8,))
            # use_amp=False must force style reward identically to 0.0
            self.assertTrue(torch.all(rewards["style"] == 0.0))

            # Verify all 20 Table 6 + 4 No-AMP proxy locomotion reward terms exist when use_amp=False
            term_dict = extras["reward_terms"]
            self.assertEqual(len(term_dict), 24)
            for req_key in (
                "no_amp_lin_vel_fine",
                "no_amp_joint_posture",
                "no_amp_upper_body_vel",
                "no_amp_foot_clearance",
            ):
                self.assertIn(req_key, term_dict)
            for name, val in term_dict.items():
                self.assertTrue(
                    torch.isfinite(torch.tensor(val)),
                    f"Reward term {name} non-finite: {val}",
                )

            # Verify Slope foothold exemption: on Slope tiles r^f == 1.0 * step_dt
            slope_mask = env.ssr_curriculum.is_slope
            self.assertTrue(slope_mask.any())
            expected_slope_rf = torch.full(
                (int(slope_mask.sum()),), env.step_dt, device=device
            )
            self.assertTrue(
                torch.allclose(rewards["foothold"][slope_mask], expected_slope_rf, atol=1e-5)
            )

            # Activate foothold gate via curriculum and step with imagined mu & sigma
            self.assertFalse(env.ssr_curriculum.foothold_active)
            env.ssr_curriculum.update_foothold_gate(2.1)
            self.assertTrue(env.ssr_curriculum.foothold_active)
            mu_b = torch.tensor([[[0.1, -0.14], [0.1, 0.14]]], device=device).expand(8, 2, 2)
            sigma = torch.full((8, 2), 0.05, device=device)
            _, rewards_fi, _, _ = env.step(act, imagined_mu_b=mu_b, imagined_sigma=sigma)
            self.assertTrue(torch.isfinite(rewards_fi["foothold"]).all())
            self.assertTrue(
                torch.all((rewards_fi["foothold"] > 0.0) & (rewards_fi["foothold"] <= env.step_dt + 1e-6))
            )

            # Verify individual Appendix A.7 terminations
            robot = env.scene["robot"]
            # 1) Out of bounds & bad orientation & gap foot drop check via compute_terminations
            from ssr_mjlab.tasks.terminations import compute_terminations

            # Roll > 1.0 rad triggers bad_orientation
            bad_state = torch.zeros(8, 13, device=device)
            bad_state[:, :3] = robot.data.root_link_pos_w
            # 90 deg roll quaternion (w=cos(pi/4), x=sin(pi/4))
            bad_state[0, 3:7] = torch.tensor([0.7071, 0.7071, 0.0, 0.0], device=device)
            bad_state[1:, 3] = 1.0
            # Move env 1 out of bounds
            bad_state[1, 0] = env.heightfield.world_bounds[0] - 1.0
            robot.write_root_state_to_sim(bad_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            term, tout, reasons = compute_terminations(env)
            self.assertTrue(bool(reasons["bad_orientation"][0].item()))
            self.assertTrue(bool(reasons["out_of_bounds"][1].item()))
            self.assertTrue(bool(term[0].item()) and bool(term[1].item()))

            # Check gap_foot_drop trigger when env is marked Gap terrain and root lowered so feet drop < -0.15
            gap_env = 2
            env.ssr_curriculum.terrain_types[gap_env] = TERRAIN_TYPE_TO_ID["gap"]
            env.ssr_curriculum.gap_ref_z[gap_env] = 0.0
            drop_state = bad_state.clone()
            drop_state[gap_env, 2] = 0.30  # feet well below -0.15 m
            robot.write_root_state_to_sim(drop_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            term2, _, reasons2 = compute_terminations(env)
            self.assertTrue(bool(reasons2["gap_foot_drop"][gap_env].item()))
            self.assertTrue(bool(term2[gap_env].item()))
        finally:
            env.close()

    def test_foothold_sigma_grad_and_yaw_frame_roundtrip(self) -> None:
        from mjlab.utils.lab_api.math import quat_apply, yaw_quat
        from ssr_mjlab.learning.storage import RolloutStorage
        from ssr_mjlab.models.foothold import FootholdImaginationModel, gaussian_nll_loss
        from ssr_mjlab.terrains.heights import _quat_yaw

        # 1. FootholdImaginationModel sigma must start unsaturated and produce active gradients
        fi = FootholdImaginationModel()
        s = torch.randn(32, 375)
        a = torch.randn(32, NUM_ACTIONS)
        mu, sigma = fi(s, a)
        self.assertTrue((sigma < 0.25).all())
        target = torch.randn(32, 2, 2) * 0.05
        valid = torch.ones(32, 2, dtype=torch.bool)
        loss = gaussian_nll_loss(mu, sigma, target, valid)
        loss.backward()
        self.assertGreater(float(fi.net[-1].bias.grad[4:6].abs().sum().item()), 1e-4)

        # 2. _quat_yaw under simultaneous roll + pitch must match exact Euler yaw
        # Construct Rz(yaw) * Ry(pitch) * Rx(roll) with yaw=2.2, pitch=0.45, roll=-0.35
        from scipy.spatial.transform import Rotation

        r = Rotation.from_euler("ZYX", [2.2, 0.45, -0.35])
        qx, qy, qz, qw = r.as_quat()
        q_wxyz = torch.tensor([[qw, qx, qy, qz]], dtype=torch.float32)
        extracted_yaw = float(_quat_yaw(q_wxyz).item())
        self.assertAlmostEqual(extracted_yaw, 2.2, delta=1e-4)

        # 3. Round-trip storage foothold labeling -> rewards horizontal projection under 20 deg pitch + 15 deg roll
        r_tilt = Rotation.from_euler("ZYX", [1.1, 0.35, 0.26])  # ~20 deg pitch, ~15 deg roll
        tqx, tqy, tqz, tqw = r_tilt.as_quat()
        st = RolloutStorage(num_steps=2, num_envs=1, device="cpu")
        root_pos = torch.tensor([2.5, -1.3, 0.68])
        root_quat = torch.tensor([tqw, tqx, tqy, tqz], dtype=torch.float32)
        true_foot_xy = torch.tensor([2.65, -1.12])
        st.root_pos_w[:, 0] = root_pos
        st.root_quat_w[:, 0] = root_quat
        st.foot_contacts[1, 0, 0] = True
        st.foot_sole_pos_w[1, 0, 0] = torch.tensor([true_foot_xy[0], true_foot_xy[1], -0.25])
        st.compute_future_foothold_targets()
        mu_b = st.foothold_targets[0:1]  # [1, 2, 2]
        mu_3d_b = torch.zeros(1, 2, 3)
        mu_3d_b[:, :, :2] = mu_b
        recon_xy = root_pos[:2] + quat_apply(yaw_quat(root_quat.unsqueeze(0)), mu_3d_b[:, 0, :])[:, :2].squeeze(0)
        self.assertTrue(torch.allclose(recon_xy, true_foot_xy, atol=1e-5))

    def test_base_height_over_gap_and_stage2_curriculum_and_standing_cmd(self) -> None:
        from ssr_mjlab.tasks import pin_env_to_tile

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=20, seed=42)
        cfg = make_ssr_env_cfg(
            num_envs=2,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            seed=42,
        )
        env = SsrEnv(cfg, device=device)
        try:
            # 1. base_height reward over Gap pit must use gap_ref_z instead of collapsing to 0
            col_idx, lvl_idx = pin_env_to_tile(env, "gap", 19, jitter=0.0)
            x0, _, y0, y1 = env._generated_terrain.tile_bounds[lvl_idx, col_idx]
            ymid = float(0.5 * (y0 + y1))
            gap1_center_x = float(x0) + tcfg.start_pad_length + 0.65 + 0.5 * tcfg.gap_width_range[1]
            root_state = torch.zeros(2, 13, device=device)
            root_state[:, 0] = gap1_center_x
            root_state[:, 1] = float(ymid)
            root_state[:, 2] = 0.64
            root_state[:, 3] = 1.0
            env.scene["robot"].write_root_state_to_sim(root_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            _, terms = env.ssr_rewards.compute_locomotion(env)
            self.assertGreater(float(terms["base_height"][0].item()), 0.35)

            # 2. Backward (-X) displacement on Stairs must NOT promote; Stage-2 cleared envs must not demote
            env.ssr_curriculum.curriculum_enabled = True
            env.ssr_curriculum.terrain_cols[:] = TERRAIN_COLUMN_TO_ID["stairs_up"]
            env.ssr_curriculum.terrain_levels[:] = 5
            env.ssr_curriculum.cleared_max_level[0] = False
            env.ssr_curriculum.cleared_max_level[1] = True
            env.ssr_curriculum._refresh_tile_cache()
            env.ssr_curriculum.spawn_x[:] = 0.0
            env.ssr_curriculum.expected_dist[:] = 5.0
            env_ids = torch.tensor([0, 1], device=device)
            # Env 0 walked backwards -5.0 m; Env 1 cleared Stage-2 earlier
            env.ssr_curriculum.update_on_reset(
                env_ids,
                torch.tensor([-5.0, 0.0], device=device),
                torch.tensor([1.0, 1.0], device=device),
                torch.tensor([10.0, 10.0], device=device),
                tile_length=8.0,
            )
            self.assertLessEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 4)
            self.assertTrue(bool(env.ssr_curriculum.cleared_max_level[1].item()))

            # 3. Stage-1 stand-still command must zero BOTH linear and yaw rate commands
            env.ssr_commands.zero_cmd_prob = 1.0
            env.ssr_commands.resample(
                env_ids, env.ssr_curriculum.terrain_types, torch.zeros(2, dtype=torch.bool, device=device)
            )
            cmds = env.ssr_commands.update(
                0.02,
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.9239, 0.0, 0.0, 0.3827]], device=device),
                env.ssr_curriculum.terrain_types,
                torch.zeros(2, dtype=torch.bool, device=device),
            )
            self.assertTrue(torch.allclose(cmds, torch.zeros_like(cmds)))
        finally:
            env.close()

    def test_env01_cvel_dirty_with_reset_and_env02_pre_reset_torques_and_env03_zero_cmd(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=2, seed=5)
        cfg = make_ssr_env_cfg(
            num_envs=4, terrain_cfg=tcfg, enable_depth=False, enable_dr=False, spatial_broadphase=False, seed=0
        )
        env = SsrEnv(cfg, device=device)
        try:
            env.reset()
            # ENV-01: trigger _cvel_dirty AND force env 0 reset on the same step
            env.episode_length_buf[0] = env.max_episode_length - 1
            env._cvel_dirty = True
            obs, _, dones, extras = env.step(torch.zeros(4, 21, device=device))
            self.assertTrue(bool(dones[0].item()))
            self.assertFalse(bool(dones[1].item()))
            # Active env 1 must have matching proprio and proprio_history[:, -1]
            self.assertTrue(torch.allclose(obs["proprio"][1], obs["proprio_history"][1, -1], atol=1e-6))
            # ENV-02: pre_reset_torques must be populated in extras
            self.assertIn("pre_reset_torques", extras)
            self.assertEqual(extras["pre_reset_torques"].shape, (4, 21))

            # ENV-03: zero-command episode (integrated == 0.0) must NOT demote
            env.ssr_curriculum.curriculum_enabled = True
            env.ssr_curriculum.terrain_cols[:] = TERRAIN_COLUMN_TO_ID["stairs_up"]
            env.ssr_curriculum.terrain_levels[:] = 1
            env.ssr_curriculum.cleared_max_level[:] = False
            env.ssr_curriculum._refresh_tile_cache()
            env.ssr_curriculum.spawn_x[:] = 0.0
            env.ssr_curriculum.expected_dist[:] = 0.0
            env_ids = torch.tensor([0, 1], device=device)
            env.ssr_curriculum.update_on_reset(
                env_ids,
                torch.tensor([0.0, 0.0], device=device),
                torch.tensor([0.0, 0.0], device=device),
                torch.tensor([10.0, 10.0], device=device),
                tile_length=8.0,
            )
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 1)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[1].item()), 1)
        finally:
            env.close()

    def test_standing_zero_pos_limit_penalty_and_scaled_proprio_vs_raw_amp(self) -> None:
        from ssr_mjlab.robots.x2_ultra.config import (
            DEFAULT_JOINT_POS,
            OBS_SCALE_CMD,
            OBS_SCALE_DOF_VEL,
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=2, seed=7)
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            spatial_broadphase=False,
            seed=1,
        )
        env = SsrEnv(cfg, device=device)
        try:
            env.ssr_commands.set_fixed_command(0.5, 0.0)
            obs, _ = env.reset()
            # Standing pose must have zero-centered proprio q and raw physical AMP q
            q_def = torch.tensor(DEFAULT_JOINT_POS, dtype=torch.float32, device=device)
            self.assertTrue(torch.allclose(obs["proprio"][0, 9:30], torch.zeros_like(q_def), atol=1e-5))
            self.assertTrue(torch.allclose(obs["amp_frame"][0, 9:30], q_def, atol=1e-5))
            # Command scaled by OBS_SCALE_CMD in proprio
            self.assertAlmostEqual(
                float(obs["proprio"][0, 6].item()), 0.5 * OBS_SCALE_CMD[0], places=4
            )

            # 10 zero-action standing steps must trigger ZERO dof_pos_limits penalty
            zero_act = torch.zeros(4, NUM_ACTIONS, device=device)
            for _ in range(10):
                obs, _, _, extras = env.step(zero_act)
            self.assertEqual(float(extras["reward_terms"]["dof_pos_limits"]), 0.0)
            # Verify dq scaling in proprio vs unscaled dq in amp_frame
            self.assertTrue(
                torch.allclose(
                    obs["proprio"][:, 30:51],
                    obs["amp_frame"][:, 30:51] * OBS_SCALE_DOF_VEL,
                    atol=1e-5,
                )
            )
        finally:
            env.close()

    def test_extreme_action_clipping_and_single_support_antichatter(self) -> None:
        from ssr_mjlab.robots.x2_ultra.config import ACTION_CLIP, OBS_CLIP

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=2, seed=9)
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            spatial_broadphase=False,
            seed=2,
        )
        env = SsrEnv(cfg, device=device)
        try:
            # 1. Extreme unclipped actions (+/-1e6) must stay bounded in proprio, privileged, and rewards
            env.ssr_commands.set_fixed_command(0.8, 0.0)
            env.reset()
            huge_pos = torch.full((4, NUM_ACTIONS), 1e6, device=device)
            huge_neg = torch.full((4, NUM_ACTIONS), -1e6, device=device)
            for act in (huge_pos, huge_neg, huge_pos):
                obs, rewards, _, extras = env.step(act)
                self.assertTrue(torch.isfinite(obs["proprio"]).all())
                self.assertTrue(torch.isfinite(obs["privileged"]).all())
                self.assertLessEqual(float(obs["proprio"].abs().max().item()), OBS_CLIP + 1e-5)
                self.assertLessEqual(float(obs["privileged"].abs().max().item()), OBS_CLIP + 1e-5)
                # prev_action slice in proprio [51:72] must be clipped to ACTION_CLIP
                self.assertLessEqual(
                    float(obs["proprio"][:, 51:72].abs().max().item()), ACTION_CLIP + 1e-5
                )
                self.assertTrue(torch.isfinite(rewards["locomotion"]).all())
                # Max possible action_rate with ACTION_CLIP=10 is -0.12 * (2*10)^2 = -48.0
                self.assertGreaterEqual(float(extras["reward_terms"]["action_rate"]), -50.0)
                self.assertGreaterEqual(float(extras["reward_terms"]["smoothness"]), -100.0)

            # 2. mjlab ContactSensor force_history [B, N=2, H=4, 3] single-foot contact parsing
            env.reset()
            foot_sensor = env.scene["foot_contacts"]
            fh = foot_sensor.data.force_history
            self.assertIsNotNone(fh)
            assert fh is not None
            self.assertEqual(fh.shape, (4, 2, 4, 3))
            r_idx = int(env._foot_sensor_order[0].item())
            l_idx = int(env._foot_sensor_order[1].item())

            # Right foot contact on substep 3 only (left foot 0) -> [True, False]
            fh.zero_()
            fh[:, r_idx, 3, 2] = -200.0
            env._update_foot_contacts()
            self.assertTrue(
                torch.equal(
                    env.foot_contacts_binary,
                    torch.tensor([True, False], device=device).expand(4, 2),
                )
            )

            # Left foot contact on substep 2 only (right foot 0) -> [False, True]
            fh.zero_()
            fh[:, l_idx, 2, 2] = -200.0
            env._update_foot_contacts()
            self.assertTrue(
                torch.equal(
                    env.foot_contacts_binary,
                    torch.tensor([False, True], device=device).expand(4, 2),
                )
            )

            # 3. Exact SSR Table 6 single_support 0.2 s (10-step) window
            env.ssr_commands.set_fixed_command(0.8, 0.0)
            env.ssr_commands.update(
                0.0,
                env.scene["robot"].data.root_link_quat_w,
                env.ssr_curriculum.terrain_types,
                env.ssr_curriculum.cleared_max_level,
            )
            env.ssr_rewards.reset(torch.arange(4, device=device))

            # Prolonged double-support standing (>1.2 s) earns 0.0 under moving command
            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            for _ in range(70):
                _, t0 = env.ssr_rewards.compute_locomotion(env)
            self.assertEqual(float(t0["single_support"][0].item()), 0.0)

            # Lifting one foot immediately triggers Table 6's 0.2 s window (+0.2) without blocking
            env.foot_contacts_binary[:] = torch.tensor([True, False], device=device)
            _, t1 = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t1["single_support"][0].item()), 0.2, places=5)

            # Returning to double-support keeps +0.2 alive for 9 more steps (total 10 steps = 0.2 s), then expires on step 10
            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            for _ in range(9):
                _, t_win = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(float(t_win["single_support"][0].item()), 0.2, places=5)
            _, t_exp = env.ssr_rewards.compute_locomotion(env)
            self.assertEqual(float(t_exp["single_support"][0].item()), 0.0)

            # Zero-command standing still earns full 0.2 single_support
            env.ssr_commands.set_fixed_command(0.0, 0.0)
            env.ssr_commands.update(
                0.0,
                env.scene["robot"].data.root_link_quat_w,
                env.ssr_curriculum.terrain_types,
                env.ssr_curriculum.cleared_max_level,
            )
            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            _, t_zero = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_zero["single_support"][0].item()), 0.2, places=5)
        finally:
            env.close()


    def test_slope_backward_spawn_world_x_projection_and_opt_in_proprio_noise(self) -> None:
        import math
        from ssr_mjlab.tasks import pin_env_to_tile

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=4, seed=13)

        # 1. Slope backward spawn on right end pad + Appendix A.2 exact world-X velocity projection
        cfg_default = make_ssr_env_cfg(
            num_envs=2,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=True,
            spatial_broadphase=False,
            seed=3,
        )
        self.assertFalse(cfg_default.enable_proprio_noise)
        env_default = SsrEnv(cfg_default, device=device)
        try:
            col_idx, lvl_idx = pin_env_to_tile(env_default, "slope", 2, speed=0.8, jitter=0.0)
            x0, x1, _, _ = env_default._generated_terrain.tile_bounds[lvl_idx, col_idx]
            root_x_fwd = float(env_default.scene["robot"].data.root_link_pos_w[0, 0].item())
            root_z_fwd = float(env_default.scene["robot"].data.root_link_pos_w[0, 2].item())
            self.assertAlmostEqual(root_x_fwd, float(x0) + 0.5 * tcfg.start_pad_length, delta=1e-4)
            self.assertAlmostEqual(root_z_fwd, 0.68, delta=1e-4)

            # Negative Slope command spawns on right end pad (x1 - 0.60) so robot has full tile to back across
            pin_env_to_tile(env_default, "slope", 2, speed=-0.8, jitter=0.0)
            root_x_back = float(env_default.scene["robot"].data.root_link_pos_w[0, 0].item())
            self.assertAlmostEqual(root_x_back, float(x1) - 0.5 * tcfg.end_pad_length, delta=1e-4)
            self.assertAlmostEqual(
                float(env_default.ssr_curriculum.spawn_x[0].item()), root_x_back, delta=1e-4
            )

            # Table 10 default: enable_dr=True without enable_proprio_noise keeps proprio == privileged[:, :72]
            obs_def = env_default.get_observations()
            self.assertTrue(torch.equal(obs_def["proprio"], obs_def["privileged"][:, :72]))

            # Appendix A.2: at yaw = 80 deg with fwd = 1.0 m/s, [vx, vy] rotates back to pure world +X (vy_w == 0)
            yaw_80 = math.radians(80.0)
            q_80 = torch.tensor(
                [[math.cos(0.5 * yaw_80), 0.0, 0.0, math.sin(0.5 * yaw_80)]], device=device
            ).expand(2, 4)
            env_default.ssr_commands.set_fixed_command(1.0, yaw_80)
            cmds = env_default.ssr_commands.update(
                0.0,
                q_80,
                env_default.ssr_curriculum.terrain_types,
                torch.zeros(2, dtype=torch.bool, device=device),
            )
            vx_b = float(cmds[0, 0].item())
            vy_b = float(cmds[0, 1].item())
            vx_w = vx_b * math.cos(yaw_80) - vy_b * math.sin(yaw_80)
            vy_w = vx_b * math.sin(yaw_80) + vy_b * math.cos(yaw_80)
            self.assertAlmostEqual(vx_w, 1.0, delta=1e-5)
            self.assertAlmostEqual(vy_w, 0.0, delta=1e-5)
        finally:
            env_default.close()

        # 2. Opt-in proprioception sensor noise (enable_proprio_noise=True) keeps privileged[:, :72] clean
        cfg_noisy = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=True,
            enable_proprio_noise=True,
            spatial_broadphase=False,
            seed=4,
        )
        env_noisy = SsrEnv(cfg_noisy, device=device)
        try:
            obs, _ = env_noisy.reset()
            diff = (obs["proprio"] - obs["privileged"][:, :72]).abs()
            self.assertGreater(float(diff[:, 0:6].max().item()), 1e-5)
            self.assertGreater(float(diff[:, 9:51].max().item()), 1e-5)
            self.assertEqual(float(diff[:, 6:9].max().item()), 0.0)
            self.assertEqual(float(diff[:, 51:72].max().item()), 0.0)
            self.assertTrue(torch.equal(obs["proprio"], obs["proprio_history"][:, -1]))

            env_noisy.episode_length_buf[0] = env_noisy.max_episode_length - 1
            obs2, _, dones2, _ = env_noisy.step(torch.zeros(4, NUM_ACTIONS, device=device))
            self.assertTrue(bool(dones2[0].item()))
            self.assertTrue(torch.equal(obs2["proprio"], obs2["proprio_history"][:, -1]))
        finally:
            env_noisy.close()

    def test_air_time_deficit_contact_threshold_dual_foot_zref_slope_lock_and_height_scale(self) -> None:
        import math
        from ssr_mjlab.models.symmetry import mirror_privileged_state
        from ssr_mjlab.robots.x2_ultra.config import OBS_HEIGHT_CLIP, OBS_SCALE_HEIGHT
        from ssr_mjlab.tasks import pin_env_to_tile
        from ssr_mjlab.tasks.rewards import SIGMA_H, TARGET_BASE_HEIGHT

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=6, seed=17)
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            spatial_broadphase=False,
            seed=17,
        )
        self.assertAlmostEqual(cfg.foot_contact_force_threshold_n, 1.0, places=6)
        self.assertAlmostEqual(TARGET_BASE_HEIGHT, 0.64, places=6)
        env = SsrEnv(cfg, device=device)
        try:
            env.reset()

            # 1. Foot contact threshold == 1.0 N (5 N is contact, 0.5 N is swing)
            fh = env.scene["foot_contacts"].data.force_history
            assert fh is not None
            r_idx = int(env._foot_sensor_order[0].item())
            l_idx = int(env._foot_sensor_order[1].item())
            fh.zero_()
            fh[:, r_idx, 0, 2] = -5.0
            fh[:, l_idx, 0, 2] = -0.5
            env._update_foot_contacts()
            self.assertTrue(
                torch.equal(
                    env.foot_contacts_binary,
                    torch.tensor([True, False], device=device).expand(4, 2),
                )
            )

            # 2. feet_air_time dual-mode:
            # (a) use_amp=False: model-free wide plateau (0.12->0.22->0.70 s, stance < 1.20 s) +
            # dense airborne excess penalty (> 0.70 s)
            from ssr_mjlab.tasks.rewards import (
                NO_AMP_AIR_TIME_LONG_WEIGHT,
                NO_AMP_AIR_TIME_MAX,
                NO_AMP_AIR_TIME_PEAK,
                NO_AMP_AIR_TIME_SHORT_WEIGHT,
                NO_AMP_DOUBLE_FLIGHT_PENALTY,
                NO_AMP_FEET_AIR_TIME_WEIGHT,
            )

            robot = env.scene["robot"]
            base_state = torch.zeros(4, 13, device=device)
            base_state[:, :3] = robot.data.root_link_pos_w
            base_state[:, 3] = 1.0  # identity quaternion -> world vel == base vel
            base_state[:, 7] = 0.8  # move_progress == 1.0 under cmd_vx = 0.8
            robot.write_root_state_to_sim(base_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            env.ssr_commands.set_fixed_command(0.8, 0.0)
            env.ssr_commands.update(
                0.0,
                robot.data.root_link_quat_w,
                env.ssr_curriculum.terrain_types,
                env.ssr_curriculum.omnidirectional_mask,
            )
            env.ssr_rewards.reset(torch.arange(4, device=device))

            # Bunny-hop uneven landings / 5 Hz shuffling (cur_air = 0.10 <= 0.12) -> 0.0 (zero 0+ moat)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.08, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.10], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_chat = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_chat["feet_air_time"][0].item()), 0.0, places=5)

            # Mid-ramp alternating swing (cur_air = 0.17 -> ramp = (0.17-0.12)/0.10 = 0.50 -> +0.175)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.15, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.15], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_mid = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_mid["feet_air_time"][0].item()),
                0.5 * NO_AMP_FEET_AIR_TIME_WEIGHT,
                places=5,
            )

            # Flat plateau across ALL operating swing durations (0.22, 0.32, 0.66 s) & slow stance (0.95 s < 1.20 s)
            for cur_air, cur_stance in ((0.22, 0.25), (0.32, 0.35), (0.66, 0.95)):
                env.ssr_rewards.feet_air_time[:] = torch.tensor(
                    [cur_air - env.step_dt, 0.0], device=device
                )
                env.ssr_rewards.feet_stance_time[:] = torch.tensor(
                    [0.0, cur_stance - env.step_dt], device=device
                )
                env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
                _, t_plat = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(
                    float(t_plat["feet_air_time"][0].item()),
                    NO_AMP_FEET_AIR_TIME_WEIGHT,
                    places=5,
                )

            # In-place marching (v_x = 0 under cmd_vx = 0.8) -> 0.0
            stall_state = base_state.clone()
            stall_state[:, 7] = 0.0
            robot.write_root_state_to_sim(stall_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.30, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.30], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_stall_air = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_stall_air["feet_air_time"][0].item()), 0.0, places=5)

            # Pure in-place turning (cmd = [0, 0, 0.8], omega_z = 0.8) earns full plateau +0.30
            turn_state = base_state.clone()
            turn_state[:, 7:10] = 0.0
            turn_state[:, 12] = 0.8
            robot.write_root_state_to_sim(turn_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.8], device=device)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.28, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.28], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_turn = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_turn["feet_air_time"][0].item()),
                NO_AMP_FEET_AIR_TIME_WEIGHT,
                places=5,
            )

            # Restore forward velocity & command for boundary checks
            robot.write_root_state_to_sim(base_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)

            # Single-leg hopping cap (cur_stance = 1.22 >= 1.20) -> 0.0
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.30, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 1.20], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_march = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_march["feet_air_time"][0].item()), 0.0, places=5)

            # Double flight (bunny-hopping) BEFORE initial spawn contact -> 0.0; AFTER contact -> -0.80
            env.ssr_rewards.has_foot_contact[:] = False
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.30, 0.30], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, False], device=device)
            _, t_spawn_hop = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_spawn_hop["feet_air_time"][0].item()), 0.0, places=5)

            env.ssr_rewards.has_foot_contact[:] = True
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.30, 0.30], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, False], device=device)
            _, t_hop = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_hop["feet_air_time"][0].item()),
                -NO_AMP_DOUBLE_FLIGHT_PENALTY,
                places=5,
            )

            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            _, t_ds = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_ds["feet_air_time"][0].item()), 0.0, places=5)

            # Zero-command normal swing (0.30 s <= 0.70 s) -> 0.0
            env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.0], device=device)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.28, 0.0], device=device)
            env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.28], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_zero = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_zero["feet_air_time"][0].item()), 0.0, places=5)

            # Long-swing upper bound (> 0.70 s): dense airborne penalty active on moving AND zero cmds
            expected_long = -NO_AMP_AIR_TIME_LONG_WEIGHT * (0.85 - NO_AMP_AIR_TIME_MAX)
            for cmd_vec in ([0.8, 0.0, 0.0], [0.0, 0.0, 0.0]):
                env.ssr_commands.commands[:] = torch.tensor(cmd_vec, device=device)
                env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                env.ssr_rewards.feet_air_time[:] = torch.tensor([0.83, 0.0], device=device)
                env.ssr_rewards.feet_stance_time[:] = torch.tensor([0.0, 0.40], device=device)
                env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
                _, t_flam = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(
                    float(t_flam["feet_air_time"][0].item()), expected_long, places=4
                )

            # Double flight past 0.70 s stacks both-feet excess AND double-flight penalty
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            env.ssr_rewards.has_foot_contact[:] = True
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.78, 0.78], device=device)
            env.foot_contacts_binary[:] = torch.tensor([False, False], device=device)
            _, t_dbl_long = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_dbl_long["feet_air_time"][0].item()),
                -2.0 * NO_AMP_AIR_TIME_LONG_WEIGHT * (0.80 - NO_AMP_AIR_TIME_MAX)
                - NO_AMP_DOUBLE_FLIGHT_PENALTY,
                places=4,
            )

            # Short-swing touchdown penalty (< 0.22 s): exempts initial spawn drop & zero-cmd,
            # penalizes premature micro-shuffles quadratically, and stays 0.0 on normal >= 0.22 s strides.
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            env.ssr_rewards.has_foot_contact[:] = False
            env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.08, 0.0], device=device)
            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            _, t_short_spawn = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_short_spawn["feet_air_time"][0].item()), 0.0, places=5)

            env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.0], device=device)
            env.ssr_rewards.has_foot_contact[:] = True
            env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
            env.ssr_rewards.feet_air_time[:] = torch.tensor([0.08, 0.0], device=device)
            env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
            _, t_short_zero = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_short_zero["feet_air_time"][0].item()), 0.0, places=5)

            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            for short_t in (0.08, 0.14):
                env.ssr_rewards.has_foot_contact[:] = True
                env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                env.ssr_rewards.feet_air_time[:] = torch.tensor([short_t, 0.0], device=device)
                env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
                _, t_short = env.ssr_rewards.compute_locomotion(env)
                expected_short = -NO_AMP_AIR_TIME_SHORT_WEIGHT * (
                    (1.0 - short_t / NO_AMP_AIR_TIME_PEAK) ** 2
                )
                self.assertAlmostEqual(
                    float(t_short["feet_air_time"][0].item()), expected_short, places=4
                )

            for norm_t in (NO_AMP_AIR_TIME_PEAK, 0.32):
                env.ssr_rewards.has_foot_contact[:] = True
                env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                env.ssr_rewards.feet_air_time[:] = torch.tensor([norm_t, 0.0], device=device)
                env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
                _, t_norm_td = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(float(t_norm_td["feet_air_time"][0].item()), 0.0, places=5)

            # (b) use_amp=True, amp_guardrails=False: pure SSR Table 6 (20 terms, ungated r^s)
            from ssr_mjlab.tasks.rewards import (
                AMP_LIN_VEL_FINE_WEIGHT,
                AMP_SIGMA_V_FINE,
                AMP_STALL_PENALTY_WEIGHT,
                AMP_STYLE_GATE_MIN,
            )

            env.ssr_rewards.use_amp = True
            env.ssr_rewards.amp_guardrails = False
            try:
                env.ssr_commands.set_fixed_command(0.8, 0.0)
                env.ssr_commands.update(
                    0.0,
                    env.scene["robot"].data.root_link_quat_w,
                    env.ssr_curriculum.terrain_types,
                    env.ssr_curriculum.omnidirectional_mask,
                )
                env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                env.ssr_rewards.feet_air_time[:] = torch.tensor([0.55, 0.0], device=device)
                env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
                _, t_amp_long = env.ssr_rewards.compute_locomotion(env)
                self.assertEqual(len(t_amp_long), 20)
                self.assertNotIn("amp_lin_vel_guard", t_amp_long)
                self.assertAlmostEqual(
                    float(t_amp_long["feet_air_time"][0].item()), -2.0 * 0.15, places=4
                )

                for amp_t in (0.10, 0.30):
                    env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                    env.ssr_rewards.feet_air_time[:] = torch.tensor([amp_t, 0.0], device=device)
                    env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
                    _, t_amp_norm = env.ssr_rewards.compute_locomotion(env)
                    self.assertAlmostEqual(
                        float(t_amp_norm["feet_air_time"][0].item()), 0.0, places=5
                    )

                # Pure Table 6 mode must keep multiplicative style gate identically 1.0 even when stalled
                robot.write_root_state_to_sim(stall_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                self.assertTrue(torch.all(env.ssr_rewards.compute_style_gate(env) == 1.0))

                # (c) use_amp=True, amp_guardrails=True: 20 verbatim Table 6 terms + amp_lin_vel_guard + style gate
                env.ssr_rewards.amp_guardrails = True

                # Full forward tracking (v_x=0.8, cmd=[0.8, 0, 0]): lin_progress=1.0 -> zero stall penalty, gate=1.0
                robot.write_root_state_to_sim(base_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
                env.ssr_rewards.prev_contacts[:] = torch.tensor([False, True], device=device)
                env.ssr_rewards.feet_air_time[:] = torch.tensor([0.55, 0.0], device=device)
                env.foot_contacts_binary[:] = torch.tensor([True, True], device=device)
                _, t_guard_full = env.ssr_rewards.compute_locomotion(env)
                self.assertEqual(len(t_guard_full), 21)
                self.assertIn("amp_lin_vel_guard", t_guard_full)
                for no_amp_key in (
                    "no_amp_lin_vel_fine",
                    "no_amp_joint_posture",
                    "no_amp_upper_body_vel",
                    "no_amp_foot_clearance",
                ):
                    self.assertNotIn(no_amp_key, t_guard_full)
                self.assertAlmostEqual(
                    float(t_guard_full["feet_air_time"][0].item()), -2.0 * 0.15, places=4
                )
                self.assertAlmostEqual(
                    float(t_guard_full["amp_lin_vel_guard"][0].item()),
                    AMP_LIN_VEL_FINE_WEIGHT,
                    places=5,
                )
                self.assertAlmostEqual(
                    float(env.ssr_rewards.compute_style_gate(env)[0].item()), 1.0, places=5
                )

                # Moderate forward progress (v_x=0.45, cmd=0.8 -> lin_progress=0.5625 >= 0.50): zero stall penalty
                mid_state = base_state.clone()
                mid_state[:, 7] = 0.45
                robot.write_root_state_to_sim(mid_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                _, t_guard_mid = env.ssr_rewards.compute_locomotion(env)
                expected_mid_guard = AMP_LIN_VEL_FINE_WEIGHT * math.exp(
                    -((0.45 - 0.8) ** 2) / AMP_SIGMA_V_FINE
                )
                self.assertAlmostEqual(
                    float(t_guard_mid["amp_lin_vel_guard"][0].item()),
                    expected_mid_guard,
                    places=5,
                )
                expected_mid_gate = AMP_STYLE_GATE_MIN + (1.0 - AMP_STYLE_GATE_MIN) * (0.45 / 0.8)
                self.assertAlmostEqual(
                    float(env.ssr_rewards.compute_style_gate(env)[0].item()),
                    expected_mid_gate,
                    places=5,
                )

                # Stalled under forward cmd (v_x=0.0, cmd=[0.8, 0, 0]): full -0.60 stall penalty, gate=0.25
                robot.write_root_state_to_sim(stall_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                _, t_guard_stall = env.ssr_rewards.compute_locomotion(env)
                expected_stall_guard = (
                    AMP_LIN_VEL_FINE_WEIGHT * math.exp(-(0.8 ** 2) / AMP_SIGMA_V_FINE)
                    - AMP_STALL_PENALTY_WEIGHT
                )
                self.assertAlmostEqual(
                    float(t_guard_stall["amp_lin_vel_guard"][0].item()),
                    expected_stall_guard,
                    places=5,
                )
                self.assertAlmostEqual(
                    float(env.ssr_rewards.compute_style_gate(env)[0].item()),
                    AMP_STYLE_GATE_MIN,
                    places=5,
                )

                # Pure in-place turning (cmd=[0, 0, 0.8], omega_z=0.8): zero stall penalty, gate=1.0
                robot.write_root_state_to_sim(turn_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.8], device=device)
                _, t_guard_turn = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(
                    float(t_guard_turn["amp_lin_vel_guard"][0].item()),
                    AMP_LIN_VEL_FINE_WEIGHT,
                    places=5,
                )
                self.assertAlmostEqual(
                    float(env.ssr_rewards.compute_style_gate(env)[0].item()), 1.0, places=5
                )

                # Zero command (cmd=[0, 0, 0], v_x=0): preserves natural standing style (gate=1.0, zero stall penalty)
                robot.write_root_state_to_sim(stall_state)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.0], device=device)
                _, t_guard_zero = env.ssr_rewards.compute_locomotion(env)
                self.assertAlmostEqual(
                    float(t_guard_zero["amp_lin_vel_guard"][0].item()),
                    AMP_LIN_VEL_FINE_WEIGHT,
                    places=5,
                )
                self.assertAlmostEqual(
                    float(env.ssr_rewards.compute_style_gate(env)[0].item()), 1.0, places=5
                )

                # Compiled vs eager parity for guarded & pure AMP kernels + compiled style gate on CUDA
                if torch.cuda.is_available():
                    from ssr_mjlab.tasks.rewards import SsrRewardComputer

                    robot.write_root_state_to_sim(mid_state)
                    env.scene.write_data_to_sim()
                    env.sim.forward()
                    env.scene.update(dt=0.0)
                    env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)

                    for guard_flag in (True, False):
                        eager_rc = SsrRewardComputer(
                            env.num_envs,
                            device=device,
                            step_dt=env.step_dt,
                            use_amp=True,
                            amp_guardrails=guard_flag,
                            compile_kernels=False,
                        )
                        comp_rc = SsrRewardComputer(
                            env.num_envs,
                            device=device,
                            step_dt=env.step_dt,
                            use_amp=True,
                            amp_guardrails=guard_flag,
                            compile_kernels=True,
                        )
                        for rc in (eager_rc, comp_rc):
                            rc.prev_contacts[:] = torch.tensor([False, True], device=device)
                            rc.feet_air_time[:] = torch.tensor([0.55, 0.0], device=device)
                        r_eager, t_eager = eager_rc.compute_locomotion(env)
                        r_comp, t_comp = comp_rc.compute_locomotion(env)
                        self.assertEqual(set(t_eager.keys()), set(t_comp.keys()))
                        self.assertTrue(torch.allclose(r_eager, r_comp, atol=1e-5))
                        for k in t_eager:
                            self.assertTrue(
                                torch.allclose(t_eager[k], t_comp[k], atol=1e-5),
                                f"Compiled/eager mismatch for {k} (amp_guardrails={guard_flag})",
                            )
                        self.assertTrue(
                            torch.allclose(
                                eager_rc.compute_style_gate(env),
                                comp_rc.compute_style_gate(env),
                                atol=1e-5,
                            )
                        )
            finally:
                env.ssr_rewards.use_amp = False
                env.ssr_rewards.amp_guardrails = True

            # 3. Dual-foot average z_ref on non-gap stairs when feet span different step heights
            col_s, lvl_s = pin_env_to_tile(env, "stairs", 5, speed=0.6, jitter=0.0)
            x0, _, y0, y1 = env._generated_terrain.tile_bounds[lvl_s, col_s]
            ymid = float(0.5 * (y0 + y1))
            # Rotate robot 90 deg yaw so left/right feet straddle the first stair riser at x0 + start_pad_length
            riser_x = float(x0) + tcfg.start_pad_length
            root_state = torch.zeros(4, 13, device=device)
            root_state[:, 0] = riser_x
            root_state[:, 1] = float(ymid)
            root_state[:, 2] = 0.70
            root_state[:, 3] = math.cos(0.25 * math.pi)
            root_state[:, 6] = math.sin(0.25 * math.pi)
            env.scene["robot"].write_root_state_to_sim(root_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            foot_pos_w = env.scene["robot"].data.site_pos_w[:, env.foot_site_ids, :]
            z_r = env.heightfield.sample_world(foot_pos_w[:, 0, :2])
            z_l = env.heightfield.sample_world(foot_pos_w[:, 1, :2])
            self.assertGreater(float((z_r - z_l).abs()[0].item()), 0.05)
            z_avg = 0.5 * (z_r + z_l)
            expected_bh = 0.4 * torch.exp(
                -((root_state[:, 2] - z_avg - TARGET_BASE_HEIGHT) ** 2) / SIGMA_H
            )
            _, t_stairs = env.ssr_rewards.compute_locomotion(env)
            self.assertTrue(torch.allclose(t_stairs["base_height"], expected_bh, atol=1e-5))

            # 4. Slope spawn_dir + mid-episode resample sign lock + spawn_dir curriculum settlement
            env.ssr_commands.clear_fixed_command()
            env.ssr_commands.zero_cmd_prob = 0.0
            env.ssr_curriculum.curriculum_enabled = True
            env.ssr_curriculum.terrain_cols[:] = TERRAIN_COLUMN_TO_ID["slope_smooth"]
            env.ssr_curriculum.terrain_levels[:] = 2
            env.ssr_curriculum.cleared_max_level[:] = False
            env.ssr_curriculum._refresh_tile_cache()
            env_ids = torch.arange(4, device=device)
            init_spd = torch.tensor([-0.8, 0.8, -0.5, 0.5], device=device)
            env.ssr_curriculum.get_spawn_origins(env_ids, world_fwd_speed=init_spd)
            self.assertTrue(
                torch.equal(
                    env.ssr_curriculum.spawn_dir,
                    torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device),
                )
            )
            q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(4, 4)
            for _ in range(15):
                env.ssr_commands.update(
                    10.5,
                    q_id,
                    env.ssr_curriculum.terrain_types,
                    env.ssr_curriculum.cleared_max_level,
                    slope_sign_lock=env.ssr_curriculum.spawn_dir,
                )
                self.assertTrue(
                    torch.all(env.ssr_commands.world_fwd_speed * env.ssr_curriculum.spawn_dir >= 0.0)
                )
            # Even if final world_fwd_speed is flipped, settlement uses spawn_dir:
            # env 0 (-X spawn_dir) moving -5.0 m must promote 2 -> 3
            env.ssr_curriculum.expected_dist[:] = 4.0
            end_x = env.ssr_curriculum.spawn_x + torch.tensor([-5.0, 5.0, 0.0, 0.0], device=device)
            env.ssr_curriculum.update_on_reset(
                env_ids,
                end_x,
                torch.tensor([0.2, -0.2, -0.8, 0.8], device=device),
                torch.full((4,), 10.0, device=device),
                tile_length=8.0,
            )
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[0].item()), 3)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[1].item()), 3)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[2].item()), 1)
            self.assertEqual(int(env.ssr_curriculum.terrain_levels[3].item()), 1)

            # 5. Privileged heightmaps clipped to [-1, 1] m then scaled by 5.0 (legged_gym convention), centered, and C2-equivariant
            pin_env_to_tile(env, "platform", 5, speed=0.0, jitter=0.0)
            obs_p = env.get_observations()
            priv = obs_p["privileged"]
            robot = env.scene["robot"]
            raw_hb = env.heightfield.sample_base_heightmap(
                robot.data.root_link_pos_w, robot.data.root_link_quat_w
            ).reshape(4, -1)
            raw_hf = env.heightfield.sample_foot_heightmaps(
                robot.data.site_pos_w[:, env.foot_site_ids, :],
                robot.data.site_quat_w[:, env.foot_site_ids, :],
            ).reshape(4, -1)
            expected_hb = (
                (raw_hb - TARGET_BASE_HEIGHT).clamp(-OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP)
                * OBS_SCALE_HEIGHT
            )
            expected_hf = raw_hf.clamp(-OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP) * OBS_SCALE_HEIGHT
            self.assertTrue(torch.allclose(priv[:, 95:275], expected_hb, atol=1e-4))
            self.assertTrue(torch.allclose(priv[:, 275:375], expected_hf, atol=1e-4))
            self.assertTrue(torch.allclose(mirror_privileged_state(mirror_privileged_state(priv)), priv, atol=1e-5))

            # Extreme relative heights (|dh| > 1.0 m) must saturate cleanly at +/- OBS_HEIGHT_CLIP * OBS_SCALE_HEIGHT (+/-5.0)
            max_h_scaled = OBS_HEIGHT_CLIP * OBS_SCALE_HEIGHT
            for z_test, expected_val in ((3.0, max_h_scaled), (-1.5, -max_h_scaled)):
                shifted_root = torch.zeros(4, 13, device=device)
                shifted_root[:, 0:2] = robot.data.root_link_pos_w[:, 0:2]
                shifted_root[:, 2] = z_test
                shifted_root[:, 3] = 1.0
                robot.write_root_state_to_sim(shifted_root)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)
                priv_shifted = env._collect_obs(push_history=False)["privileged"]
                self.assertTrue(
                    torch.allclose(
                        priv_shifted[:, 95:275],
                        torch.full((4, 180), expected_val, device=device),
                        atol=1e-4,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        priv_shifted[:, 275:375],
                        torch.full((4, 100), expected_val, device=device),
                        atol=1e-4,
                    )
                )

            # 6. Curriculum stats report both 5 semantic families and 4 slope/stairs sub-columns
            env.ssr_curriculum.terrain_cols[:] = torch.tensor(
                [
                    TERRAIN_COLUMN_TO_ID["slope_smooth"],
                    TERRAIN_COLUMN_TO_ID["slope_rough"],
                    TERRAIN_COLUMN_TO_ID["stairs_up"],
                    TERRAIN_COLUMN_TO_ID["stairs_down"],
                ],
                device=device,
            )
            env.ssr_curriculum.terrain_levels[:] = torch.tensor([1, 3, 2, 4], device=device)
            env.ssr_curriculum._refresh_tile_cache()
            cstats = env.ssr_curriculum.get_curriculum_stats()
            self.assertAlmostEqual(cstats["terrain_levels/slope"], 2.0, places=5)
            self.assertAlmostEqual(cstats["terrain_levels/stairs"], 3.0, places=5)
            for cname, expected_lvl in zip(TERRAIN_SUBTYPE_COLUMNS, (1.0, 3.0, 2.0, 4.0), strict=True):
                self.assertAlmostEqual(cstats[f"terrain_levels/{cname}"], expected_lvl, places=5)
        finally:
            env.close()

    def test_pre_step_foothold_frame_no_amp_upper_body_symmetry_and_stage2_omni_gating(self) -> None:
        from ssr_mjlab.models.symmetry import mirror_joint_block
        from ssr_mjlab.robots.x2_ultra.config import DEFAULT_JOINT_POS
        from ssr_mjlab.tasks import pin_env_to_tile
        from ssr_mjlab.tasks.rewards import ZERO_CMD_EPS

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=4, seed=23)
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            seed=23,
        )
        env = SsrEnv(cfg, device=device)
        try:
            env.reset()
            robot = env.scene["robot"]
            jctrl = env.action_manager.get_term("joint_control")

            # 1. Uniform generous 4-side flat border (15 m on -X, +X, -Y, +Y around the atlas)
            x0_w, x1_w, y0_w, y1_w = env.heightfield.world_bounds
            atlas_x0 = float(env._generated_terrain.tile_bounds[0, 0, 0])
            atlas_y0 = float(env._generated_terrain.tile_bounds[0, 0, 2])
            atlas_y1 = float(env._generated_terrain.tile_bounds[0, -1, 3])
            self.assertAlmostEqual(atlas_x0 - x0_w, tcfg.border_width, delta=1e-4)
            self.assertAlmostEqual(x1_w - env.heightfield.atlas_x1, tcfg.border_width, delta=1e-4)
            self.assertAlmostEqual(atlas_y0 - y0_w, tcfg.border_width, delta=1e-4)
            self.assertAlmostEqual(y1_w - atlas_y1, tcfg.border_width, delta=1e-4)
            self.assertGreaterEqual(tcfg.border_width, 15.0)

            # 2. Pre-step base frame alignment in compute_foothold:
            # Pin env on gap level 3 where a pit edge sits at x0 + start_pad + 0.65.
            col_g, lvl_g = pin_env_to_tile(env, "gap", 3, speed=0.0, jitter=0.0)
            x0, _, y0, y1 = env._generated_terrain.tile_bounds[lvl_g, col_g]
            ymid = float(0.5 * (y0 + y1))
            gap1_x0 = float(x0) + tcfg.start_pad_length + 0.65
            env.ssr_curriculum.update_foothold_gate(3.0)
            env.foot_contacts_binary[:] = False  # both swing so imagined foothold drives r^f

            # Pre-step root at gap1_x0 - 0.50 -> imagined mu_b = +0.20 lands safely on flat pad (gap1_x0 - 0.30).
            # Post-step root shifted forward to gap1_x0 - 0.20 -> same mu_b straddles the gap edge (gap1_x0)!
            pre_pos = torch.tensor([[gap1_x0 - 0.50, ymid, 0.68]], device=device).expand(4, 3).clone()
            post_state = torch.zeros(4, 13, device=device)
            post_state[:, 0] = gap1_x0 - 0.20
            post_state[:, 1] = ymid
            post_state[:, 2] = 0.68
            post_state[:, 3] = 1.0
            robot.write_root_state_to_sim(post_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            pre_quat = post_state[:, 3:7].clone()

            mu_b = torch.tensor([[[0.20, -0.11], [0.20, 0.11]]], device=device).expand(4, 2, 2)
            sigma = torch.full((4, 2), 0.015, device=device)
            rf_pre = env.ssr_rewards.compute_foothold(
                env,
                imagined_mu_b=mu_b,
                imagined_sigma=sigma,
                imagined_root_pos_w=pre_pos,
                imagined_root_quat_w=pre_quat,
            )
            rf_post = env.ssr_rewards.compute_foothold(
                env, imagined_mu_b=mu_b, imagined_sigma=sigma
            )
            self.assertGreater(float(rf_pre[0].item()), 0.99)
            self.assertLess(float(rf_post[0].item()), 0.90)

            # 3. No-AMP joint posture & upper-body vel penalties: strong flailing deterrent + exact C2 mirror invariance
            q_def = torch.tensor(DEFAULT_JOINT_POS, dtype=torch.float32, device=device)
            q_flail = q_def.unsqueeze(0).expand(4, -1).clone()
            dq_flail = torch.zeros(4, NUM_ACTIONS, device=device)
            # Env 0: asymmetric upper-body + hip flail; Env 1: exact sagittal mirror of Env 0; Env 2: neutral pose
            q_flail[0, 12] += 0.30  # waist_yaw
            q_flail[0, 13] += 0.35  # right shoulder_pitch
            q_flail[0, 14] -= 0.20  # right shoulder_roll
            q_flail[0, 17] -= 0.15  # left shoulder_pitch
            q_flail[0, 2] -= 0.25   # right hip_yaw
            q_flail[0, 7] += 0.12   # left hip_roll
            dq_flail[0, 12] = 4.0
            dq_flail[0, 13] = 2.5
            dq_flail[0, 18] = -1.8
            q_flail[1] = mirror_joint_block(q_flail[0] - q_def) + q_def
            dq_flail[1] = mirror_joint_block(dq_flail[0])

            robot.write_joint_state_to_sim(q_flail, dq_flail, joint_ids=jctrl.joint_ids)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            _, terms_ub = env.ssr_rewards.compute_locomotion(env)
            # Flailing env penalized strongly vs neutral env (0.0)
            self.assertLess(float(terms_ub["no_amp_joint_posture"][0].item()), -0.30)
            self.assertLess(float(terms_ub["no_amp_upper_body_vel"][0].item()), -0.60)
            self.assertAlmostEqual(float(terms_ub["no_amp_joint_posture"][2].item()), 0.0, places=5)
            self.assertAlmostEqual(float(terms_ub["no_amp_upper_body_vel"][2].item()), 0.0, places=5)
            # Exact C2 mirror invariance between env 0 and env 1
            self.assertAlmostEqual(
                float(terms_ub["no_amp_joint_posture"][0].item()),
                float(terms_ub["no_amp_joint_posture"][1].item()),
                places=5,
            )
            self.assertAlmostEqual(
                float(terms_ub["no_amp_upper_body_vel"][0].item()),
                float(terms_ub["no_amp_upper_body_vel"][1].item()),
                places=5,
            )

            # 4. Non-standing Stage-1 commands always satisfy |v_fwd| >= ZERO_CMD_EPS (0.15)
            env.ssr_commands.clear_fixed_command()
            env.ssr_commands.zero_cmd_prob = 0.0
            env.ssr_curriculum.terrain_cols[:] = torch.tensor(
                [
                    TERRAIN_COLUMN_TO_ID["slope_smooth"],
                    TERRAIN_COLUMN_TO_ID["stairs_up"],
                    TERRAIN_COLUMN_TO_ID["discrete"],
                    TERRAIN_COLUMN_TO_ID["gap"],
                ],
                device=device,
            )
            env.ssr_curriculum.terrain_levels[:] = 2
            env.ssr_curriculum.cleared_max_level[:] = False
            env.ssr_curriculum.exited_terrain[:] = False
            env.ssr_curriculum._refresh_tile_cache()
            all_ids = torch.arange(4, device=device)
            for _ in range(25):
                env.ssr_commands.resample(
                    all_ids,
                    env.ssr_curriculum.terrain_types,
                    env.ssr_curriculum.omnidirectional_mask,
                )
                self.assertTrue(
                    bool((env.ssr_commands.world_fwd_speed.abs() >= ZERO_CMD_EPS - 1e-6).all().item())
                )

            # 5. Stage-2 omnidirectional mask gating:
            # cleared_max_level=True must enable omni on slope (env 0) ONLY, NOT inside stairs/discrete/gap (envs 1..3),
            # until an env physically crosses x >= atlas_x1 onto the flat exit region.
            env.ssr_curriculum.cleared_max_level[:] = True
            xy_in = torch.zeros(4, 2, device=device)
            for idx in range(4):
                col_i = int(env.ssr_curriculum.terrain_cols[idx].item())
                xy_in[idx] = env.heightfield.tile_origins[2, col_i, :2]
            env.ssr_curriculum.update_live_tile_metadata(xy_in)
            self.assertEqual(
                env.ssr_curriculum.omnidirectional_mask.tolist(),
                [True, False, False, False],
            )
            # Move env 1 (stairs) past atlas_x1 onto the exit flat border -> omni turns True
            xy_exit = xy_in.clone()
            xy_exit[1, 0] = env.heightfield.atlas_x1 + 2.0
            env.ssr_curriculum.update_live_tile_metadata(xy_exit)
            self.assertEqual(
                env.ssr_curriculum.omnidirectional_mask.tolist(),
                [True, True, False, False],
            )
            # Cleared slope env with negative omni vx spawns on flat end_pad (tx1 - 0.5 * end_pad_length)
            env.ssr_commands.omni_cmd[0, 0] = -0.7
            eff_fwd = torch.where(
                env.ssr_curriculum.omnidirectional_mask,
                env.ssr_commands.omni_cmd[:, 0],
                env.ssr_commands.world_fwd_speed,
            )
            spawns = env.ssr_curriculum.get_spawn_origins(
                torch.tensor([0], device=device),
                world_fwd_speed=eff_fwd,
                end_pad_length=tcfg.end_pad_length,
            )
            tx1_slope = float(env.heightfield.tile_bounds[2, TERRAIN_COLUMN_TO_ID["slope_smooth"], 1])
            self.assertAlmostEqual(
                float(spawns[0, 0].item()), tx1_slope - 0.5 * tcfg.end_pad_length, delta=1e-4
            )
        finally:
            env.close()

    def test_no_amp_natural_gait_anti_stall_clearance_lateral_and_c2_symmetry(self) -> None:
        import math
        from mjlab.utils.lab_api.math import quat_apply
        from ssr_mjlab.models.symmetry import mirror_joint_block
        from ssr_mjlab.robots.x2_ultra.config import DEFAULT_JOINT_POS
        from ssr_mjlab.tasks import pin_env_to_tile
        from ssr_mjlab.tasks.rewards import (
            MIN_FEET_DISTANCE_Y,
            NO_AMP_AIR_TIME_PEAK,
            NO_AMP_AIR_TIME_SHORT_WEIGHT,
            NO_AMP_CLEARANCE_VEL_CAP,
            NO_AMP_FEET_LATERAL_QUAD_WEIGHT,
            NO_AMP_FOOT_CLEARANCE_WEIGHT,
            NO_AMP_HIP_ROLL_WEIGHT,
            NO_AMP_HIP_YAW_WEIGHT,
            NO_AMP_LIN_VEL_FINE_WEIGHT,
            NO_AMP_SIGMA_V_FINE,
            NO_AMP_SOLE_CAPSULE_RADIUS,
            NO_AMP_SOLE_HALF_SPAN_X,
            NO_AMP_STALL_PENALTY_WEIGHT,
            NO_AMP_TARGET_CLEARANCE_M,
            SIGMA_D,
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=4, seed=29)
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            seed=29,
        )
        env = SsrEnv(cfg, device=device)
        try:
            # Pin to flat slope_smooth L0 (z = 0 everywhere) for exact analytical checks
            col_f, lvl_f = pin_env_to_tile(env, "slope_smooth", 0, speed=0.0, jitter=0.0)
            x0, _, y0, y1 = env._generated_terrain.tile_bounds[lvl_f, col_f]
            flat_x = float(x0) + 2.0
            flat_y = float(0.5 * (y0 + y1))

            robot = env.scene["robot"]
            jctrl = env.action_manager.get_term("joint_control")
            q_def = torch.tensor(DEFAULT_JOINT_POS, dtype=torch.float32, device=device)

            def _set_state(
                root_z: float = 0.68,
                vel_xy: tuple[float, float] = (0.0, 0.0),
                wz: float = 0.0,
                q: torch.Tensor | None = None,
                dq: torch.Tensor | None = None,
            ) -> None:
                st = torch.zeros(4, 13, device=device)
                st[:, 0] = flat_x
                st[:, 1] = flat_y
                st[:, 2] = root_z
                st[:, 3] = 1.0
                st[:, 7] = vel_xy[0]
                st[:, 8] = vel_xy[1]
                st[:, 12] = wz
                robot.write_root_state_to_sim(st)
                q_set = q_def.unsqueeze(0).expand(4, -1).clone() if q is None else q
                dq_set = torch.zeros(4, NUM_ACTIONS, device=device) if dq is None else dq
                robot.write_joint_state_to_sim(q_set, dq_set, joint_ids=jctrl.joint_ids)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.scene.update(dt=0.0)

            # 1. no_amp_lin_vel_fine deadband anti-stall
            env.ssr_commands.commands[:] = torch.tensor([0.4, 0.0, 0.0], device=device)
            # (a) Exact match v=0.4 -> full +0.50, zero stall penalty
            _set_state(vel_xy=(0.4, 0.0))
            _, t_ok = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_ok["no_amp_lin_vel_fine"][0].item()), NO_AMP_LIN_VEL_FINE_WEIGHT, places=5
            )
            # (b) Normal walking inside deadband (v=0.25 -> 62.5% >= 60%) -> zero stall penalty
            _set_state(vel_xy=(0.25, 0.0))
            _, t_db = env.ssr_rewards.compute_locomotion(env)
            expected_db = NO_AMP_LIN_VEL_FINE_WEIGHT * math.exp(-(0.15**2) / NO_AMP_SIGMA_V_FINE)
            self.assertAlmostEqual(
                float(t_db["no_amp_lin_vel_fine"][0].item()), expected_db, places=5
            )
            # (c) Stalling in front of obstacle (v=0.0 under cmd=0.4) -> full -0.60 stall penalty
            _set_state(vel_xy=(0.0, 0.0))
            _, t_st = env.ssr_rewards.compute_locomotion(env)
            expected_st = (
                NO_AMP_LIN_VEL_FINE_WEIGHT * math.exp(-(0.4**2) / NO_AMP_SIGMA_V_FINE)
                - NO_AMP_STALL_PENALTY_WEIGHT
            )
            self.assertAlmostEqual(
                float(t_st["no_amp_lin_vel_fine"][0].item()), expected_st, places=5
            )
            # (d) Pure yaw command (has_lin_cmd == False) -> zero stall penalty
            env.ssr_commands.commands[:] = torch.tensor([0.0, 0.0, 0.8], device=device)
            _set_state(vel_xy=(0.0, 0.0), wz=0.8)
            _, t_yaw_only = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(
                float(t_yaw_only["no_amp_lin_vel_fine"][0].item()),
                NO_AMP_LIN_VEL_FINE_WEIGHT,
                places=5,
            )

            # 2. feet_lateral_distance smooth quadratic guardrail (gentle near 20 cm, clear at 11 cm)
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            # Default HOME_KEYFRAME has d_y ~ 0.274 m >= 0.22 m -> +0.08
            _set_state()
            _, t_wide = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_wide["feet_lateral_distance"][0].item()), 0.08, places=5)

            # Adduct hips symmetrically to bring feet close (d_y < 0.22 m)
            q_narrow = q_def.unsqueeze(0).expand(4, -1).clone()
            q_narrow[:, 1] = 0.14   # right hip_roll inward
            q_narrow[:, 7] = -0.14  # left hip_roll inward
            _set_state(q=q_narrow)
            foot_pos_w = robot.data.site_pos_w[:, env.foot_site_ids, :]
            d_y_meas = float((foot_pos_w[0, 1, 1] - foot_pos_w[0, 0, 1]).abs().item())
            self.assertLess(d_y_meas, 0.16)
            _, t_nar = env.ssr_rewards.compute_locomotion(env)
            expected_nar = (
                0.08 * math.exp((d_y_meas - MIN_FEET_DISTANCE_Y) / SIGMA_D)
                - NO_AMP_FEET_LATERAL_QUAD_WEIGHT * ((MIN_FEET_DISTANCE_Y - d_y_meas) ** 2)
            )
            self.assertAlmostEqual(
                float(t_nar["feet_lateral_distance"][0].item()), expected_nar, places=5
            )
            self.assertLess(float(t_nar["feet_lateral_distance"][0].item()), -0.05)

            # Verify use_amp=True reverts feet_lateral_distance strictly to pure Table 6 (0.08 * exp)
            env.ssr_rewards.use_amp = True
            try:
                _, t_nar_amp = env.ssr_rewards.compute_locomotion(env)
                expected_nar_amp = 0.08 * math.exp((d_y_meas - MIN_FEET_DISTANCE_Y) / SIGMA_D)
                self.assertAlmostEqual(
                    float(t_nar_amp["feet_lateral_distance"][0].item()), expected_nar_amp, places=5
                )
            finally:
                env.ssr_rewards.use_amp = False

            # 3. no_amp_joint_posture: hip_yaw toe-out penalty + turn relaxation + hip_roll penalty
            q_toe = q_def.unsqueeze(0).expand(4, -1).clone()
            q_toe[:, 2] = -0.255  # right hip_yaw outward (~14.6 deg)
            q_toe[:, 8] = 0.255   # left hip_yaw outward
            q_toe[:, 1] = 0.05    # right hip_roll
            q_toe[:, 7] = -0.05   # left hip_roll
            _set_state(q=q_toe)
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            _, t_toe_straight = env.ssr_rewards.compute_locomotion(env)
            expected_straight = -(
                NO_AMP_HIP_YAW_WEIGHT * (2.0 * (0.255**2))
                + NO_AMP_HIP_ROLL_WEIGHT * (2.0 * (0.05**2))
            )
            self.assertAlmostEqual(
                float(t_toe_straight["no_amp_joint_posture"][0].item()),
                expected_straight,
                places=5,
            )
            # Turning command cmd_wz = 1.0 relaxes hip_yaw penalty by 1 / (1 + 2*1^2) = 1/3
            env.ssr_commands.commands[:] = torch.tensor([0.5, 0.0, 1.0], device=device)
            _, t_toe_turn = env.ssr_rewards.compute_locomotion(env)
            expected_turn = -(
                NO_AMP_HIP_YAW_WEIGHT * (1.0 / 3.0) * (2.0 * (0.255**2))
                + NO_AMP_HIP_ROLL_WEIGHT * (2.0 * (0.05**2))
            )
            self.assertAlmostEqual(
                float(t_toe_turn["no_amp_joint_posture"][0].item()), expected_turn, places=5
            )

            # 4. no_amp_foot_clearance: stateless one-sided horizontal-velocity-weighted 3-point sole clearance
            self.assertFalse(hasattr(env.ssr_rewards, "feet_peak_clearance"))
            env.ssr_rewards.reset(torch.arange(4, device=device))
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            _set_state(root_z=0.68)
            sole_z_base = float(robot.data.site_pos_w[0, env.foot_site_ids[0], 2].item())

            # (a) Zero-penalty gates: stance contact (even moving), stationary swing (spawn drop), zero cmd
            st_gate = torch.zeros(4, 13, device=device)
            st_gate[:, 0] = flat_x
            st_gate[:, 1] = flat_y
            st_gate[:, 2] = 0.68 + (0.02 - sole_z_base)  # low 2 cm sole height
            st_gate[:, 3] = 1.0
            st_gate[0, 7] = 1.0  # env 0: stance contact with vx=1.0 -> 0.0
            st_gate[1, 7] = 0.0  # env 1: airborne stationary (vx=0, e.g. spawn drop) -> 0.0
            st_gate[2, 7] = 1.0  # env 2: airborne moving but zero command -> 0.0
            st_gate[3, 7] = 1.0  # env 3: airborne moving, moving cmd -> penalized
            robot.write_root_state_to_sim(st_gate)
            robot.write_joint_state_to_sim(
                q_def.unsqueeze(0).expand(4, -1),
                torch.zeros(4, NUM_ACTIONS, device=device),
                joint_ids=jctrl.joint_ids,
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.ssr_commands.commands[2] = torch.tensor([0.0, 0.0, 0.0], device=device)
            env.foot_contacts_binary[:] = torch.tensor(
                [[True, True], [False, True], [False, True], [False, True]], device=device
            )
            _, t_gate = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_gate["no_amp_foot_clearance"][0].item()), 0.0, places=5)
            self.assertAlmostEqual(float(t_gate["no_amp_foot_clearance"][1].item()), 0.0, places=5)
            self.assertAlmostEqual(float(t_gate["no_amp_foot_clearance"][2].item()), 0.0, places=5)
            expected_gate_3 = -NO_AMP_FOOT_CLEARANCE_WEIGHT * (
                (1.0 - 0.02 / NO_AMP_TARGET_CLEARANCE_M) ** 2
            ) * 1.0
            self.assertAlmostEqual(
                float(t_gate["no_amp_foot_clearance"][3].item()), expected_gate_3, delta=1e-2
            )

            # (b) Velocity scaling, velocity cap (2.0 m/s), and one-sided upper saturation (>= 5.0 cm)
            env.ssr_commands.commands[:] = torch.tensor([0.8, 0.0, 0.0], device=device)
            st_vel = torch.zeros(4, 13, device=device)
            st_vel[:, 0] = flat_x
            st_vel[:, 1] = flat_y
            st_vel[0, 2] = 0.68 + (0.02 - sole_z_base)  # 2 cm, vx = 0.8 m/s
            st_vel[1, 2] = 0.68 + (0.06 - sole_z_base)  # 6 cm (>= 5 cm), vx = 1.6 m/s -> 0.0
            st_vel[2, 2] = 0.68 + (0.02 - sole_z_base)  # 2 cm, vx = 1.6 m/s -> 2x env 0
            st_vel[3, 2] = 0.68 + (0.02 - sole_z_base)  # 2 cm, vx = 3.5 m/s -> capped at 2.0 m/s
            st_vel[:, 3] = 1.0
            st_vel[0, 7] = 0.8
            st_vel[1, 7] = 1.6
            st_vel[2, 7] = 1.6
            st_vel[3, 7] = 3.5
            robot.write_root_state_to_sim(st_vel)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            env.foot_contacts_binary[:] = torch.tensor([False, True], device=device)
            _, t_vel = env.ssr_rewards.compute_locomotion(env)
            def_2cm_sq = (1.0 - 0.02 / NO_AMP_TARGET_CLEARANCE_M) ** 2
            self.assertAlmostEqual(
                float(t_vel["no_amp_foot_clearance"][0].item()),
                -NO_AMP_FOOT_CLEARANCE_WEIGHT * def_2cm_sq * 0.8,
                delta=1e-2,
            )
            self.assertAlmostEqual(float(t_vel["no_amp_foot_clearance"][1].item()), 0.0, places=5)
            self.assertAlmostEqual(
                float(t_vel["no_amp_foot_clearance"][2].item()),
                -NO_AMP_FOOT_CLEARANCE_WEIGHT * def_2cm_sq * 1.6,
                delta=1e-2,
            )
            self.assertAlmostEqual(
                float(t_vel["no_amp_foot_clearance"][3].item()),
                -NO_AMP_FOOT_CLEARANCE_WEIGHT * def_2cm_sq * NO_AMP_CLEARANCE_VEL_CAP,
                delta=1e-2,
            )

            # (c) 3-point toe-droop sensitivity: sole center at 5.5 cm (> 5 cm) is 0 when flat,
            #     but triggers penalty when ankle pitches toe-down so toe drops below 5.0 cm.
            q_toe = q_def.unsqueeze(0).expand(4, -1).clone()
            q_toe[1, 4] += 0.30  # env 1 right ankle plantarflexed ~+17 deg (toe down)
            st_toe = torch.zeros(4, 13, device=device)
            st_toe[:, 0] = flat_x
            st_toe[:, 1] = flat_y
            st_toe[:, 2] = 0.68 + (0.055 - sole_z_base)
            st_toe[:, 3] = 1.0
            st_toe[:, 7] = 1.0
            robot.write_root_state_to_sim(st_toe)
            robot.write_joint_state_to_sim(
                q_toe, torch.zeros(4, NUM_ACTIONS, device=device), joint_ids=jctrl.joint_ids
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            # Re-align env 1 root_z so right sole center stays strictly at 0.055 m (> 0.050 m)
            r_ctr_z1 = float(robot.data.site_pos_w[1, env.foot_site_ids[0], 2].item())
            st_toe[1, 2] += 0.055 - r_ctr_z1
            robot.write_root_state_to_sim(st_toe)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)
            r_pos1 = robot.data.site_pos_w[1, env.foot_site_ids[0], :]
            r_quat1 = robot.data.site_quat_w[1, env.foot_site_ids[0], :]
            toe_rel = torch.tensor(
                [NO_AMP_SOLE_HALF_SPAN_X, 0.0, NO_AMP_SOLE_CAPSULE_RADIUS], device=device
            )
            toe_z1 = float((r_pos1 + quat_apply(r_quat1, toe_rel))[2].item()) - NO_AMP_SOLE_CAPSULE_RADIUS
            self.assertGreaterEqual(float(r_pos1[2].item()), 0.054)
            self.assertLess(toe_z1, 0.035)
            _, t_toe_clr = env.ssr_rewards.compute_locomotion(env)
            self.assertAlmostEqual(float(t_toe_clr["no_amp_foot_clearance"][0].item()), 0.0, places=5)
            expected_toe_1 = -NO_AMP_FOOT_CLEARANCE_WEIGHT * (
                (1.0 - toe_z1 / NO_AMP_TARGET_CLEARANCE_M) ** 2
            ) * 1.0
            self.assertAlmostEqual(
                float(t_toe_clr["no_amp_foot_clearance"][1].item()), expected_toe_1, delta=5e-3
            )
            self.assertLess(float(t_toe_clr["no_amp_foot_clearance"][1].item()), -0.02)

            # 5. Exact C2 sagittal mirror invariance across ALL 24 locomotion reward terms
            env.ssr_rewards.reset(torch.arange(4, device=device))
            q_sym = q_def.unsqueeze(0).expand(4, -1).clone()
            dq_sym = torch.zeros(4, NUM_ACTIONS, device=device)
            # Arbitrary asymmetric state on env 0 (including toe-down right ankle to activate clearance)
            q_sym[0, 0] += 0.20
            q_sym[0, 1] += 0.11
            q_sym[0, 2] -= 0.19
            q_sym[0, 3] += 0.25
            q_sym[0, 4] += 0.25
            q_sym[0, 7] -= 0.04
            q_sym[0, 8] += 0.08
            q_sym[0, 12] += 0.22
            q_sym[0, 13] += 0.30
            q_sym[0, 14] -= 0.18
            dq_sym[0, 0] = 1.2
            dq_sym[0, 2] = -0.9
            dq_sym[0, 12] = 2.4
            dq_sym[0, 13] = -1.5
            dq_sym[0, 18] = 0.8
            # Env 1 is the exact sagittal mirror of env 0
            q_sym[1] = mirror_joint_block(q_sym[0] - q_def) + q_def
            dq_sym[1] = mirror_joint_block(dq_sym[0])

            st_sym = torch.zeros(4, 13, device=device)
            st_sym[:, 0] = flat_x
            st_sym[:, 1] = flat_y
            st_sym[:, 2] = 0.66
            st_sym[:, 3] = 1.0
            # Mirror velocities: vx -> vx, vy -> -vy, wz -> -wz
            st_sym[0, 7:10] = torch.tensor([0.35, 0.12, 0.0], device=device)
            st_sym[1, 7:10] = torch.tensor([0.35, -0.12, 0.0], device=device)
            st_sym[0, 10:13] = torch.tensor([0.15, -0.10, 0.55], device=device)
            st_sym[1, 10:13] = torch.tensor([-0.15, -0.10, -0.55], device=device)
            robot.write_root_state_to_sim(st_sym)
            robot.write_joint_state_to_sim(q_sym, dq_sym, joint_ids=jctrl.joint_ids)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            env.ssr_commands.commands[0] = torch.tensor([0.50, 0.18, 0.70], device=device)
            env.ssr_commands.commands[1] = torch.tensor([0.50, -0.18, -0.70], device=device)
            # Mirror contact & timer state (swap right <-> left); test active positive plateau, clearance & upper excess
            env.ssr_rewards.has_foot_contact[:] = True
            env.ssr_rewards.prev_contacts[0] = torch.tensor([False, True], device=device)
            env.ssr_rewards.prev_contacts[1] = torch.tensor([True, False], device=device)
            env.ssr_rewards.feet_air_time[0] = torch.tensor([0.24, 0.0], device=device)
            env.ssr_rewards.feet_air_time[1] = torch.tensor([0.0, 0.24], device=device)
            env.ssr_rewards.feet_stance_time[0] = torch.tensor([0.0, 0.24], device=device)
            env.ssr_rewards.feet_stance_time[1] = torch.tensor([0.24, 0.0], device=device)
            env.foot_contacts_binary[0] = torch.tensor([False, True], device=device)
            env.foot_contacts_binary[1] = torch.tensor([True, False], device=device)
            # Zero out action buffers and contact forces for clean mirror comparison
            jctrl.clipped_actions.zero_()
            jctrl.prev_action.zero_()
            jctrl.prev_prev_action.zero_()
            jctrl.delayed_actions.zero_()
            jctrl.torques.zero_()
            env.foot_contact_forces_w.zero_()

            tot_air, terms_air = env.ssr_rewards.compute_locomotion(env)
            self.assertGreater(float(terms_air["feet_air_time"][0].item()), 0.1)
            self.assertLess(float(terms_air["no_amp_foot_clearance"][0].item()), -1e-3)
            for name, val in terms_air.items():
                self.assertAlmostEqual(
                    float(val[0].item()),
                    float(val[1].item()),
                    places=4,
                    msg=f"Airborne C2 mirror mismatch on term '{name}'",
                )
            self.assertAlmostEqual(float(tot_air[0].item()), float(tot_air[1].item()), places=4)

            # Check airborne excess (> 0.70 s) for exact C2 symmetry
            env.ssr_rewards.feet_air_time[0] = torch.tensor([0.78, 0.0], device=device)
            env.ssr_rewards.feet_air_time[1] = torch.tensor([0.0, 0.78], device=device)
            tot_long, terms_long = env.ssr_rewards.compute_locomotion(env)
            self.assertLess(float(terms_long["feet_air_time"][0].item()), -0.1)
            self.assertAlmostEqual(
                float(terms_long["feet_air_time"][0].item()),
                float(terms_long["feet_air_time"][1].item()),
                places=4,
            )
            self.assertAlmostEqual(float(tot_long[0].item()), float(tot_long[1].item()), places=4)

            # Also check premature touchdown step (triggering short-swing penalty & contact_slippage, zeroing clearance) for exact C2 symmetry
            env.ssr_rewards.prev_contacts[0] = torch.tensor([False, True], device=device)
            env.ssr_rewards.prev_contacts[1] = torch.tensor([True, False], device=device)
            env.ssr_rewards.feet_air_time[0] = torch.tensor([0.10, 0.0], device=device)
            env.ssr_rewards.feet_air_time[1] = torch.tensor([0.0, 0.10], device=device)
            env.foot_contacts_binary[0] = torch.tensor([True, True], device=device)
            env.foot_contacts_binary[1] = torch.tensor([True, True], device=device)
            tot_td, terms_td = env.ssr_rewards.compute_locomotion(env)
            expected_short_td = -NO_AMP_AIR_TIME_SHORT_WEIGHT * (
                (1.0 - 0.10 / NO_AMP_AIR_TIME_PEAK) ** 2
            )
            self.assertAlmostEqual(
                float(terms_td["feet_air_time"][0].item()), expected_short_td, places=4
            )
            self.assertAlmostEqual(float(terms_td["no_amp_foot_clearance"][0].item()), 0.0, places=5)
            for name, val in terms_td.items():
                self.assertAlmostEqual(
                    float(val[0].item()),
                    float(val[1].item()),
                    places=4,
                    msg=f"Touchdown C2 mirror mismatch on term '{name}'",
                )
            self.assertAlmostEqual(float(tot_td[0].item()), float(tot_td[1].item()), places=4)
        finally:
            env.close()

    def test_compiled_foothold_matches_heightfield_reference(self) -> None:
        from mjlab.utils.lab_api.math import quat_apply, yaw_quat
        from ssr_mjlab.tasks.rewards import SIGMA_F, SUPPORT_EPS_H

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tcfg = SsrTerrainCfg(num_levels=4, seed=19)
        cfg = make_ssr_env_cfg(
            num_envs=16,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            compile_env_kernels=True,
            seed=3,
        )
        env = SsrEnv(cfg, device=device)
        try:
            env.reset()
            torch.manual_seed(7)
            # Tilt roots randomly to test arbitrary 3D orientation yaw extraction parity
            robot = env.scene["robot"]
            rs = torch.zeros(16, 13, device=device)
            rs[:, :3] = env.root_pos_w
            rq = torch.randn(16, 4, device=device)
            rq = rq / rq.norm(dim=-1, keepdim=True)
            rs[:, 3:7] = rq
            robot.write_root_state_to_sim(rs)
            env.sim.forward()

            # Mixed stance / swing / double-swing contacts across all 7 terrain columns
            contacts = torch.rand(16, 2, device=device) < 0.5
            env.foot_contacts_binary.copy_(contacts)
            mu_b = torch.randn(16, 2, 2, device=device) * 0.25
            sigma = torch.empty(16, 2, device=device).uniform_(0.02, 0.12)
            ref_rp = env.root_pos_w.clone() + torch.randn(16, 3, device=device) * 0.05
            ref_rq = torch.randn(16, 4, device=device)
            ref_rq = ref_rq / ref_rq.norm(dim=-1, keepdim=True)

            # Reference implementation using TerrainHeightField.compute_support_deficiency
            hf = env.heightfield
            rw = env.ssr_rewards
            foot_pos_w = env.foot_sole_pos_w
            foot_yaw = env.foot_sole_yaw
            c_f = contacts.to(torch.float32)
            is_slope = env.ssr_curriculum.is_slope.unsqueeze(-1)

            ref_rho_stance = hf.compute_support_deficiency(
                foot_pos_w[:, :, :2], foot_yaw, sole_z=foot_pos_w[:, :, 2], eps_h=SUPPORT_EPS_H
            )

            # 1. Stance-only path (foothold_active=False)
            env.ssr_curriculum.foothold_active = False
            got_rf_inactive = rw.compute_foothold(
                env,
                imagined_mu_b=mu_b,
                imagined_sigma=sigma,
                imagined_root_pos_w=ref_rp,
                imagined_root_quat_w=ref_rq,
            )
            ref_rho_inactive = torch.where(
                is_slope, torch.zeros_like(ref_rho_stance), c_f * ref_rho_stance
            )
            ref_rf_inactive = torch.exp(-(ref_rho_inactive.sum(dim=-1) ** 2) / SIGMA_F)
            self.assertLess(float((got_rf_inactive - ref_rf_inactive).abs().max().item()), 1e-6)
            self.assertLess(float((rw.last_rho_stance - ref_rho_stance).abs().max().item()), 1e-6)

            # 2. Active 5x5 quadrature path (foothold_active=True)
            env.ssr_curriculum.foothold_active = True
            got_rf_active = rw.compute_foothold(
                env,
                imagined_mu_b=mu_b,
                imagined_sigma=sigma,
                imagined_root_pos_w=ref_rp,
                imagined_root_quat_w=ref_rq,
            )
            mu_3d_b = torch.zeros(16, 2, 3, device=device)
            mu_3d_b[:, :, :2] = mu_b
            q_rep = yaw_quat(ref_rq).unsqueeze(1).expand(-1, 2, -1)
            mu_w = ref_rp[:, :2].unsqueeze(1) + quat_apply(q_rep, mu_3d_b)[:, :, :2]
            pts_xy = mu_w.unsqueeze(2) + sigma.unsqueeze(-1).unsqueeze(-1) * rw._quad_offsets.view(1, 1, 25, 2)
            rho_samples = hf.compute_support_deficiency(
                pts_xy, foot_yaw.unsqueeze(-1).expand(-1, -1, 25), sole_z=None, eps_h=SUPPORT_EPS_H
            )
            rho_swing = (rho_samples * rw._quad_weights.view(1, 1, 25)).sum(dim=-1)
            ref_rho_active = torch.where(
                is_slope,
                torch.zeros_like(ref_rho_stance),
                c_f * ref_rho_stance + (1.0 - c_f) * rho_swing,
            )
            ref_rf_active = torch.exp(-(ref_rho_active.sum(dim=-1) ** 2) / SIGMA_F)
            self.assertLess(float((got_rf_active - ref_rf_active).abs().max().item()), 1e-6)
            self.assertLess(float((rw.last_rho_stance - ref_rho_stance).abs().max().item()), 1e-6)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
