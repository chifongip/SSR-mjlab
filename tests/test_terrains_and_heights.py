"""Unit tests for SSR 5x20 terrains, 2.5cm heightfield, support deficiency, and TerrainBroadphase."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np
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
    NUM_ACTIONS,
    PHYSICS_DT,
    SsrJointControlCfg,
    make_x2_ultra_cfg,
)
from ssr_mjlab.terrains import (
    DEFAULT_TERRAIN_PROPORTIONS,
    NUM_LEVELS,
    TERRAIN_COLUMN_TO_ID,
    TERRAIN_COLUMNS,
    TERRAIN_TYPE_TO_ID,
    TERRAIN_TYPES,
    SsrTerrainCfg,
    TerrainBroadphase,
    TerrainHeightField,
    assign_terrain_columns,
    generate_ssr_terrain,
    resolve_terrain_column,
)


class TestTerrainsAndHeights(unittest.TestCase):
    def test_7col_20lvl_terrain_generation_and_analytical_heights(self) -> None:
        cfg = SsrTerrainCfg(seed=123)
        spec = mujoco.MjSpec()
        gen = generate_ssr_terrain(spec, cfg)
        model = spec.compile()
        self.assertEqual(gen.tile_origins.shape, (NUM_LEVELS, len(TERRAIN_COLUMNS), 3))
        self.assertEqual(gen.column_names, TERRAIN_COLUMNS)
        self.assertGreater(model.ngeom, 200)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        hf = TerrainHeightField(gen, device=device)

        # Check all 7 terrain columns at max level (row=19)
        for col, col_name in enumerate(TERRAIN_COLUMNS):
            x0, x1, y0, y1 = gen.tile_bounds[19, col]
            ymid = 0.5 * (y0 + y1)
            # Start pad & end pad must be exactly 0.0 m
            q_pads = torch.tensor(
                [[x0 + 0.5, ymid], [x1 - 0.5, ymid]], device=device, dtype=torch.float32
            )
            self.assertTrue(
                torch.allclose(hf.sample_world(q_pads), torch.zeros(2, device=device), atol=1e-4),
                f"{col_name} start/end pad not zero",
            )
            if col_name == "slope_smooth":
                self.assertTrue(bool(gen.tile_is_slope[19, col]))
                expected_z = 2.0 * np.tan(np.deg2rad(20.0))
                z = hf.sample_world(torch.tensor([[x0 + 3.9, ymid]], device=device))
                self.assertAlmostEqual(float(z.item()), expected_z, delta=1e-3)
            elif col_name == "slope_rough":
                self.assertTrue(bool(gen.tile_is_slope[19, col]))
                xs_crest = np.linspace(x0 + 3.55, x0 + 4.75, 10)
                ys_crest = np.linspace(y0 + 0.25, y1 - 0.25, 8)
                gx, gy = np.meshgrid(xs_crest, ys_crest, indexing="ij")
                q_crest = torch.tensor(
                    np.stack([gx.ravel(), gy.ravel()], axis=-1), device=device, dtype=torch.float32
                )
                z_crest = hf.sample_world(q_crest)
                expected_valley = -2.0 * np.tan(np.deg2rad(20.0))
                self.assertLess(float((z_crest - expected_valley).abs().max().item()), 0.03)
                self.assertGreater(float(z_crest.std().item()), 1e-3)
            elif col_name == "stairs_up":
                z_top = hf.sample_world(torch.tensor([[x0 + 4.15, ymid]], device=device))
                self.assertAlmostEqual(float(z_top.item()), 1.20, delta=1e-3)
            elif col_name == "stairs_down":
                z_bot = hf.sample_world(torch.tensor([[x0 + 4.15, ymid]], device=device))
                self.assertAlmostEqual(float(z_bot.item()), -1.20, delta=1e-3)
            elif col_name == "gap":
                z_pit = hf.sample_world(torch.tensor([[x0 + 2.55, ymid]], device=device))
                self.assertAlmostEqual(float(z_pit.item()), -0.60, delta=1e-3)
            elif col_name == "platform":
                z_plat = hf.sample_world(torch.tensor([[x0 + 4.0, ymid]], device=device))
                self.assertAlmostEqual(float(z_plat.item()), 0.40, delta=1e-3)

    def test_assign_terrain_columns_proportions_and_aliases(self) -> None:
        # 1. Resolve all 7 canonical names + aliases
        for idx, name in enumerate(TERRAIN_COLUMNS):
            self.assertEqual(resolve_terrain_column(name), idx)
        self.assertEqual(resolve_terrain_column("slope"), TERRAIN_COLUMN_TO_ID["slope_smooth"])
        self.assertEqual(resolve_terrain_column("stairs"), TERRAIN_COLUMN_TO_ID["stairs_up"])
        with self.assertRaises(ValueError):
            resolve_terrain_column("unknown_terrain")

        # 2. Proportions give exact 10/10/10/10/20/20/20% (20% per semantic family)
        for n_envs in (10, 100, 4096):
            cols = assign_terrain_columns(n_envs, DEFAULT_TERRAIN_PROPORTIONS)
            self.assertEqual(cols.shape, (n_envs,))
            counts = [(cols == c).sum().item() for c in range(len(TERRAIN_COLUMNS))]
            for c, p in enumerate(DEFAULT_TERRAIN_PROPORTIONS):
                self.assertAlmostEqual(counts[c] / n_envs, p, delta=1.0 / n_envs + 1e-9)
            # Semantic family counts: slope = col0+col1, stairs = col2+col3, discrete=col4, gap=col5, platform=col6
            sem_counts = [
                counts[0] + counts[1],
                counts[2] + counts[3],
                counts[4],
                counts[5],
                counts[6],
            ]
            for sc in sem_counts:
                self.assertAlmostEqual(sc / n_envs, 0.20, delta=1.0 / n_envs + 1e-9)

        # 3. Even at num_envs=5, all 5 semantic terrain families are covered
        cols5 = assign_terrain_columns(5, DEFAULT_TERRAIN_PROPORTIONS)
        sem5 = {
            TERRAIN_TYPE_TO_ID[t]
            for c in cols5.tolist()
            for t in (
                "slope" if c in (0, 1) else "stairs" if c in (2, 3) else TERRAIN_COLUMNS[c],
            )
        }
        self.assertEqual(len(sem5), len(TERRAIN_TYPES))

        # 4. Invalid proportions raise ValueError
        with self.assertRaises(ValueError):
            assign_terrain_columns(10, (0.5, 0.5))
        with self.assertRaises(ValueError):
            SsrTerrainCfg(terrain_proportions=(0.0,) * 7)

    def test_base_and_foot_heightmaps_and_support_deficiency(self) -> None:
        cfg = SsrTerrainCfg(num_levels=4, seed=7)
        spec = mujoco.MjSpec()
        gen = generate_ssr_terrain(spec, cfg)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        hf = TerrainHeightField(gen, device=device)

        # Pick platform tile at level=3 (row 3, col=platform -> height 0.40 m on center platform)
        x0, x1, y0, y1 = gen.tile_bounds[3, TERRAIN_COLUMN_TO_ID["platform"]]
        ymid = 0.5 * (y0 + y1)

        root_pos = torch.tensor([[x0 + 0.75, ymid, 0.68]], device=device)
        root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
        hb = hf.sample_base_heightmap(root_pos, root_quat)
        self.assertEqual(hb.shape, (1, 18, 10))
        # On symmetric flat start pad, Hb must match M_2D horizontal flip along Y
        self.assertTrue(torch.allclose(hb, torch.flip(hb, dims=[-1]), atol=1e-5))

        foot_pos = torch.tensor(
            [[[x0 + 0.75, ymid - 0.14, 0.0], [x0 + 0.75, ymid + 0.14, 0.0]]],
            device=device,
        )
        foot_quat = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], device=device
        )
        h_f = hf.sample_foot_heightmaps(foot_pos, foot_quat)
        self.assertEqual(h_f.shape, (1, 2, 10, 5))

        # Support deficiency: flat ground -> 0.0
        rho_flat = hf.compute_support_deficiency(
            torch.tensor([[x0 + 0.75, ymid]], device=device),
            torch.tensor([0.0], device=device),
            sole_z=torch.tensor([0.0], device=device),
        )
        self.assertAlmostEqual(float(rho_flat.item()), 0.0, delta=1e-5)

        # Half-overhanging the platform drop edge at x = mid1 - 0.8 (x0 + 6.0):
        # x < x0 + 6.0 is at 0.40 m, x > x0 + 6.0 is at 0.0 m -> 5 of 10 rows unsupported -> rho ~ 0.5
        edge_x = float(x0 + 6.0)
        rho_edge_stance = hf.compute_support_deficiency(
            torch.tensor([[edge_x, ymid]], device=device),
            torch.tensor([0.0], device=device),
            sole_z=torch.tensor([0.40], device=device),
        )
        rho_edge_img = hf.compute_support_deficiency(
            torch.tensor([[edge_x, ymid]], device=device),
            torch.tensor([0.0], device=device),
            sole_z=None,
        )
        self.assertAlmostEqual(float(rho_edge_stance.item()), 0.50, delta=0.11)
        self.assertAlmostEqual(float(rho_edge_img.item()), 0.50, delta=0.11)

    def test_terrain_broadphase_and_multi_env_step(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for TerrainBroadphase test")

        tcfg = SsrTerrainCfg(num_levels=20, seed=99)
        holder: dict[str, object] = {}

        def _spec_fn(spec: mujoco.MjSpec) -> None:
            holder["gen"] = generate_ssr_terrain(spec, tcfg)

        robot_cfg = make_x2_ultra_cfg()
        # Spawn on row 0 col 0 flat pad
        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(
                num_envs=8,
                terrain=TerrainEntityCfg(terrain_type="plane"),
                entities={"robot": robot_cfg},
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
            episode_length_s=2.0,
            decimation=CONTROL_DECIMATION,
            sim=SimulationCfg(
                nconmax=64, njmax=300, mujoco=MujocoCfg(timestep=PHYSICS_DT)
            ),
        )
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        try:
            bp = TerrainBroadphase.install(env.sim, min_pairs=1)
            self.assertIsNotNone(bp, "TerrainBroadphase failed to install on full 5x20 SSR terrain")
            gen = holder["gen"]
            sx, sy, sz = gen.tile_origins[0, 0]  # type: ignore[attr-defined]
            env.reset()
            root_state = torch.zeros(8, 13, device="cuda:0")
            root_state[:, 0] = float(sx)
            root_state[:, 1] = float(sy)
            root_state[:, 2] = float(sz) + 0.68
            root_state[:, 3] = 1.0
            env.scene["robot"].write_root_state_to_sim(root_state)
            bp.forward_after_reset()

            zero = torch.zeros(8, NUM_ACTIONS, device="cuda:0")
            for _ in range(10):
                env.step(zero)
            z = env.scene["robot"].data.root_link_pos_w[:, 2]
            self.assertTrue(torch.isfinite(z).all())
            self.assertTrue(torch.all((z > 0.60) & (z < 0.72)))
        finally:
            env.close()

    def test_ssr_env_has_no_z0_plane_and_gap_is_physically_hollow(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for SsrEnv Gap drop regression test")

        from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg, pin_env_to_tile

        tcfg = SsrTerrainCfg(num_levels=20, seed=42)
        env_cfg = make_ssr_env_cfg(
            num_envs=1,
            terrain_cfg=tcfg,
            enable_depth=False,
            enable_dr=False,
            use_amp=False,
            spatial_broadphase=False,
            seed=42,
        )
        env = SsrEnv(env_cfg, device="cuda:0")
        try:
            m = env.sim.mj_model
            for i in range(m.ngeom):
                if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
                    self.assertEqual(int(m.geom_contype[i]), 0)
                    self.assertEqual(int(m.geom_conaffinity[i]), 0)
                    self.assertLessEqual(float(m.geom_pos[i, 2]), tcfg.floor_depth + 1e-6)

            col_idx, lvl_idx = pin_env_to_tile(env, "gap", 19, jitter=0.0)
            x0, _, y0, y1 = env._generated_terrain.tile_bounds[lvl_idx, col_idx]
            ymid = 0.5 * (y0 + y1)
            # Place robot directly over center of gap 1 (tx0 + 2.15 .. tx0 + 2.95, width=0.80 m)
            gap1_center_x = float(x0) + tcfg.start_pad_length + 0.65 + 0.5 * tcfg.gap_width_range[1]
            root_state = torch.zeros(1, 13, device="cuda:0")
            root_state[0, 0] = gap1_center_x
            root_state[0, 1] = float(ymid)
            root_state[0, 2] = 0.68
            root_state[0, 3] = 1.0
            env.scene["robot"].write_root_state_to_sim(root_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=0.0)

            zero = torch.zeros(1, NUM_ACTIONS, device="cuda:0")
            min_foot_z = float("inf")
            saw_gap_drop = False
            for _ in range(30):
                _, _, dones, extras = env.step(zero)
                pre_foot_z = float(extras["pre_reset_foot_sole_pos_w"][0, :, 2].min().item())
                min_foot_z = min(min_foot_z, pre_foot_z)
                if bool(extras["terminations"]["gap_foot_drop"][0].item()):
                    saw_gap_drop = True
                if dones.any():
                    break

            self.assertLess(min_foot_z, -0.15, f"Robot caught above z=0 plane (min_foot_z={min_foot_z})")
            self.assertTrue(saw_gap_drop, "Expected Gap drop termination when stepping over open trench")
        finally:
            env.close()

    def test_ssr_env_with_spatial_broadphase_reset_and_step(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for TerrainBroadphase SsrEnv test")

        from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg

        tcfg = SsrTerrainCfg(num_levels=20, seed=42)
        env_cfg = make_ssr_env_cfg(
            num_envs=16,
            terrain_cfg=tcfg,
            enable_depth=True,
            enable_dr=True,
            use_amp=False,
            spatial_broadphase=True,
            seed=42,
        )
        env = SsrEnv(env_cfg, device="cuda:0")
        try:
            self.assertIsNotNone(env.terrain_broadphase)
            obs, _ = env.reset()
            self.assertEqual(obs["proprio"].shape, (16, 72))
            act = torch.zeros(16, NUM_ACTIONS, device="cuda:0")
            for _ in range(10):
                obs, _, dones, _ = env.step(act)
                self.assertTrue(torch.isfinite(obs["proprio"]).all())
            # Also exercise partial reset path after full reset
            env.reset(env_ids=torch.tensor([0, 3, 7], device="cuda:0"))
            obs2, _, _, _ = env.step(act)
            self.assertTrue(torch.isfinite(obs2["proprio"]).all())
        finally:
            env.close()

    def test_rasterize_box_cell_center_alignment(self) -> None:
        from ssr_mjlab.terrains.config import TERRAIN_GEOM_GROUP

        cfg = SsrTerrainCfg(num_levels=20, seed=42)
        spec = mujoco.MjSpec()
        gen = generate_ssr_terrain(spec, cfg)
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)

        geomgroup = np.zeros(6, dtype=np.uint8)
        geomgroup[TERRAIN_GEOM_GROUP] = 1
        geomid = np.array([-1], dtype=np.int32)
        ox, oy = gen.origin_xy
        res = gen.resolution

        # Verify all 7 columns (plus Level 0 rough slope) cell-center agreement with mj_ray
        for row in (0, 19):
            cols = (TERRAIN_COLUMN_TO_ID["slope_rough"],) if row == 0 else tuple(range(len(TERRAIN_COLUMNS)))
            for col in cols:
                x0, x1, y0, y1 = gen.tile_bounds[row, col]
                y_off = 0.5 * (y0 + y1) + 0.11  # avoid exact patch seam at tile midline
                for x in np.linspace(x0 + 0.1, x1 - 0.1, 40):
                    ix = int(np.floor((x - ox) / res))
                    iy = int(np.floor((y_off - oy) / res))
                    xc = ox + (ix + 0.5) * res
                    yc = oy + (iy + 0.5) * res
                    dist = mujoco.mj_ray(
                        m,
                        d,
                        np.array([xc, yc, 5.0]),
                        np.array([0.0, 0.0, -1.0]),
                        geomgroup,
                        1,
                        -1,
                        geomid,
                    )
                    self.assertGreater(dist, 0.0)
                    z_mj = 5.0 - dist
                    z_hf = float(gen.height_grid[ix, iy])
                    self.assertAlmostEqual(
                        z_mj,
                        z_hf,
                        delta=1e-4,
                        msg=f"row={row} col={col} x={xc:.4f} z_mj={z_mj} z_hf={z_hf}",
                    )

    def test_broadphase_suspend_gc_during_capture(self) -> None:
        import gc
        from ssr_mjlab.terrains.broadphase import _suspend_gc

        was_enabled = gc.isenabled()
        gc.enable()
        try:
            with _suspend_gc():
                self.assertFalse(gc.isenabled())
            self.assertTrue(gc.isenabled())
        finally:
            if not was_enabled:
                gc.disable()


if __name__ == "__main__":
    unittest.main()
