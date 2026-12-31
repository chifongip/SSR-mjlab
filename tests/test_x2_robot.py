"""Unit tests for the 31-DoF (21 policy + 10 PD-held) AgiBot X2 Ultra MJLab model and controller."""

from __future__ import annotations

import unittest
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch
import trimesh
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs.mdp import time_out
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from ssr_mjlab import get_x2_source_dir
from ssr_mjlab.robots.x2_ultra import (
    ALL_JOINT_NAMES,
    CAMERA_MOUNTS,
    CANONICAL_JOINT_NAMES,
    CONTROL_DECIMATION,
    DEFAULT_JOINT_POS,
    EXCLUDED_JOINTS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    FIXED_JOINT_NAMES,
    HAND_BODY_NAMES,
    HAND_PALM_SITE_NAMES,
    HEAD_CAMERA_MOUNT,
    JOINT_FRICTIONLOSS,
    JOINT_SOFT_LIMIT_FACTOR,
    MIRROR_JOINT_SIGNS,
    NUM_ACTIONS,
    NUM_FIXED_JOINTS,
    NUM_TOTAL_JOINTS,
    PHYSICS_DT,
    SsrJointControlCfg,
    WAIST_CAMERA_MOUNT,
    build_x2_ultra_spec,
    get_camera_mount,
    get_occluder_mesh_manifest,
    make_x2_ultra_cfg,
)


def _ground_spec(spec: mujoco.MjSpec) -> None:
    plane = spec.geom("terrain")
    plane.contype = 0
    plane.conaffinity = 1
    plane.friction[0] = 1.0


class TestX2UltraRobot(unittest.TestCase):
    def test_31_articulated_joints_hand_sites_and_contact_exclusions(self) -> None:
        spec = build_x2_ultra_spec()
        model = spec.compile()
        joint_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(model.njnt)
            if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
        ]
        self.assertEqual(len(joint_names), NUM_TOTAL_JOINTS)
        self.assertEqual(NUM_TOTAL_JOINTS, NUM_ACTIONS + NUM_FIXED_JOINTS)
        self.assertEqual(set(joint_names), set(ALL_JOINT_NAMES))
        self.assertEqual(EXCLUDED_JOINTS, FIXED_JOINT_NAMES)
        for fixed in FIXED_JOINT_NAMES:
            self.assertIn(fixed, joint_names)

        # Floating base 6 DoFs have 0 frictionloss; all 31 articulated joints use JOINT_FRICTIONLOSS
        self.assertTrue(np.allclose(model.dof_frictionloss[:6], 0.0))
        self.assertTrue(np.allclose(model.dof_frictionloss[6:], JOINT_FRICTIONLOSS))
        self.assertAlmostEqual(JOINT_SOFT_LIMIT_FACTOR, 0.98, places=5)

        # Hand sites attach to *_wrist_roll_link
        for body_name, site_name in zip(HAND_BODY_NAMES, HAND_PALM_SITE_NAMES, strict=True):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            self.assertGreaterEqual(sid, 0)
            self.assertEqual(int(model.site_bodyid[sid]), bid)

        # All 4 adjacent-body contact exclusions from docs/x2_ultra_no_head.xml preserved
        self.assertEqual(model.nexclude, 4)

    def test_total_mass_conservation(self) -> None:
        source_root = ET.parse(get_x2_source_dir() / "x2_ultra.xml").getroot()
        orig_mass = sum(
            float(el.attrib["mass"]) for el in source_root.iter("inertial")
        )
        spec = build_x2_ultra_spec()
        model = spec.compile()
        compiled_mass = float(np.sum(model.body_mass))
        self.assertAlmostEqual(compiled_mass, orig_mass, delta=1e-4)

    def test_joint_axes_and_home_keyframe_symmetry(self) -> None:
        spec = build_x2_ultra_spec()
        model = spec.compile()
        name_to_id = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in CANONICAL_JOINT_NAMES
        }
        # Compare left-right pairs in canonical order
        r_leg = slice(0, 6)
        l_leg = slice(6, 12)
        r_arm = slice(13, 17)
        l_arm = slice(17, 21)

        def_pos = np.asarray(DEFAULT_JOINT_POS, dtype=np.float64)
        signs = np.asarray(MIRROR_JOINT_SIGNS, dtype=np.float64)

        # Default standing pose must be invariant under left-right mirroring
        self.assertTrue(np.allclose(def_pos[r_leg], def_pos[l_leg] * signs[l_leg]))
        self.assertEqual(def_pos[12], 0.0)
        self.assertTrue(np.allclose(def_pos[r_arm], def_pos[l_arm] * signs[l_arm]))

        # Joint axes must align with SSR sign table (pitch=+Y:+1, roll=+X:-1, yaw=+Z:-1)
        expected_axes = {
            "pitch": np.array([0.0, 1.0, 0.0]),
            "roll": np.array([1.0, 0.0, 0.0]),
            "yaw": np.array([0.0, 0.0, 1.0]),
            "knee": np.array([0.0, 1.0, 0.0]),
            "elbow": np.array([0.0, 1.0, 0.0]),
        }
        for name, jid in name_to_id.items():
            axis = model.jnt_axis[jid]
            for key, exp in expected_axes.items():
                if key in name:
                    self.assertTrue(np.allclose(axis, exp, atol=1e-5), f"{name}: {axis}")
                    break

    def test_decimated_occluder_triangle_budget(self) -> None:
        manifest = get_occluder_mesh_manifest()
        total_tris = 0
        for entries in manifest.values():
            for entry in entries:
                dec_path = entry["decimated_path"]
                self.assertTrue(
                    dec_path.exists(), f"Missing decimated STL: {dec_path}"
                )
                mesh = trimesh.load(dec_path, force="mesh")
                total_tris += len(mesh.faces)
        self.assertGreater(total_tris, 2000)
        self.assertLess(total_tris, 15000)

    def test_camera_mount_sites_and_presets(self) -> None:
        self.assertEqual(set(CAMERA_MOUNTS), {"waist", "head"})
        self.assertIs(get_camera_mount("waist"), WAIST_CAMERA_MOUNT)
        self.assertIs(get_camera_mount("head"), HEAD_CAMERA_MOUNT)
        with self.assertRaises(ValueError):
            get_camera_mount("unknown_camera")

        self.assertEqual(str(HEAD_CAMERA_MOUNT["parent_body"]), "head_pitch_link")
        model = build_x2_ultra_spec().compile()
        for preset, mount in CAMERA_MOUNTS.items():
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(mount["site_name"]))
            self.assertGreaterEqual(sid, 0, f"Missing camera site for preset {preset!r}")
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(mount["parent_body"]))
            self.assertEqual(int(model.site_bodyid[sid]), bid)
            self.assertTrue(
                np.allclose(model.site_pos[sid], np.asarray(mount["pos"], dtype=np.float64), atol=1e-6)
            )

    def test_pd_standing_settle_and_balance_2s(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(
                num_envs=4,
                terrain=TerrainEntityCfg(terrain_type="plane"),
                entities={"robot": make_x2_ultra_cfg()},
                spec_fn=_ground_spec,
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
                nconmax=64, njmax=400, mujoco=MujocoCfg(timestep=PHYSICS_DT)
            ),
        )
        env = ManagerBasedRlEnv(cfg, device=device)
        try:
            env.reset()
            zero_actions = torch.zeros(4, NUM_ACTIONS, device=device)
            # Phase A: Pure zero-action passive settle for 0.2 s (10 policy steps = 40 substeps)
            for _ in range(10):
                env.step(zero_actions)
            root_pos = env.scene["robot"].data.root_link_pos_w
            root_quat = env.scene["robot"].data.root_link_quat_w
            self.assertTrue(
                torch.all((root_pos[:, 2] >= 0.63) & (root_pos[:, 2] <= 0.70)),
                f"Passive settle height out of band: {root_pos[:, 2]}",
            )
            self.assertTrue(torch.all(root_quat[:, 0].abs() > 0.99))

            # Phase B: Verify Table 14 PD gains hold upright standing over 2.0 s
            # using constant equilibrium ankle trim (~0.82) compensating the +4.45 cm CoM overhang.
            env.reset()
            trim_actions = torch.zeros(4, NUM_ACTIONS, device=device)
            trim_actions[:, 4] = 0.82  # right_ankle_pitch_joint
            trim_actions[:, 10] = 0.82  # left_ankle_pitch_joint
            for _ in range(100):
                env.step(trim_actions)

            root_pos = env.scene["robot"].data.root_link_pos_w
            root_quat = env.scene["robot"].data.root_link_quat_w
            pelvis_z = root_pos[:, 2]
            self.assertTrue(
                torch.all((pelvis_z >= 0.63) & (pelvis_z <= 0.70)),
                f"Pelvis height out of standing band: {pelvis_z}",
            )
            self.assertTrue(torch.all(root_quat[:, 0].abs() > 0.99))

            # Phase C: Verify SsrJointControl keeps 21 policy actions while actively PD-holding all 10 fixed joints
            jctrl = env.action_manager.get_term("joint_control")
            self.assertEqual(jctrl.action_dim, NUM_ACTIONS)
            self.assertEqual(jctrl.fixed_dim, NUM_FIXED_JOINTS)
            self.assertEqual(tuple(jctrl.torques.shape), (4, NUM_ACTIONS))
            self.assertEqual(tuple(jctrl.fixed_torques.shape), (4, NUM_FIXED_JOINTS))
            # Waist pitch must resist upper-body pitch deflection with real finite stiffness (not zero torque)
            self.assertGreater(float(jctrl.fixed_torques[:, 0].abs().max().item()), 0.1)
            fixed_q = env.scene["robot"].data.joint_pos[:, jctrl.fixed_joint_ids]
            self.assertTrue(
                torch.all(fixed_q.abs() < 0.2),
                f"Fixed joints drifted excessively under PD hold: {fixed_q}",
            )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
