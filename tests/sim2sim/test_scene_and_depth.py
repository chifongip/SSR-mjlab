"""Tests for SSR-mjlab MuJoCo sim2sim scenes, depth camera, preprocessing, and viewer helpers."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from ssr_mjlab.robots.x2_ultra.config import (
    ALL_EFFORT_LIMITS_NM,
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    FIXED_JOINT_NAMES,
    HEAD_CAMERA_MOUNT,
    JOINT_ARMATURE,
    JOINT_FRICTIONLOSS,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
)
from ssr_mjlab.robots.x2_ultra.model import build_x2_ultra_spec
from ssr_mjlab.sim2sim.depth import (
    CROP_SIZE,
    MujocoDepthCamera,
    normalize_depth_meters,
    preprocess_depth_image,
)
from ssr_mjlab.sim2sim.scene import (
    DEFAULT_CONFIG_PATH,
    DEPTH_CAMERA_NAME,
    DEPTH_OCCLUDER_GEOM_GROUP,
    HEAD_CONFIG_PATH,
    TERRAIN_SECTIONS,
    add_camera_frustum_to_scene,
    build_sim2sim_model,
    depth_to_overlay_rgb,
    get_sim2sim_config_path,
    load_config,
    reset_robot_to_standing,
)
from ssr_mjlab.terrains.config import TERRAIN_GEOM_GROUP


@pytest.fixture(scope="module")
def course_info():
    return build_sim2sim_model("course", seed=42)


@pytest.fixture(scope="module")
def flat_info():
    return build_sim2sim_model("flat")


def test_course_scene_matches_training_x2_ultra_spec(course_info) -> None:
    model = course_info.mj_model
    train_model = build_x2_ultra_spec().compile()

    assert model.nu == NUM_TOTAL_JOINTS == 31
    assert model.ncam == 1
    assert len(course_info.excluded_contact_body_ids) == len(TERMINATION_EXCLUDED_BODIES)
    assert len(course_info.foot_site_ids) == 2

    # Static terrain attaches to worldbody (body 0), so nbody and stat.meanmass match robot only.
    assert model.nbody == train_model.nbody
    assert model.stat.meanmass == pytest.approx(train_model.stat.meanmass, rel=1e-4)
    assert model.stat.meanmass < 5.0
    np.testing.assert_allclose(model.stat.center, (0.0, 0.0, 0.5), atol=1e-6)
    # Dual-LOD: group 1 preserves full exterior CAD visual meshes while group 5 holds <15k depth proxies.
    g1_faces = sum(
        int(model.mesh_facenum[model.geom_dataid[gid]])
        for gid in range(model.ngeom)
        if model.geom_group[gid] == 1 and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
    )
    g5_faces = sum(
        int(model.mesh_facenum[model.geom_dataid[gid]])
        for gid in range(model.ngeom)
        if model.geom_group[gid] == DEPTH_OCCLUDER_GEOM_GROUP
        and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
    )
    assert g1_faces > 500_000, "Group 1 must preserve full-detail exterior visual meshes"
    assert 0 < g5_faces < 20_000, f"Group 5 depth proxies should be <20k faces, got {g5_faces}"
    for bidx in range(1, train_model.nbody):
        bname = mujoco.mj_id2name(train_model, mujoco.mjtObj.mjOBJ_BODY, bidx)
        sim_bidx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        assert sim_bidx >= 0
        assert model.body_mass[sim_bidx] == pytest.approx(train_model.body_mass[bidx], rel=1e-5)

    # All group-3 collision geoms match build_x2_ultra_spec() contact properties 1-to-1.
    train_col = [gid for gid in range(train_model.ngeom) if train_model.geom_group[gid] == 3]
    sim_col = [gid for gid in range(model.ngeom) if model.geom_group[gid] == 3]
    assert len(sim_col) == len(train_col)
    for t_gid in train_col:
        gname = mujoco.mj_id2name(train_model, mujoco.mjtObj.mjOBJ_GEOM, t_gid)
        s_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert s_gid >= 0
        assert model.geom_contype[s_gid] == train_model.geom_contype[t_gid]
        assert model.geom_conaffinity[s_gid] == train_model.geom_conaffinity[t_gid]
        assert model.geom_condim[s_gid] == train_model.geom_condim[t_gid]
        assert model.geom_priority[s_gid] == train_model.geom_priority[t_gid]

    # Elastic band perturbation force arrow must render at full ~1 m height (not squashed by terrain mass).
    data = mujoco.MjData(model)
    reset_robot_to_standing(course_info, data, DEFAULT_ROOT_POS)
    data.xfrc_applied[course_info.torso_body_id, :3] = (0.0, 0.0, 364.0)
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
    cam_v = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_v)
    scn = mujoco.MjvScene(model, maxgeom=2000)
    mujoco.mjv_updateScene(model, data, opt, mujoco.MjvPerturb(), cam_v, mujoco.mjtCatBit.mjCAT_ALL, scn)
    arrow_lengths = [
        float(scn.geoms[i].size[2])
        for i in range(scn.ngeom)
        if scn.geoms[i].type == mujoco.mjtGeom.mjGEOM_ARROW
    ]
    assert arrow_lengths and max(arrow_lengths) > 0.5

    # Canonical 21 + fixed 10 joints, actuator order, effort limits, armature, and frictionloss.
    for i, jname in enumerate(CANONICAL_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert jid >= 0
        assert int(course_info.qpos_adr[i]) == int(model.jnt_qposadr[jid])
        assert int(course_info.dof_adr[i]) == int(model.jnt_dofadr[jid])
        assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) == jname
        dof = int(course_info.dof_adr[i])
        assert model.dof_armature[dof] == pytest.approx(JOINT_ARMATURE)
        assert model.dof_frictionloss[dof] == pytest.approx(JOINT_FRICTIONLOSS)
    for i, jname in enumerate(FIXED_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert jid >= 0
        assert int(course_info.fixed_qpos_adr[i]) == int(model.jnt_qposadr[jid])
        assert int(course_info.fixed_dof_adr[i]) == int(model.jnt_dofadr[jid])
        assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, NUM_ACTIONS + i) == jname

    np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], ALL_EFFORT_LIMITS_NM)
    assert int((model.geom_group == TERRAIN_GEOM_GROUP).sum()) > 10
    assert [name for name, _, _ in TERRAIN_SECTIONS] == [
        "slope",
        "stairs",
        "discrete",
        "gap",
        "platform",
    ]


def test_flat_scene_and_custom_xml_config_resolution(flat_info, tmp_path: Path) -> None:
    model = flat_info.mj_model
    assert model.nu == NUM_TOTAL_JOINTS
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert floor_id >= 0
    assert model.geom_group[floor_id] == TERRAIN_GEOM_GROUP

    default_cfg = load_config(DEFAULT_CONFIG_PATH)
    assert default_cfg["SCENE"] == "course"
    assert default_cfg["SIMULATE_DT"] == pytest.approx(0.005)
    assert default_cfg["VIEWER_DT"] == pytest.approx(0.02)

    rel_cfg = tmp_path / "rel.yaml"
    rel_cfg.write_text("SCENE: custom_scene.xml\n")
    assert load_config(rel_cfg)["SCENE"] == str((tmp_path / "custom_scene.xml").resolve())


def test_depth_camera_symmetry_slant_distance_and_preprocessing(flat_info) -> None:
    model = flat_info.mj_model
    data = mujoco.MjData(model)
    reset_robot_to_standing(flat_info, data, DEFAULT_ROOT_POS)

    cam = MujocoDepthCamera(model, DEPTH_CAMERA_NAME)
    try:
        depth_m = cam.render_meters(data)
        depth_norm = cam.render_normalized(data)
    finally:
        cam.release()

    assert depth_m.shape == (CROP_SIZE, CROP_SIZE) and depth_m.dtype == np.float32
    assert depth_norm.shape == (CROP_SIZE, CROP_SIZE) and depth_norm.dtype == np.float32
    assert np.isfinite(depth_m).all() and np.isfinite(depth_norm).all()
    assert float(depth_norm.min()) >= 0.0 and float(depth_norm.max()) <= 1.0
    assert float(depth_norm.std()) > 0.01

    # Flat-floor depth must be strictly left-right symmetric.
    assert float(np.abs(depth_norm - depth_norm[:, ::-1]).max()) < 1e-5

    # Center pixel matches analytical flat-floor slant distance ~0.842 / sin(50 deg).
    expected_m = 0.842 / math.sin(math.radians(float(WAIST_CAMERA_MOUNT["pitch_down_deg"])))
    assert float(depth_m[18, 18]) == pytest.approx(expected_m, abs=0.05)
    np.testing.assert_allclose(depth_norm, normalize_depth_meters(depth_m), atol=1e-6)

    # Preprocess RealSense-style 640x360 16UC1 (millimeters) with 0-depth holes -> 36x36 [0, 1].
    raw_mm = np.full((360, 640), 1550, dtype=np.uint16)  # 1.55 m -> normalized 0.5
    raw_mm[0:10, 0:10] = 0  # invalid pixel -> clipped to far_clip (3.0 m)
    norm_from_16u = preprocess_depth_image(
        raw_mm, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0
    )
    assert norm_from_16u.shape == (36, 36) and norm_from_16u.dtype == np.float32
    assert float(norm_from_16u[18, 18]) == pytest.approx((1.55 - 0.1) / 2.9, abs=1e-4)


def test_camera_frustum_and_depth_overlay(flat_info) -> None:
    model = flat_info.mj_model
    data = mujoco.MjData(model)
    reset_robot_to_standing(flat_info, data, DEFAULT_ROOT_POS)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, DEPTH_CAMERA_NAME)
    waist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "waist_yaw_link")
    expected_pos = data.xpos[waist_id] + data.xmat[waist_id].reshape(3, 3) @ np.asarray(
        WAIST_CAMERA_MOUNT["pos"], dtype=np.float64
    )
    np.testing.assert_allclose(data.cam_xpos[cam_id], expected_pos, atol=1e-6)

    scene = mujoco.MjvScene(model, maxgeom=64)
    frustum_depth = 0.25
    add_camera_frustum_to_scene(
        scene, model, data, DEPTH_CAMERA_NAME, aspect=1.0, frustum_depth=frustum_depth
    )
    assert scene.ngeom == 9
    axis_geom = scene.geoms[8]
    expected_axis = np.array([math.cos(math.radians(50.0)), 0.0, -math.sin(math.radians(50.0))])
    np.testing.assert_allclose(axis_geom.mat[:, 2], expected_axis, atol=1e-4)

    # Capacity guard & unknown camera guard.
    small_scene = mujoco.MjvScene(model, maxgeom=5)
    add_camera_frustum_to_scene(small_scene, model, data, DEPTH_CAMERA_NAME)
    assert small_scene.ngeom == 0
    add_camera_frustum_to_scene(scene, model, data, "missing_camera")
    assert scene.ngeom == 9

    frame = np.full((36, 36), 0.25, dtype=np.float32)
    rgb = depth_to_overlay_rgb(frame, scale=4, velocities=(0.8, -0.2, 0.3))
    assert rgb.shape == (36 * 4 + 74, 36 * 4, 3) and rgb.dtype == np.uint8
    assert rgb[36 * 4 + 2 : -1, 1:-1].max() > 150
    np.testing.assert_allclose(data.qpos[flat_info.qpos_adr], DEFAULT_JOINT_POS, atol=1e-6)


def test_head_camera_sim2sim_scene_and_depth() -> None:
    assert get_sim2sim_config_path("waist") == DEFAULT_CONFIG_PATH
    assert get_sim2sim_config_path("head") == HEAD_CONFIG_PATH
    head_cfg = load_config(HEAD_CONFIG_PATH)
    assert head_cfg["CAMERA"]["preset"] == "head"
    assert head_cfg["CAMERA"]["name"] == str(HEAD_CAMERA_MOUNT["site_name"])
    assert head_cfg["CAMERA"]["frame_rate"] == 60
    assert head_cfg["CAMERA"]["depth_delay"] == 1

    head_info = build_sim2sim_model("flat", camera_preset="head")
    model = head_info.mj_model
    data = mujoco.MjData(model)
    reset_robot_to_standing(head_info, data, DEFAULT_ROOT_POS)

    cam_name = str(HEAD_CAMERA_MOUNT["site_name"])
    assert model.ncam == 1
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    assert cam_id >= 0

    parent_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, str(HEAD_CAMERA_MOUNT["parent_body"])
    )
    assert str(HEAD_CAMERA_MOUNT["parent_body"]) == "head_pitch_link"
    expected_pos = data.xpos[parent_id] + data.xmat[parent_id].reshape(3, 3) @ np.asarray(
        HEAD_CAMERA_MOUNT["pos"], dtype=np.float64
    )
    np.testing.assert_allclose(data.cam_xpos[cam_id], expected_pos, atol=1e-6)

    # Full-CAD group-1 visuals remain intact while excluded head/neck/torso bodies have 0 group-5 proxies.
    for excluded_name in ("head_pitch_link", "head_yaw_link", "torso_link"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, excluded_name)
        assert bid >= 0
        g1 = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == bid and model.geom_group[gid] == 1
        ]
        g5 = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == bid
            and model.geom_group[gid] == DEPTH_OCCLUDER_GEOM_GROUP
        ]
        assert len(g1) >= 1, f"Expected full-CAD visual on {excluded_name}"
        assert len(g5) == 0, f"Expected 0 depth proxies on excluded body {excluded_name}"

    cam = MujocoDepthCamera(model, cam_name)
    try:
        depth_m = cam.render_meters(data)
        depth_norm = cam.render_normalized(data)
    finally:
        cam.release()

    assert depth_m.shape == (CROP_SIZE, CROP_SIZE) and depth_m.dtype == np.float32
    assert np.isfinite(depth_m).all()
    assert float(depth_m.min()) > 0.8, f"Unexpected near self-occlusion: min={depth_m.min()}"
    # Flat-floor depth must be strictly left-right symmetric.
    assert float(np.abs(depth_norm - depth_norm[:, ::-1]).max()) < 1e-5
    # Analytical flat-floor center slant distance: (0.68 + 0.505) / sin(42.1026 deg) ~= 1.767 m.
    expected_m = 1.185 / math.sin(math.radians(float(HEAD_CAMERA_MOUNT["pitch_down_deg"])))
    assert float(depth_m[18, 18]) == pytest.approx(expected_m, abs=0.06)

    # Frustum optical axis must match factory 42.1026 deg pitch.
    scene = mujoco.MjvScene(model, maxgeom=64)
    add_camera_frustum_to_scene(scene, model, data, cam_name, aspect=1.0, frustum_depth=0.25)
    assert scene.ngeom == 9
    pitch_rad = math.radians(float(HEAD_CAMERA_MOUNT["pitch_down_deg"]))
    expected_axis = np.array([math.cos(pitch_rad), 0.0, -math.sin(pitch_rad)])
    np.testing.assert_allclose(scene.geoms[8].mat[:, 2], expected_axis, atol=1e-4)


def test_preprocess_depth_rotate180_and_masked_valid_pooling() -> None:
    # 1. Verify rotate_180 flips both vertical and horizontal axes accurately.
    yy = np.linspace(500, 2500, 360, dtype=np.float32)[:, None]
    xx = np.linspace(0, 300, 640, dtype=np.float32)[None, :]
    upright_mm = np.round(yy + xx).astype(np.uint16)
    inverted_mm = upright_mm[::-1, ::-1].copy()

    norm_upright = preprocess_depth_image(
        upright_mm, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=False
    )
    norm_from_inv = preprocess_depth_image(
        inverted_mm, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True
    )
    np.testing.assert_allclose(norm_from_inv, norm_upright, atol=1e-6)

    # 2. Masked-Valid 10x10 pooling ignores partial 0-depth edge holes without far-clip bias,
    # while falling back cleanly to far_clip (1.0) only if an entire 10x10 cell is invalid.
    raw_mm = np.full((360, 640), 1200, dtype=np.uint16)  # 1.20 m
    # Center crop is cols [140:500]; cell (10, 10) covers rows [100:110], cols [240:250].
    raw_mm[100:110, 240:245] = 0  # 50% zero holes inside cell (10, 10)
    raw_mm[200:210, 340:350] = 0  # 100% zero holes inside cell (20, 20)

    masked = preprocess_depth_image(
        raw_mm,
        encoding="16UC1",
        target_size=36,
        near_clip=0.1,
        far_clip=3.0,
        masked_valid_pooling=True,
    )
    legacy = preprocess_depth_image(
        raw_mm,
        encoding="16UC1",
        target_size=36,
        near_clip=0.1,
        far_clip=3.0,
        masked_valid_pooling=False,
    )
    expected_1p2 = (1.2 - 0.1) / 2.9
    assert float(masked[10, 10]) == pytest.approx(expected_1p2, abs=1e-5)
    assert float(masked[20, 20]) == pytest.approx(1.0, abs=1e-6)
    # Legacy fill-before-resize biases the 50%-hole cell strongly toward far_clip.
    assert float(legacy[10, 10]) > expected_1p2 + 0.15

    # 3. Optional real X2 60 Hz HW D2C capture regression check if present in workspace.
    real_npy = (
        Path(__file__).resolve().parents[2]
        / "runs"
        / "x2_head_rgbd_capture_20261229_161207_standing_60hz"
        / "depth_raw_mm.npy"
    )
    if real_npy.exists():
        real_raw = np.load(real_npy)
        real_norm = preprocess_depth_image(
            real_raw,
            encoding="16UC1",
            target_size=36,
            near_clip=0.1,
            far_clip=3.0,
            rotate_180=True,
            masked_valid_pooling=True,
        )
        assert real_norm.shape == (36, 36) and np.isfinite(real_norm).all()
        assert float(real_norm[:6].mean()) > float(real_norm[-6:].mean()) + 0.3
