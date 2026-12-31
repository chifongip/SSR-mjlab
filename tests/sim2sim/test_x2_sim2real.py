"""Comprehensive unit, parity, safety, packaging, and live ROS 2 loopback tests for deploy/x2_sim2real."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import yaml

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.robots.x2_ultra.config import (
    ACTION_CLIP as TRAIN_ACTION_CLIP,
    CANONICAL_JOINT_NAMES as TRAIN_CANONICAL_NAMES,
    DEFAULT_JOINT_POS as TRAIN_DEFAULT_POS,
    JOINT_KD as TRAIN_JOINT_KD,
    JOINT_KP as TRAIN_JOINT_KP,
    JOINT_POS_LOWER as TRAIN_POS_LOWER,
    JOINT_POS_UPPER as TRAIN_POS_UPPER,
    JOINT_SCALE as TRAIN_JOINT_SCALE,
    NUM_ACTIONS as TRAIN_NUM_ACTIONS,
    OBS_CLIP as TRAIN_OBS_CLIP,
    OBS_SCALE_ANG_VEL as TRAIN_OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD as TRAIN_OBS_SCALE_CMD,
    OBS_SCALE_DOF_POS as TRAIN_OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL as TRAIN_OBS_SCALE_DOF_VEL,
    OBS_SCALE_PREV_ACTION as TRAIN_OBS_SCALE_PREV_ACTION,
)
from ssr_mjlab.sim2sim.depth import preprocess_depth_image
from ssr_mjlab.sim2sim.policy import SsrOnnxRunner

REWARDS_PY = REPO_ROOT / "src" / "ssr_mjlab" / "tasks" / "rewards.py"
HEAD_POLICY_ONNX = REPO_ROOT / "runs" / "ssr_x2_head" / "2026-12-30_17-21-04" / "policy.onnx"
HEAD_ENV_YAML = REPO_ROOT / "runs" / "ssr_x2_head" / "2026-12-30_17-21-04" / "params" / "env.yaml"
X2_ULTRA_XML = REPO_ROOT / "assets" / "robots" / "x2_ultra" / "x2_ultra.xml"
REAL_DEPTH_NPY = (
    REPO_ROOT
    / "runs"
    / "x2_head_rgbd_capture_20261229_161207_standing_60hz"
    / "depth_raw_mm.npy"
)
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "package_x2_sim2real.py"
DEPLOY_DIR = REPO_ROOT / "deploy" / "x2_sim2real"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built_sim2real_bundle(tmp_path_factory: pytest.TempPathFactory, ssr_onnx_path: Path) -> Path:
    """Package deploy/x2_sim2real into a temp directory and build _ssr_x2_real*.so."""
    pkg_mod = _load_module("package_x2_sim2real_mod", PACKAGE_SCRIPT)
    bundle_dir = tmp_path_factory.mktemp("x2_sim2real_bundle") / "x2_ssr_sim2real"
    model_src = HEAD_POLICY_ONNX if HEAD_POLICY_ONNX.is_file() else ssr_onnx_path
    pkg_mod.package_bundle(
        model_path=model_src,
        output_dir=bundle_dir,
        include_aimdk_fallback=False,
        allow_camera_mismatch=not HEAD_POLICY_ONNX.is_file(),
    )

    env = os.environ.copy()
    env["PYTHON_EXECUTABLE"] = sys.executable
    res = subprocess.run(
        ["bash", str(bundle_dir / "build.sh")],
        cwd=str(bundle_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        pytest.fail(
            f"build.sh failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    so_files = list(bundle_dir.glob("_ssr_x2_real*.so"))
    assert len(so_files) == 1, f"Expected compiled _ssr_x2_real*.so, found {so_files}"
    return bundle_dir


@pytest.fixture(scope="module")
def sim2real_mods(built_sim2real_bundle: Path):
    """Import all standalone modules from the packaged bundle."""
    if str(built_sim2real_bundle) not in sys.path:
        sys.path.insert(0, str(built_sim2real_bundle))
    import _ssr_x2_real as native
    import flight_recorder
    import joy_controller
    import run_ssr_real
    import ssr_policy
    import x2_constants

    return SimpleNamespace(
        native=native,
        constants=x2_constants,
        joy=joy_controller,
        policy=ssr_policy,
        recorder=flight_recorder,
        runner=run_ssr_real,
        bundle_dir=built_sim2real_bundle,
    )


def test_standalone_zero_forbidden_imports_and_manifest(built_sim2real_bundle: Path) -> None:
    """Standalone deployment scripts must never import ssr_mjlab, mujoco, torch, or rclpy."""
    forbidden = re.compile(r"^\s*(import|from)\s+(ssr_mjlab|mujoco|torch|rclpy)\b", flags=re.MULTILINE)
    for py_file in DEPLOY_DIR.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert not forbidden.search(src), f"Forbidden import found in {py_file.name}"

    # Verify manifest SHA256 integrity
    manifest = json.loads((built_sim2real_bundle / "manifest.json").read_text(encoding="utf-8"))
    for rel, expected_sha in manifest["files_sha256"].items():
        fpath = built_sim2real_bundle / rel
        assert fpath.is_file(), f"Missing bundled file {rel}"
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == expected_sha
    assert (built_sim2real_bundle / "README.md").is_file()
    assert (built_sim2real_bundle / "policy.onnx").is_file()
    assert (built_sim2real_bundle / "config" / "x2_head_real.yaml").is_file()


def test_constants_exact_parity_with_ssr_training(sim2real_mods) -> None:
    """Verify 31/21 joint grouping, monotonic mapping, Table 14 gains, and SSR XML joint limits."""
    c = sim2real_mods.constants

    # 1. Anatomical group ordering: Leg(12) -> Waist(3) -> Arm(14) -> Head(2), right-first
    assert len(c.FULL_JOINT_NAMES) == 31
    assert len(set(c.FULL_JOINT_NAMES)) == 31
    assert c.FULL_JOINT_NAMES[0:12] == c.LEG_JOINT_NAMES
    assert c.FULL_JOINT_NAMES[12:15] == c.WAIST_JOINT_NAMES
    assert c.FULL_JOINT_NAMES[15:29] == c.ARM_JOINT_NAMES
    assert c.FULL_JOINT_NAMES[29:31] == c.HEAD_JOINT_NAMES
    assert c.FULL_JOINT_NAMES[0] == "right_hip_pitch_joint"
    assert c.FULL_JOINT_NAMES[6] == "left_hip_pitch_joint"
    assert c.FULL_JOINT_NAMES[12] == "waist_yaw_joint"
    assert c.FULL_JOINT_NAMES[13] == "waist_pitch_joint"
    assert c.FULL_JOINT_NAMES[15] == "right_shoulder_pitch_joint"
    assert c.FULL_JOINT_NAMES[22] == "left_shoulder_pitch_joint"

    # Strictly monotonic policy-to-full mapping (zero left/right reversal!)
    assert c.POLICY_TO_FULL_IDX == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 22, 23, 24, 25)
    assert list(c.POLICY_TO_FULL_IDX) == sorted(c.POLICY_TO_FULL_IDX)
    assert len(c.FIXED_TO_FULL_IDX) == 10
    assert set(c.POLICY_TO_FULL_IDX).union(c.FIXED_TO_FULL_IDX) == set(range(31))

    # HAL topic lists cover all 31 joints exactly once
    hal_all = (
        *c.HAL_LEG_JOINT_NAMES,
        *c.HAL_WAIST_JOINT_NAMES,
        *c.HAL_ARM_JOINT_NAMES,
        *c.HAL_HEAD_JOINT_NAMES,
    )
    assert len(hal_all) == 31 and set(hal_all) == set(c.FULL_JOINT_NAMES)

    # 2. Exact parity with ssr_mjlab.robots.x2_ultra.config
    assert c.CANONICAL_JOINT_NAMES == TRAIN_CANONICAL_NAMES
    assert c.NUM_ACTIONS == TRAIN_NUM_ACTIONS == 21
    np.testing.assert_allclose(c.DEFAULT_JOINT_POS_21, TRAIN_DEFAULT_POS, atol=1e-7)
    np.testing.assert_allclose(c.JOINT_KP_21, TRAIN_JOINT_KP, atol=1e-7)
    np.testing.assert_allclose(c.JOINT_KD_21, TRAIN_JOINT_KD, atol=1e-7)
    np.testing.assert_allclose(c.JOINT_SCALE_21, TRAIN_JOINT_SCALE, atol=1e-7)
    np.testing.assert_allclose(c.POS_LOWER_31[c.POLICY_TO_FULL_IDX_NP], TRAIN_POS_LOWER, atol=1e-7)
    np.testing.assert_allclose(c.POS_UPPER_31[c.POLICY_TO_FULL_IDX_NP], TRAIN_POS_UPPER, atol=1e-7)
    assert c.ACTION_CLIP == TRAIN_ACTION_CLIP
    assert c.OBS_CLIP == TRAIN_OBS_CLIP
    assert c.OBS_SCALE_ANG_VEL == TRAIN_OBS_SCALE_ANG_VEL
    assert c.OBS_SCALE_CMD == TRAIN_OBS_SCALE_CMD
    assert c.OBS_SCALE_DOF_POS == TRAIN_OBS_SCALE_DOF_POS
    assert c.OBS_SCALE_DOF_VEL == TRAIN_OBS_SCALE_DOF_VEL
    assert c.OBS_SCALE_PREV_ACTION == TRAIN_OBS_SCALE_PREV_ACTION
    m_eps = re.search(r"^ZERO_CMD_EPS\s*:\s*float\s*=\s*([0-9.]+)", REWARDS_PY.read_text(encoding="utf-8"), re.M)
    assert m_eps is not None
    assert c.ZERO_CMD_EPS == pytest.approx(float(m_eps.group(1)), abs=1e-7)

    # All 10 fixed joints hold 0.0 rad in HOME_KEYFRAME_31
    np.testing.assert_allclose(c.HOME_KEYFRAME_31[c.FIXED_TO_FULL_IDX_NP], 0.0, atol=1e-7)

    # 3. Verify all 31/31 joint limits directly against assets/robots/x2_ultra/x2_ultra.xml
    xml_root = ET.parse(X2_ULTRA_XML).getroot()
    xml_limits: dict[str, tuple[float, float]] = {}
    for jnt in xml_root.iter("joint"):
        name = jnt.attrib.get("name")
        if name and "range" in jnt.attrib:
            lo, hi = (float(x) for x in jnt.attrib["range"].split())
            xml_limits[name] = (lo, hi)
    for idx, name in enumerate(c.FULL_JOINT_NAMES):
        assert name in xml_limits, f"Joint {name} missing in x2_ultra.xml"
        lo, hi = xml_limits[name]
        assert c.POS_LOWER_31[idx] == pytest.approx(lo, abs=1e-7), f"Lower limit mismatch on {name}"
        assert c.POS_UPPER_31[idx] == pytest.approx(hi, abs=1e-7), f"Upper limit mismatch on {name}"
        assert lo <= float(c.HOME_KEYFRAME_31[idx]) <= hi

    # 4. Verify training env.yaml init joint_pos matches DEFAULT_JOINT_POS_21
    if HEAD_ENV_YAML.is_file():
        env_raw = yaml.unsafe_load(HEAD_ENV_YAML.read_text(encoding="utf-8"))
        init_jp = env_raw["scene"]["entities"]["robot"]["init_state"]["joint_pos"]
        for name, expected in zip(c.CANONICAL_JOINT_NAMES, c.DEFAULT_JOINT_POS_21, strict=True):
            assert float(init_jp[name]) == pytest.approx(expected, abs=1e-7)
        assert env_raw["actions"]["joint_control"]["action_clip"] == pytest.approx(c.ACTION_CLIP)
        assert env_raw["proprio_history_len"] == 5
        assert env_raw["camera_preset"] == "head"

    # 5. Gain resolver scaling + overrides + error checking
    kp, kd = c.resolve_gains(
        kp_scale=0.5, kd_scale=1.2, kp_overrides={"waist_pitch_joint": 250.0}, kd_overrides={"head_yaw_joint": 3.5}
    )
    assert kp[c.FULL_JOINT_INDEX["right_knee_joint"]] == pytest.approx(60.0)
    assert kp[c.FULL_JOINT_INDEX["waist_pitch_joint"]] == pytest.approx(250.0)
    assert kd[c.FULL_JOINT_INDEX["head_yaw_joint"]] == pytest.approx(3.5)
    with pytest.raises(ValueError):
        c.resolve_gains(kp_overrides={"nonexistent_joint": 10.0})
    with pytest.raises(ValueError):
        c.resolve_gains(kp_scale=-0.1)


def test_cpp_depth_and_10_step_onnx_parity(sim2real_mods) -> None:
    """Verify C++ depth preprocessing and 10-step recursive ONNX rollout match SsrOnnxRunner (<1e-5)."""
    native = sim2real_mods.native
    c = sim2real_mods.constants
    pol_mod = sim2real_mods.policy

    # 1. Depth preprocessing parity (real Gemini 335 capture + synthetic 32FC1 + non-divisible)
    rng = np.random.default_rng(7)
    if REAL_DEPTH_NPY.is_file():
        real_u16 = np.ascontiguousarray(np.load(REAL_DEPTH_NPY), dtype="<u2")
        ref = preprocess_depth_image(real_u16, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True)
        res = native.preprocess_depth_cpp(real_u16, 360, 640, 0, "16UC1", False, 36, 0.1, 3.0, True)
        got = np.frombuffer(res["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
        np.testing.assert_allclose(got, ref, atol=1e-5)
        assert res["top_mean_m"] > res["bottom_mean_m"]

    f32 = rng.uniform(-0.1, 3.8, size=(360, 640)).astype("<f4")
    f32[15:25, 250:260] = np.nan
    ref_f32 = preprocess_depth_image(f32, encoding="32FC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True)
    got_f32 = np.frombuffer(
        native.preprocess_depth_cpp(f32, 360, 640, 0, "32FC1", False, 36, 0.1, 3.0, True)["depth_norm_bytes"],
        dtype=np.float32,
    ).reshape(36, 36)
    np.testing.assert_allclose(got_f32, ref_f32, atol=1e-5)

    # 2. 10-step recursive ONNX rollout parity with SsrOnnxRunner
    model_path = sim2real_mods.bundle_dir / "policy.onnx"
    ref_runner = SsrOnnxRunner(model_path, action_delay=0)
    real_pol = pol_mod.SsrHeadOnnxPolicy(
        model_path,
        intra_op_threads=4,
        allow_spinning=False,
        require_head_preset=HEAD_POLICY_ONNX.is_file(),
    )
    real_pol.warmup(runs=3)
    ref_runner.reset()

    for step_idx in range(10):
        q_raw = rng.normal(size=4).astype(np.float32)
        quat = q_raw / np.linalg.norm(q_raw)
        ang_vel = rng.normal(0.0, 0.8, size=3).astype(np.float32)
        cmd = (0.5 if step_idx >= 2 else 0.0, -0.1, 0.2)
        q_31 = c.HOME_KEYFRAME_31.copy() + rng.normal(0.0, 0.1, size=31).astype(np.float32)
        dq_31 = rng.normal(0.0, 1.0, size=31).astype(np.float32)
        depth = rng.uniform(0.1, 1.0, size=(36, 36)).astype(np.float32)

        ref_q21 = ref_runner.infer_target_q(
            base_quat_wxyz=quat,
            base_ang_vel_b=ang_vel,
            cmd_vel=cmd,
            q_canon=q_31[c.POLICY_TO_FULL_IDX_NP],
            dq_canon=dq_31[c.POLICY_TO_FULL_IDX_NP],
            depth=depth,
        )
        got_q31, got_clipped, infer_ms = real_pol.step_31(quat, ang_vel, cmd, q_31, dq_31, depth)
        assert infer_ms >= 0.0
        np.testing.assert_allclose(got_q31[c.POLICY_TO_FULL_IDX_NP], ref_q21, atol=1e-5)
        np.testing.assert_allclose(got_q31[c.FIXED_TO_FULL_IDX_NP], 0.0, atol=1e-7)
        np.testing.assert_allclose(got_clipped, ref_runner.last_action, atol=1e-5)


def test_joystick_profiles_chords_signs_decay_and_timeout(sim2real_mods) -> None:
    """Verify all 5 joystick profiles, RB+A/B/Y/X chords, REP-103 signs, decay=0.95, and 0.5s timeout."""
    j = sim2real_mods.joy

    # 1. All 5 profiles instantiate and translate cleanly
    for prof in ("ps5_bluetooth_jetson", "ps5_bluetooth", "ps5", "xbox_bluetooth", "xbox"):
        tr = j.RosJoyTranslator(prof)
        res = tr.translate([0.0] * 8, [0] * 16, 1.0)
        assert res.invalid_fields == []

    # 2. ps5_bluetooth_jetson chord protection: pressing Y alone does NOT trigger; RB+Y triggers!
    ctrl = j.RosJoyController(profile="ps5_bluetooth_jetson", timeout_s=0.5)

    def _mk_poll(axes, buttons, *, has_received=True, age_s=0.01):
        sample = SimpleNamespace(stamp_sec=1, stamp_nanosec=0, axes=list(axes), buttons=list(buttons))
        return SimpleNamespace(samples=[sample], has_received=has_received, age_s=age_s, dropped_samples=0)

    neutral_ax = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    btns_zero = [0] * 15

    # Single face buttons A(0), B(1), X(2), Y(3) without RB(10) must NOT fire!
    for b_idx in (0, 1, 2, 3):
        btns = list(btns_zero)
        btns[b_idx] = 1
        assert ctrl.step(_mk_poll(neutral_ax, btns)).commands == []
        assert ctrl.step(_mk_poll(neutral_ax, btns_zero)).commands == []

    # Chords: RB(10) + A/B/Y/X (both staggered AND simultaneous in the exact same /joy packet!)
    for b_idx, expected_cmd in (
        (0, "[PASSIVE_DEFAULT]"),
        (1, "[DAMPING_DEFAULT]"),
        (3, "[JOINT_DEFAULT]"),
        (2, "[RL_DEFAULT]"),
    ):
        b_rb = list(btns_zero)
        b_rb[10] = 1
        assert ctrl.step(_mk_poll(neutral_ax, b_rb)).commands == []
        b_chord = list(b_rb)
        b_chord[b_idx] = 1
        assert ctrl.step(_mk_poll(neutral_ax, b_chord)).commands == [expected_cmd]
        assert ctrl.step(_mk_poll(neutral_ax, btns_zero)).commands == []

        # Simultaneous press in one single /joy packet (B index < RB index!) must NOT be dropped!
        assert ctrl.step(_mk_poll(neutral_ax, b_chord)).commands == [expected_cmd]
        assert ctrl.step(_mk_poll(neutral_ax, btns_zero)).commands == []

    # 3. Exact REP-103 stick velocity signs:
    #    raw LeftY=+1 (push up)   -> +vx = +0.8
    #    raw LeftX=+1 (push left) -> +vy = +0.3
    #    raw RightX=+1 (push left)-> +wz = +0.8
    tick_fwd = ctrl.step(_mk_poll([0.0, 1.0, 0.0, 0.0, 1.0, 1.0], btns_zero))
    assert tick_fwd.vel_cmd == pytest.approx((0.8, 0.0, 0.0), abs=1e-4)

    tick_left = ctrl.step(_mk_poll([1.0, 0.0, 0.0, 0.0, 1.0, 1.0], btns_zero))
    assert tick_left.vel_cmd == pytest.approx((0.0, 0.3, 0.0), abs=1e-4)

    tick_ccw = ctrl.step(_mk_poll([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], btns_zero))
    assert tick_ccw.vel_cmd == pytest.approx((0.0, 0.0, 0.8), abs=1e-4)

    # 4. Smooth decay on release (0.95x per tick, snapping to 0 when <= 0.15)
    ctrl.step(_mk_poll([0.0, 1.0, 0.0, 0.0, 1.0, 1.0], btns_zero))
    dec1 = ctrl.step(_mk_poll(neutral_ax, btns_zero))
    assert dec1.vel_cmd[0] == pytest.approx(0.8 * 0.95, abs=1e-4)
    for _ in range(40):
        last = ctrl.step(_mk_poll(neutral_ax, btns_zero))
    assert last.vel_cmd == (0.0, 0.0, 0.0)

    # 5. Bidirectional zero_cmd_eps=0.15: tiny deflection above deadzone (ly=0.12 -> 0.096 <= 0.15) stays 0!
    tiny = ctrl.step(_mk_poll([0.0, 0.12, 0.0, 0.0, 1.0, 1.0], btns_zero))
    assert tiny.vel_cmd == (0.0, 0.0, 0.0)

    # 6. Disconnect timeout (> 0.5s) immediately zeros velocity (no decay!)
    ctrl.step(_mk_poll([0.0, 1.0, 0.0, 0.0, 1.0, 1.0], btns_zero))
    stale = ctrl.step(_mk_poll(neutral_ax, btns_zero, has_received=True, age_s=0.6))
    assert stale.fresh is False
    assert stale.vel_cmd == (0.0, 0.0, 0.0)

    # 7. Keyboard fallback
    kb = j.KeyboardController()
    assert kb.feed_keys(["i"]).commands == ["[JOINT_DEFAULT]"]
    assert kb.feed_keys(["j"]).commands == ["[RL_DEFAULT]"]
    assert kb.feed_keys(["w", "w"]).vel_cmd[0] == pytest.approx(0.2, abs=1e-5)
    assert kb.feed_keys(["z"]).vel_cmd == (0.0, 0.0, 0.0)


def test_runtime_four_modes_watchdogs_safety_and_flight_recorder(sim2real_mods, tmp_path: Path) -> None:
    """Verify 4-mode FSM, all RL entry gates, depth stall zero-vel (no damp), tilt damp, and --record."""
    c = sim2real_mods.constants
    r = sim2real_mods.runner
    j = sim2real_mods.joy
    pol_mod = sim2real_mods.policy
    rec_mod = sim2real_mods.recorder

    class FakeController:
        def __init__(self) -> None:
            self.q = c.HOME_KEYFRAME_31.copy()
            self.q[0] += 0.2
            self.dq = np.zeros(31, dtype=np.float32)
            self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            self.ang_vel = np.zeros(3, dtype=np.float32)
            self.depth = np.full((36, 36), 0.5, dtype=np.float32)
            self.depth_valid = True
            self.depth_age_sec = 0.01
            self.fresh = True
            self.latched = False
            self.last_cmd_mode = "IDLE"
            self.last_damping = 0.0
            self.stepped_targets: list[np.ndarray] = []
            self.arm_count = 0

        def self_check(self, _timeout: float) -> bool:
            return self.fresh

        def get_state_freshness_report(self, _timeout: float):
            return SimpleNamespace(
                required_streams_fresh=self.fresh,
                reasons=[] if self.fresh else ["joints_stale"],
                missing_joint_names=[],
                stale_joint_names=[] if self.fresh else ["right_hip_pitch_joint"],
                imu_age_sec=0.01,
            )

        def snapshot(self) -> dict:
            return {
                "tick": 1,
                "q_bytes": self.q.astype(np.float32).tobytes(),
                "dq_bytes": self.dq.astype(np.float32).tobytes(),
                "tau_est_bytes": np.zeros(31, dtype=np.float32).tobytes(),
                "quat_bytes": self.quat.astype(np.float32).tobytes(),
                "ang_vel_bytes": self.ang_vel.astype(np.float32).tobytes(),
                "has_imu": True,
                "all_joints_received": True,
                "imu_age_sec": 0.01,
                "max_joint_age_sec": 0.01,
                "has_depth": self.depth_valid,
                "depth_valid": self.depth_valid,
                "depth_was_new": True,
                "depth_seq": 1,
                "depth_rx_count": 10,
                "depth_decode_errors": 0,
                "depth_age_sec": self.depth_age_sec,
                "depth_transport_ms": 15.0,
                "cpp_depth_ms": 0.1,
                "cpp_snapshot_ms": 0.2,
                "depth_norm_bytes": self.depth.astype(np.float32).tobytes(),
                "depth_zero_invalid_ratio": 0.05,
                "depth_valid_min_m": 0.9,
                "depth_top_mean_m": 2.4,
                "depth_bottom_mean_m": 1.1,
                "safety": {
                    "state": "DAMPING" if self.latched else "ACTIVE",
                    "fault": "COMMAND_TIMEOUT" if self.latched else "NONE",
                    "latched": self.latched,
                    "command_mode": self.last_cmd_mode,
                },
            }

        def set_passive(self) -> None:
            self.last_cmd_mode = "PASSIVE"

        def set_damping(self, d: float) -> None:
            self.last_cmd_mode = "DAMPING"
            self.last_damping = d

        def set_gains(self, _kp, _kd) -> None:
            pass

        def arm_position_control(self) -> None:
            self.arm_count += 1
            self.latched = False

        def step(self, pos) -> None:
            arr = np.asarray(pos, dtype=np.float64)
            assert np.all(arr >= c.POS_LOWER_31 - 1e-9)
            assert np.all(arr <= c.POS_UPPER_31 + 1e-9)
            self.last_cmd_mode = "POSITION"
            self.stepped_targets.append(arr)

        def shutdown(self) -> None:
            pass

    class StubInput(j.KeyboardController):
        def __init__(self) -> None:
            super().__init__()
            self.pending: list[str] = []

        def poll(self):
            keys = list(self.pending)
            self.pending.clear()
            return self.feed_keys(keys)

    cfg = r.RuntimeConfig(
        model_path=sim2real_mods.bundle_dir / "policy.onnx",
        act=True,
        joint_default_duration=0.1,  # 5 steps @ 50 Hz for fast unit test
        status_hz=0.0,
        ort_warmup_runs=2,
    )
    fake_ctrl = FakeController()
    fake_in = StubInput()
    pol = pol_mod.SsrHeadOnnxPolicy(
        cfg.model_path,
        intra_op_threads=2,
        allow_spinning=False,
        require_head_preset=HEAD_POLICY_ONNX.is_file(),
    )
    recorder = rec_mod.CircularFlightRecorder(max_steps=8)
    rt = r.SsrRealRuntime(cfg, fake_ctrl, pol, keyboard_ctrl=fake_in, recorder=recorder)
    rt.startup()
    assert rt.mode == r.ControlMode.PASSIVE_DEFAULT

    # 1. RL_DEFAULT rejected before JOINT_DEFAULT
    fake_in.pending.append("j")
    rt.step_once()
    assert rt.mode == r.ControlMode.PASSIVE_DEFAULT

    # 2. JOINT_DEFAULT ramps 5 steps linearly to HOME_KEYFRAME_31
    fake_in.pending.append("i")
    for _ in range(5):
        rt.step_once()
    assert rt.mode == r.ControlMode.JOINT_DEFAULT
    assert rt._joint_default_complete is True
    np.testing.assert_allclose(fake_ctrl.stepped_targets[-1], c.HOME_KEYFRAME_31, atol=1e-5)

    # 3. RL_DEFAULT rejected if depth stale > 0.25s
    fake_ctrl.depth_age_sec = 0.4
    fake_in.pending.append("j")
    rt.step_once()
    assert rt.mode == r.ControlMode.JOINT_DEFAULT

    # 4. RL_DEFAULT rejected if robot tilted > 0.5 rad
    fake_ctrl.depth_age_sec = 0.01
    fake_ctrl.quat = np.array([np.cos(0.35), np.sin(0.35), 0.0, 0.0], dtype=np.float32)  # 0.7 rad roll
    fake_in.pending.append("j")
    rt.step_once()
    assert rt.mode == r.ControlMode.JOINT_DEFAULT

    # 5. Upright + fresh depth -> enters RL_DEFAULT
    fake_ctrl.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    fake_in.pending.append("j")
    res = rt.step_once()
    assert rt.mode == r.ControlMode.RL_DEFAULT
    np.testing.assert_allclose(res["target_31"][c.FIXED_TO_FULL_IDX_NP], 0.0, atol=1e-6)

    # 6. Depth stall > 0.25s during RL_DEFAULT zeroes velocity WITHOUT auto-damping, then resumes!
    fake_in.pending.extend(["w", "w", "w"])  # vx = +0.3
    res_walk = rt.step_once()
    assert res_walk["cmd_vel"][0] == pytest.approx(0.3, abs=1e-5)
    assert res_walk["depth_stalled"] is False

    fake_ctrl.depth_age_sec = 0.5
    res_stall = rt.step_once()
    assert rt.mode == r.ControlMode.RL_DEFAULT  # NEVER auto-damps on depth stall!
    assert res_stall["cmd_vel"] == (0.0, 0.0, 0.0)
    assert res_stall["depth_stalled"] is True

    fake_ctrl.depth_age_sec = 0.01
    fake_in.pending.extend(["w", "w"])  # vx = +0.2
    res_rec = rt.step_once()
    assert rt.mode == r.ControlMode.RL_DEFAULT
    assert res_rec["depth_stalled"] is False
    assert res_rec["cmd_vel"][0] == pytest.approx(0.2, abs=1e-5)

    # 7. Fall tilt > 1.0 rad during RL_DEFAULT forces DAMPING_DEFAULT
    fake_ctrl.quat = np.array([np.cos(0.6), np.sin(0.6), 0.0, 0.0], dtype=np.float32)  # 1.2 rad roll
    rt.step_once()
    assert rt.mode == r.ControlMode.DAMPING_DEFAULT
    assert fake_ctrl.last_cmd_mode == "DAMPING"
    assert fake_ctrl.last_damping == pytest.approx(5.0)

    # 8. Circular flight recorder wrapped (> 8 steps) and saves cleanly
    assert recorder.total_recorded > 8
    npz_path, meta_path = recorder.save(tmp_path / "logs", metadata={"test": True})
    data = np.load(npz_path)
    assert data["q_31"].shape == (8, 31)
    assert data["clipped_action_21"].shape == (8, 21)
    assert np.all(np.diff(data["t_mono"]) >= 0.0)  # chronological order after wrap
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["wrapped"] is True and meta["steps_saved"] == 8


def test_live_ros2_full_loop_dry_run_active_watchdog_and_shutdown(
    sim2real_mods, tmp_path: Path
) -> None:
    """Live ROS 2 Humble closed-loop test: --dry-run (0 cmds), active 4-mode, C++ 2-stage watchdog, shutdown."""
    rclpy = pytest.importorskip("rclpy")
    aimdk_msg = pytest.importorskip("aimdk_msgs.msg")
    from builtin_interfaces.msg import Time as RosTime
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, Imu, Joy

    c = sim2real_mods.constants
    native = sim2real_mods.native
    r = sim2real_mods.runner
    j = sim2real_mods.joy
    pol_mod = sim2real_mods.policy

    ns = f"/ssr_x2_real_test_{uuid4().hex[:8]}"
    topics = {
        "leg_state": f"{ns}/aima/hal/joint/leg/state",
        "waist_state": f"{ns}/aima/hal/joint/waist/state",
        "arm_state": f"{ns}/aima/hal/joint/arm/state",
        "head_state": f"{ns}/aima/hal/joint/head/state",
        "leg_cmd": f"{ns}/aima/hal/joint/leg/command",
        "waist_cmd": f"{ns}/aima/hal/joint/waist/command",
        "arm_cmd": f"{ns}/aima/hal/joint/arm/command",
        "head_cmd": f"{ns}/aima/hal/joint/head/command",
        "imu": f"{ns}/aima/hal/imu/torso/state",
        "depth": f"{ns}/aima/hal/sensor/rgbd_head_front/depth_image",
        "joy": f"{ns}/joy",
    }

    # Upside-down 640x360 16UC1 depth gradient -> upright after rotate_180=True (top far, bottom near)
    grad = np.linspace(1100, 2700, 360, dtype=np.float32)[:, None]
    depth_bytes = np.broadcast_to(grad, (360, 640)).astype("<u2").copy().tobytes()

    ctx = Context()
    rclpy.init(context=ctx)
    node = Node("ssr_x2_real_harness", context=ctx)
    executor = SingleThreadedExecutor(context=ctx)
    executor.add_node(node)

    hal_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    depth_qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )
    cmd_sub_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        durability=DurabilityPolicy.VOLATILE,
    )

    pub_leg = node.create_publisher(aimdk_msg.JointStateArray, topics["leg_state"], hal_qos)
    pub_waist = node.create_publisher(aimdk_msg.JointStateArray, topics["waist_state"], hal_qos)
    pub_arm = node.create_publisher(aimdk_msg.JointStateArray, topics["arm_state"], hal_qos)
    pub_head = node.create_publisher(aimdk_msg.JointStateArray, topics["head_state"], hal_qos)
    pub_imu = node.create_publisher(Imu, topics["imu"], hal_qos)
    pub_depth = node.create_publisher(Image, topics["depth"], depth_qos)
    pub_joy = node.create_publisher(Joy, topics["joy"], depth_qos)

    cmd_lock = threading.Lock()
    cmd_log: dict[str, list[dict[str, tuple[float, float, float]]]] = {
        "leg": [],
        "waist": [],
        "arm": [],
        "head": [],
    }
    cmd_wire_names: dict[str, list[str]] = {}

    def _on_cmd(group: str, msg) -> None:
        entry = {
            str(jc.name): (float(jc.position), float(jc.stiffness), float(jc.damping))
            for jc in msg.joints
        }
        names = [str(jc.name) for jc in msg.joints]
        with cmd_lock:
            cmd_log[group].append(entry)
            cmd_wire_names[group] = names

    sub_leg = node.create_subscription(
        aimdk_msg.JointCommandArray, topics["leg_cmd"], lambda m: _on_cmd("leg", m), cmd_sub_qos
    )
    sub_waist = node.create_subscription(
        aimdk_msg.JointCommandArray, topics["waist_cmd"], lambda m: _on_cmd("waist", m), cmd_sub_qos
    )
    sub_arm = node.create_subscription(
        aimdk_msg.JointCommandArray, topics["arm_cmd"], lambda m: _on_cmd("arm", m), cmd_sub_qos
    )
    sub_head = node.create_subscription(
        aimdk_msg.JointCommandArray, topics["head_cmd"], lambda m: _on_cmd("head", m), cmd_sub_qos
    )
    del sub_leg, sub_waist, sub_arm, sub_head

    def _make_js(names: tuple[str, ...]):
        msg = aimdk_msg.JointStateArray()
        joints = []
        for nm in names:
            js = aimdk_msg.JointState()
            js.name = nm
            js.position = float(c.DEFAULT_JOINT_POS_BY_NAME[nm]) + (0.05 if nm == "right_knee_joint" else 0.0)
            js.velocity = 0.0
            js.effort = 0.0
            js.error_code = 0
            joints.append(js)
        msg.joints = joints
        return msg

    # Publish states in AimDK HAL native (left-first) order to prove C++ maps by name!
    leg_msg = _make_js(c.HAL_LEG_JOINT_NAMES)
    waist_msg = _make_js(c.HAL_WAIST_JOINT_NAMES)
    arm_msg = _make_js(c.HAL_ARM_JOINT_NAMES)
    head_msg = _make_js(c.HAL_HEAD_JOINT_NAMES)

    imu_msg = Imu()
    imu_msg.orientation.w = 1.0
    imu_msg.orientation.x = 0.0
    imu_msg.orientation.y = 0.0
    imu_msg.orientation.z = 0.0

    img_msg = Image()
    img_msg.height = 360
    img_msg.width = 640
    img_msg.encoding = "16UC1"
    img_msg.is_bigendian = 0
    img_msg.step = 1280
    img_msg.data = depth_bytes

    stop_evt = threading.Event()
    joy_state_lock = threading.Lock()
    joy_axes = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    joy_buttons = [0] * 15

    def _send_joy(axes, buttons) -> None:
        with joy_state_lock:
            joy_axes[:] = axes
            joy_buttons[:] = buttons
        m = Joy()
        m.axes = list(axes)
        m.buttons = list(buttons)
        pub_joy.publish(m)

    def _harness_loop() -> None:
        tick = 0
        while not stop_evt.is_set():
            now = time.time()
            t = RosTime()
            t.sec = int(now)
            t.nanosec = int((now - t.sec) * 1e9)

            pub_leg.publish(leg_msg)
            pub_waist.publish(waist_msg)
            pub_arm.publish(arm_msg)
            pub_head.publish(head_msg)
            pub_imu.publish(imu_msg)
            if tick % 2 == 0:
                img_msg.header.stamp = t
                pub_depth.publish(img_msg)
            if tick % 2 == 0:
                jm = Joy()
                jm.header.stamp = t
                with joy_state_lock:
                    jm.axes = list(joy_axes)
                    jm.buttons = list(joy_buttons)
                pub_joy.publish(jm)
            tick += 1
            time.sleep(0.008)

    def _spin_loop() -> None:
        while not stop_evt.is_set() and ctx.ok():
            executor.spin_once(timeout_sec=0.005)

    t_harness = threading.Thread(target=_harness_loop, daemon=True)
    t_spin = threading.Thread(target=_spin_loop, daemon=True)
    t_harness.start()
    t_spin.start()

    try:
        # ------------------------------------------------------------------
        # Sub-case A: Isolated PYTHONPATH="" subprocess --dry-run (0 commands!)
        # ------------------------------------------------------------------
        dry_cfg_path = tmp_path / "dry_test.yaml"
        dry_yaml = yaml.safe_load(
            (sim2real_mods.bundle_dir / "config" / "x2_head_real.yaml").read_text(encoding="utf-8")
        )
        dry_yaml["ros"]["topics"] = {
            "leg_state_topic": topics["leg_state"],
            "waist_state_topic": topics["waist_state"],
            "arm_state_topic": topics["arm_state"],
            "head_state_topic": topics["head_state"],
            "leg_command_topic": topics["leg_cmd"],
            "waist_command_topic": topics["waist_cmd"],
            "arm_command_topic": topics["arm_cmd"],
            "head_command_topic": topics["head_cmd"],
            "imu_topic": topics["imu"],
            "depth_topic": topics["depth"],
            "joy_topic": topics["joy"],
        }
        dry_yaml["timing"]["startup_state_timeout"] = 5.0
        dry_yaml["timing"]["status_hz"] = 0.0
        dry_cfg_path.write_text(yaml.safe_dump(dry_yaml), encoding="utf-8")

        sub_env = os.environ.copy()
        sub_env["PYTHONPATH"] = ""
        res_dry = subprocess.run(
            [
                sys.executable,
                "run_ssr_real.py",
                "--config",
                str(dry_cfg_path),
                "--dry-run",
                "--max-ticks",
                "15",
            ],
            cwd=str(sim2real_mods.bundle_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_dry.returncode == 0, f"dry-run failed:\n{res_dry.stdout}\n{res_dry.stderr}"
        with cmd_lock:
            assert all(len(v) == 0 for v in cmd_log.values()), f"dry-run published commands: {cmd_log}"

        # ------------------------------------------------------------------
        # Sub-case B: Active act=True full 4-mode + C++ 2-stage watchdog + shutdown
        # ------------------------------------------------------------------
        cfg = r.load_yaml_config(dry_cfg_path)
        cfg.act = True
        cfg.publish_dt = 0.01  # 100 Hz for snappy test assertions
        cfg.joint_default_duration = 0.1  # 5 steps
        cfg.ort_warmup_runs = 2
        kp_31, kd_31 = c.resolve_gains()
        cpp_ctrl = r.build_cpp_controller(cfg, kp_31, kd_31)
        policy = pol_mod.SsrHeadOnnxPolicy(
            cfg.model_path,
            intra_op_threads=2,
            allow_spinning=False,
            require_head_preset=HEAD_POLICY_ONNX.is_file(),
        )
        joy_ctrl = j.RosJoyController(profile="ps5_bluetooth_jetson", timeout_s=0.5)
        rt = r.SsrRealRuntime(cfg, cpp_ctrl, policy, joy_ctrl=joy_ctrl)

        try:
            rt.startup()
            # 1. PASSIVE_DEFAULT publishes Kp=0, Kd=0 across all 4 command topics
            rt.step_once()
            time.sleep(0.08)
            with cmd_lock:
                for grp in ("leg", "waist", "arm", "head"):
                    assert len(cmd_log[grp]) > 0, f"No {grp} command received in PASSIVE"
                    latest = cmd_log[grp][-1]
                    for _jn, (_pos, kp_v, kd_v) in latest.items():
                        assert kp_v == pytest.approx(0.0) and kd_v == pytest.approx(0.0)
                # Confirm HAL per-topic wire ordering preserved
                assert tuple(cmd_wire_names["leg"]) == c.HAL_LEG_JOINT_NAMES
                assert tuple(cmd_wire_names["arm"]) == c.HAL_ARM_JOINT_NAMES

            # 2. Send RB+Y via live /joy -> JOINT_DEFAULT ramps to HOME_KEYFRAME with unified gains
            b_rb = [0] * 15
            b_rb[10] = 1
            _send_joy(joy_axes, b_rb)
            time.sleep(0.03)
            rt.step_once()
            b_rby = list(b_rb)
            b_rby[3] = 1
            _send_joy(joy_axes, b_rby)
            time.sleep(0.03)
            for _ in range(6):
                rt.step_once()
                time.sleep(0.015)
            _send_joy(joy_axes, [0] * 15)
            assert rt.mode == r.ControlMode.JOINT_DEFAULT
            assert rt._joint_default_complete is True

            time.sleep(0.04)
            with cmd_lock:
                leg_latest = cmd_log["leg"][-1]
                waist_latest = cmd_log["waist"][-1]
                head_latest = cmd_log["head"][-1]
                assert leg_latest["right_knee_joint"] == pytest.approx((0.30, 120.0, 4.0), abs=1e-3)
                assert waist_latest["waist_pitch_joint"] == pytest.approx((0.0, 200.0, 2.0), abs=1e-3)
                assert head_latest["head_yaw_joint"] == pytest.approx((0.0, 20.0, 2.0), abs=1e-3)

            # 3. Send RB+X via live /joy -> RL_DEFAULT runs live head-camera ONNX policy!
            _send_joy(joy_axes, b_rb)
            time.sleep(0.03)
            rt.step_once()
            b_rbx = list(b_rb)
            b_rbx[2] = 1
            _send_joy(joy_axes, b_rbx)
            time.sleep(0.03)
            rt.step_once()
            _send_joy(joy_axes, [0] * 15)
            assert rt.mode == r.ControlMode.RL_DEFAULT
            rt.step_once()
            time.sleep(0.04)
            with cmd_lock:
                arm_latest = cmd_log["arm"][-1]
                head_latest = cmd_log["head"][-1]
                assert arm_latest["right_wrist_yaw_joint"] == pytest.approx((0.0, 20.0, 2.0), abs=1e-4)
                assert head_latest["head_pitch_joint"] == pytest.approx((0.0, 20.0, 2.0), abs=1e-4)

            # 4. C++ 2-stage watchdog: stop calling step() -> >0.1s HOLD -> >0.5s DAMPING latched!
            time.sleep(0.18)
            st_hold = cpp_ctrl.get_safety_status()
            assert st_hold.state == "HOLD" and st_hold.fault == "COMMAND_TIMEOUT" and not st_hold.latched
            with cmd_lock:
                # HOLD keeps active PD gains and publishes last measured q (right_knee = 0.35)!
                rk_pos, rk_kp, rk_kd = cmd_log["leg"][-1]["right_knee_joint"]
                assert rk_pos == pytest.approx(0.35, abs=1e-3)
                assert rk_kp == pytest.approx(120.0) and rk_kd == pytest.approx(4.0)

            time.sleep(0.42)
            st_damp = cpp_ctrl.get_safety_status()
            assert st_damp.state == "DAMPING" and st_damp.fault == "COMMAND_TIMEOUT" and st_damp.latched
            with cmd_lock:
                rk_pos, rk_kp, rk_kd = cmd_log["leg"][-1]["right_knee_joint"]
                assert rk_kp == pytest.approx(0.0) and rk_kd == pytest.approx(5.0)

            # step() must reject while latched
            with pytest.raises(RuntimeError):
                cpp_ctrl.step(c.HOME_KEYFRAME_31.tolist())

            # Python runtime syncs cleanly to DAMPING_DEFAULT on latched watchdog
            rt.step_once()
            assert rt.mode == r.ControlMode.DAMPING_DEFAULT

            # Operator can switch to PASSIVE_DEFAULT (RB+A) even while watchdog is latched!
            b_rba = [0] * 15
            b_rba[10] = 1
            b_rba[0] = 1
            _send_joy(joy_axes, b_rba)  # simultaneous RB+A in one packet!
            time.sleep(0.03)
            rt.step_once()
            _send_joy(joy_axes, [0] * 15)
            assert rt.mode == r.ControlMode.PASSIVE_DEFAULT
            time.sleep(0.04)
            with cmd_lock:
                _, p_kp, p_kd = cmd_log["leg"][-1]["right_knee_joint"]
                assert p_kp == pytest.approx(0.0) and p_kd == pytest.approx(0.0)
            # Watchdog latch still guards raw step() until RB+Y re-arms position control!
            with pytest.raises(RuntimeError):
                cpp_ctrl.step(c.HOME_KEYFRAME_31.tolist())

            # Operator recovers cleanly with RB+Y on a single tick (not clobbered by stale snap!)
            b_rby_sim = [0] * 15
            b_rby_sim[10] = 1
            b_rby_sim[3] = 1
            _send_joy(joy_axes, b_rby_sim)
            time.sleep(0.03)
            rt.step_once()
            _send_joy(joy_axes, [0] * 15)
            assert rt.mode == r.ControlMode.JOINT_DEFAULT
            assert not cpp_ctrl.get_safety_status().latched
            assert cpp_ctrl.get_safety_status().state == "ACTIVE"

            # 5. shutdown() actively emits Kd=5.0 damping commands before exit
            with cmd_lock:
                for grp in cmd_log:
                    cmd_log[grp].clear()
            cpp_ctrl.shutdown()
            time.sleep(0.05)
            with cmd_lock:
                for grp in ("leg", "waist", "arm", "head"):
                    assert len(cmd_log[grp]) > 0, f"No shutdown damping received for {grp}"
                    for _jn, (_pos, kp_v, kd_v) in cmd_log[grp][-1].items():
                        assert kp_v == pytest.approx(0.0) and kd_v == pytest.approx(5.0)
        finally:
            cpp_ctrl.shutdown()

        # 6. Immediate publish inside step() eliminates publish_dt wait latency:
        # verify with a dedicated 1 Hz keepalive controller (after cpp_ctrl shutdown) that once
        # DDS discovery is matched, step() publishes the new target in < 50 ms instead of 1000 ms!
        cfg_imm = r.load_yaml_config(dry_cfg_path)
        assert cfg_imm.publish_dt == pytest.approx(0.002)
        cfg_imm.act = True
        cfg_imm.node_name = "ssr_x2_real_imm_test"
        cfg_imm.publish_dt = 1.0  # 1 Hz keepalive; immediate publish must beat this by >20x
        cfg_imm.command_timeout = 2.0
        cfg_imm.command_damping_timeout = 4.0
        imm_ctrl = r.build_cpp_controller(cfg_imm, kp_31, kd_31)
        try:
            imm_ctrl.arm_position_control()
            # Complete FastDDS pub/sub discovery first
            with cmd_lock:
                for grp in cmd_log:
                    cmd_log[grp].clear()
            deadline_disc = time.monotonic() + 2.0
            while time.monotonic() < deadline_disc:
                imm_ctrl.step(c.HOME_KEYFRAME_31.tolist())
                with cmd_lock:
                    if cmd_log["leg"]:
                        break
                time.sleep(0.02)
            assert cmd_log["leg"], "DDS discovery for immediate-publish test timed out"

            # Now clear logs and issue one distinctive target; must arrive immediately (<50 ms)
            with cmd_lock:
                for grp in cmd_log:
                    cmd_log[grp].clear()
            target_imm = c.HOME_KEYFRAME_31.copy()
            target_imm[3] = 0.42  # distinctive right_knee target
            t0_imm = time.monotonic()
            imm_ctrl.step(target_imm.tolist())
            received_dt = None
            while time.monotonic() - t0_imm < 0.25:
                with cmd_lock:
                    if (
                        cmd_log["leg"]
                        and abs(cmd_log["leg"][-1]["right_knee_joint"][0] - 0.42) < 1e-4
                    ):
                        received_dt = time.monotonic() - t0_imm
                        break
                time.sleep(0.002)
            assert received_dt is not None, "Immediate publish inside step() did not arrive"
            assert received_dt < 0.05, f"Immediate publish took {received_dt*1000:.1f} ms (>= 50 ms)"
        finally:
            imm_ctrl.shutdown()
    finally:
        stop_evt.set()
        t_harness.join(timeout=2.0)
        t_spin.join(timeout=2.0)
        executor.remove_node(node)
        node.destroy_node()
        rclpy.shutdown(context=ctx)


def test_verify_sim2real_gate_smoke(ssr_onnx_path: Path) -> None:
    """Smoke-test scripts/verify_sim2real_gate.py Jacobian, 31-DoF closed-loop, and report formatting."""
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "verify_sim2real_gate.py"
    spec = importlib.util.spec_from_file_location("verify_sim2real_gate", script_path)
    assert spec is not None and spec.loader is not None
    gate_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate_mod
    spec.loader.exec_module(gate_mod)

    # Pure high-frequency sine wave at 13.3 Hz must register high HF power ratio
    t = np.arange(125, dtype=np.float64) * 0.02
    assert gate_mod._hf_power_ratio(np.sin(2.0 * np.pi * 13.3 * t)) > 0.90
    assert gate_mod._hf_power_ratio(np.sin(2.0 * np.pi * 1.5 * t)) < 0.05

    report = gate_mod.evaluate_policy_gate(
        ssr_onnx_path,
        camera_preset="waist",
        delays_ms=(0, 20),
        duration_s=0.4,
        seed=7,
    )
    assert "gate1_jacobian" in report and "gate2_closed_loop_31dof" in report
    assert "sigma_max_dq" in report["gate1_jacobian"]
    assert set(report["gate2_closed_loop_31dof"]["standing"]) == {"0ms", "20ms"}
    assert set(report["gate2_closed_loop_31dof"]["walking"]) == {"forward", "lateral", "yaw"}
    txt = gate_mod.format_report(report)
    assert "Gate 1 - Jacobian" in txt and "Gate 2 - 31-DoF Closed-Loop" in txt
