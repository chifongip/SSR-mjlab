"""Build, mathematical parity, safety, and live ROS 2 loopback tests for Orin NX stress test."""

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
from uuid import uuid4

import numpy as np
import pytest

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.robots.x2_ultra.config import CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS, NUM_ACTIONS
from ssr_mjlab.sim2sim.depth import preprocess_depth_image
from ssr_mjlab.sim2sim.policy import SsrOnnxRunner

HEAD_POLICY_ONNX = REPO_ROOT / "runs" / "ssr_x2_head" / "2026-12-30_17-21-04" / "policy.onnx"
REAL_DEPTH_NPY = (
    REPO_ROOT
    / "runs"
    / "x2_head_rgbd_capture_20261229_161207_standing_60hz"
    / "depth_raw_mm.npy"
)
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "package_orin_stress_test.py"
TEMPLATE_DIR = REPO_ROOT / "deploy" / "orin_stress_test"


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built_bundle_dir(tmp_path_factory: pytest.TempPathFactory, ssr_onnx_path: Path) -> Path:
    """Package the Orin NX bundle into a temp directory and compile _ssr_ros2_bridge.so."""
    pkg_mod = _load_module_from_path("package_orin_stress_test_mod", PACKAGE_SCRIPT)
    bundle_dir = tmp_path_factory.mktemp("orin_bundle") / "orin_head_policy_stress_test"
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
    so_files = list(bundle_dir.glob("_ssr_ros2_bridge*.so"))
    assert len(so_files) == 1, f"Expected compiled _ssr_ros2_bridge*.so, found {so_files}"
    return bundle_dir


@pytest.fixture(scope="module")
def bridge_module(built_bundle_dir: Path):
    if str(built_bundle_dir) not in sys.path:
        sys.path.insert(0, str(built_bundle_dir))
    import _ssr_ros2_bridge as mod

    return mod


@pytest.fixture(scope="module")
def stress_module(built_bundle_dir: Path):
    return _load_module_from_path(
        "stress_test_head_policy_mod", built_bundle_dir / "stress_test_head_policy.py"
    )


def test_read_only_static_safety() -> None:
    """Neither C++ bridge nor Python runner may ever call create_publisher or import rclpy."""
    cpp_src = (TEMPLATE_DIR / "cpp_bridge" / "ssr_ros2_bridge.cpp").read_text(encoding="utf-8")
    py_src = (TEMPLATE_DIR / "stress_test_head_policy.py").read_text(encoding="utf-8")

    # Strip single-line comments before checking for publisher creation
    cpp_code = "\n".join(line.split("//")[0] for line in cpp_src.splitlines())
    py_code = "\n".join(line.split("#")[0] for line in py_src.splitlines())

    assert "create_publisher" not in cpp_code
    assert "create_publisher" not in py_code
    assert not re.search(r"^\s*(import|from)\s+rclpy\b", py_src, flags=re.MULTILINE)


def test_package_bundle_manifest_and_sha256(built_bundle_dir: Path) -> None:
    manifest_path = built_bundle_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected_sha in manifest["files_sha256"].items():
        fpath = built_bundle_dir / rel
        assert fpath.is_file(), f"Missing bundled file {rel}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA256 mismatch for {rel}"
    assert (built_bundle_dir / "README.md").is_file()
    assert (built_bundle_dir / "policy.onnx").is_file()
    assert not (built_bundle_dir / "third_party").exists()


def test_cpp_and_python_depth_preprocess_parity(bridge_module, stress_module) -> None:
    """Verify C++ and Python fast depth preprocessors match ssr_mjlab.sim2sim.depth."""
    assert bridge_module.READ_ONLY is True
    assert tuple(bridge_module.CANONICAL_JOINT_NAMES) == CANONICAL_JOINT_NAMES

    # 1. Real captured upside-down 640x360 Gemini 335 frame (if present) + synthetic 640x360
    if REAL_DEPTH_NPY.is_file():
        real_u16 = np.ascontiguousarray(np.load(REAL_DEPTH_NPY), dtype="<u2")
        assert real_u16.shape == (360, 640)
        for rot in (True, False):
            ref = preprocess_depth_image(
                real_u16, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=rot
            )
            cpp_res = bridge_module.preprocess_depth_cpp(
                real_u16, 360, 640, 0, "16UC1", False, 36, 0.1, 3.0, rot
            )
            cpp_arr = np.frombuffer(cpp_res["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
            py_arr, py_stats = stress_module.preprocess_depth_python_fast(
                real_u16.tobytes(),
                height=360,
                width=640,
                encoding="16UC1",
                target_size=36,
                near_clip=0.1,
                far_clip=3.0,
                rotate_180=rot,
            )
            np.testing.assert_allclose(cpp_arr, ref, atol=1e-5)
            np.testing.assert_allclose(py_arr, ref, atol=1e-5)
            if rot:
                assert cpp_res["top_mean_m"] > cpp_res["bottom_mean_m"]
                assert py_stats["top_mean_m"] > py_stats["bottom_mean_m"]

    # 2. All-zero invalid image -> normalized 1.0 everywhere, zero_invalid_ratio == 1.0
    zeros = np.zeros((360, 640), dtype="<u2")
    cpp_z = bridge_module.preprocess_depth_cpp(zeros, 360, 640, 0, "16UC1", False, 36, 0.1, 3.0, True)
    z_arr = np.frombuffer(cpp_z["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
    np.testing.assert_allclose(z_arr, 1.0, atol=1e-6)
    assert cpp_z["zero_invalid_ratio"] == pytest.approx(1.0)

    # 3. 32FC1 with NaN, Inf, negative, near/far clipping
    rng = np.random.default_rng(123)
    f32 = rng.uniform(-0.2, 4.0, size=(360, 640)).astype("<f4")
    f32[10:20, 200:220] = np.nan
    f32[40:50, 300:310] = np.inf
    ref_f32 = preprocess_depth_image(
        f32, encoding="32FC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True
    )
    cpp_f32_res = bridge_module.preprocess_depth_cpp(
        f32, 360, 640, 0, "32FC1", False, 36, 0.1, 3.0, True
    )
    cpp_f32 = np.frombuffer(cpp_f32_res["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
    py_f32, _ = stress_module.preprocess_depth_python_fast(
        f32.tobytes(), height=360, width=640, encoding="32FC1", target_size=36, rotate_180=True
    )
    np.testing.assert_allclose(cpp_f32, ref_f32, atol=1e-5)
    np.testing.assert_allclose(py_f32, ref_f32, atol=1e-5)

    # 4. Big-endian 16UC1 with padded row step + odd width (641x360) + rotate_180=True
    odd_u16 = rng.integers(0, 4000, size=(360, 641), dtype=np.uint16)
    ref_odd = preprocess_depth_image(
        odd_u16, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True
    )
    be_bytes = odd_u16.astype(">u2").view(np.uint8).reshape(360, 641 * 2)
    padded = np.zeros((360, 641 * 2 + 16), dtype=np.uint8)
    padded[:, : 641 * 2] = be_bytes
    cpp_odd_res = bridge_module.preprocess_depth_cpp(
        padded, 360, 641, padded.shape[1], "16UC1", True, 36, 0.1, 3.0, True
    )
    cpp_odd = np.frombuffer(cpp_odd_res["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
    np.testing.assert_allclose(cpp_odd, ref_odd, atol=1e-5)

    # 5. Non-divisible resolution (424x240 -> 240x240 -> 36x36) matches PIL BOX pooling
    nd_u16 = rng.integers(0, 3500, size=(240, 424), dtype="<u2")
    ref_nd = preprocess_depth_image(
        nd_u16, encoding="16UC1", target_size=36, near_clip=0.1, far_clip=3.0, rotate_180=True
    )
    cpp_nd_res = bridge_module.preprocess_depth_cpp(
        nd_u16, 240, 424, 0, "16UC1", False, 36, 0.1, 3.0, True
    )
    cpp_nd = np.frombuffer(cpp_nd_res["depth_norm_bytes"], dtype=np.float32).reshape(36, 36)
    np.testing.assert_allclose(cpp_nd, ref_nd, atol=1e-4)


def test_proprio_and_quat_parity_with_ssr_policy(built_bundle_dir: Path, stress_module) -> None:
    """Verify standalone build_proprio and quat_rotate_inverse match SsrOnnxRunner."""
    runner = SsrOnnxRunner(built_bundle_dir / "policy.onnx")
    rng = np.random.default_rng(99)
    q_raw = rng.normal(size=4).astype(np.float32)
    quat_wxyz = q_raw / np.linalg.norm(q_raw)
    ang_vel = rng.normal(0.0, 1.5, size=3).astype(np.float32)
    cmd_vel = (0.75, -0.2, 0.4)
    q_canon = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32) + rng.normal(
        0.0, 0.2, size=NUM_ACTIONS
    ).astype(np.float32)
    dq_canon = rng.normal(0.0, 2.0, size=NUM_ACTIONS).astype(np.float32)
    last_act = rng.normal(0.0, 1.0, size=NUM_ACTIONS).astype(np.float32)
    runner.last_action[:] = last_act

    ref_proprio = runner.build_proprio(quat_wxyz, ang_vel, cmd_vel, q_canon, dq_canon)
    got_proprio = stress_module.build_proprio(
        quat_wxyz, ang_vel, cmd_vel, q_canon, dq_canon, last_act
    )
    np.testing.assert_allclose(got_proprio, ref_proprio, atol=1e-6)


def test_verdict_evaluator_pass_warn_fail(stress_module) -> None:
    thresholds = stress_module.VerdictThresholds()
    good_parity = {"passed": True, "all_finite": True, "action_max_abs_diff": 0.0, "gru_max_abs_diff": 0.0}
    base_soak = {
        "non_finite_count": 0,
        "depth_decode_errors": 0,
        "compute_ms": {"p99": 8.5, "max": 11.2},
        "compute_overrun_count": 0,
        "compute_overrun_rate": 0.0,
        "dt_overrun_rate": 0.0,
        "sensor_health": {
            "depth_rx_fps": 59.8,
            "max_consecutive_stale_ticks": 1,
            "upright_orientation_ok": True,
        },
    }

    # Strict PASS
    v_pass = stress_module.evaluate_verdict(base_soak, good_parity, thresholds)
    assert v_pass["verdict"] == "PASS"

    # WARN when p99 > 12 ms but <= 16 ms
    tight_soak = json.loads(json.dumps(base_soak))
    tight_soak["compute_ms"]["p99"] = 13.5
    v_warn = stress_module.evaluate_verdict(tight_soak, good_parity, thresholds)
    assert v_warn["verdict"] == "WARN" and len(v_warn["warnings"]) == 1

    # WARN when upright orientation looks inverted
    inv_soak = json.loads(json.dumps(base_soak))
    inv_soak["sensor_health"]["upright_orientation_ok"] = False
    v_inv = stress_module.evaluate_verdict(inv_soak, good_parity, thresholds)
    assert v_inv["verdict"] == "WARN"

    # FAIL when compute p99 > 16 ms
    fail_soak = json.loads(json.dumps(base_soak))
    fail_soak["compute_ms"]["p99"] = 17.5
    v_fail = stress_module.evaluate_verdict(fail_soak, good_parity, thresholds)
    assert v_fail["verdict"] == "FAIL"

    # FAIL when parity fails
    bad_parity = {"passed": False, "all_finite": True, "action_max_abs_diff": 0.1, "gru_max_abs_diff": 0.0}
    assert stress_module.evaluate_verdict(base_soak, bad_parity, thresholds)["verdict"] == "FAIL"

    # FAIL when depth stream stalls
    stall_soak = json.loads(json.dumps(base_soak))
    stall_soak["sensor_health"]["depth_rx_fps"] = 5.0
    assert stress_module.evaluate_verdict(stall_soak, good_parity, thresholds)["verdict"] == "FAIL"


def test_live_ros2_cpp_pybind_stress_test_end_to_end(built_bundle_dir: Path, tmp_path: Path) -> None:
    """Live ROS 2 Humble multi-topic loopback: publisher -> C++ rclcpp pybind -> Python 50 Hz ORT."""
    rclpy = pytest.importorskip("rclpy")
    aimdk_msg = pytest.importorskip("aimdk_msgs.msg")
    from builtin_interfaces.msg import Time as RosTime
    from rclpy.context import Context
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, Imu

    ns = f"/ssr_orin_test_{uuid4().hex[:8]}"
    topics = {
        "depth": f"{ns}/aima/hal/sensor/rgbd_head_front/depth_image",
        "imu": f"{ns}/aima/hal/imu/torso/state",
        "leg": f"{ns}/aima/hal/joint/leg/state",
        "waist": f"{ns}/aima/hal/joint/waist/state",
        "arm": f"{ns}/aima/hal/joint/arm/state",
        "head": f"{ns}/aima/hal/joint/head/state",
    }

    # Prepare realistic upside-down 640x360 16UC1 depth payload (real capture if available)
    if REAL_DEPTH_NPY.is_file():
        depth_u16 = np.ascontiguousarray(np.load(REAL_DEPTH_NPY), dtype="<u2")
    else:
        # Synthetic upright-after-rot180 gradient: raw bottom rows far (2800 mm), raw top rows near (1200 mm)
        grad = np.linspace(1200, 2800, 360, dtype=np.float32)[:, None]
        depth_u16 = np.broadcast_to(grad, (360, 640)).astype("<u2").copy()
    depth_bytes = depth_u16.tobytes()

    ctx = Context()
    rclpy.init(context=ctx)
    node = Node("ssr_orin_loopback_pub", context=ctx)

    # Match real robot QoS from orin_env_report.txt:
    # - orbbec_camera: RELIABLE / VOLATILE
    # - hal_ethercat & soc0_hal_imu: BEST_EFFORT / TRANSIENT_LOCAL
    depth_qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )
    hal_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    pub_depth = node.create_publisher(Image, topics["depth"], depth_qos)
    pub_imu = node.create_publisher(Imu, topics["imu"], hal_qos)
    pub_leg = node.create_publisher(aimdk_msg.JointStateArray, topics["leg"], hal_qos)
    pub_waist = node.create_publisher(aimdk_msg.JointStateArray, topics["waist"], hal_qos)
    pub_arm = node.create_publisher(aimdk_msg.JointStateArray, topics["arm"], hal_qos)
    pub_head = node.create_publisher(aimdk_msg.JointStateArray, topics["head"], hal_qos)

    stop_evt = threading.Event()

    def _now_stamp() -> RosTime:
        now = time.time()
        sec = int(now)
        nsec = int((now - sec) * 1e9)
        t = RosTime()
        t.sec = sec
        t.nanosec = nsec
        return t

    def _make_js_array(names_vals: list[tuple[str, float, float]]):
        msg = aimdk_msg.JointStateArray()
        joints = []
        for nm, pos, vel in names_vals:
            js = aimdk_msg.JointState()
            js.name = nm
            js.position = float(pos)
            js.velocity = float(vel)
            js.effort = 0.0
            js.error_code = 0
            joints.append(js)
        msg.joints = joints
        return msg

    leg_msg = _make_js_array(
        [(CANONICAL_JOINT_NAMES[i], DEFAULT_JOINT_POS[i], 0.0) for i in range(0, 12)]
    )
    # Include non-policy welded waist joints to verify unknown-joint auditing
    waist_msg = _make_js_array(
        [
            (CANONICAL_JOINT_NAMES[12], DEFAULT_JOINT_POS[12], 0.0),
            ("waist_pitch_joint", -0.02, 0.0),
            ("waist_roll_joint", 0.0, 0.0),
        ]
    )
    arm_msg = _make_js_array(
        [(CANONICAL_JOINT_NAMES[i], DEFAULT_JOINT_POS[i], 0.0) for i in range(13, 21)]
    )
    head_msg = _make_js_array(
        [("head_yaw_joint", 0.01, 0.0), ("head_pitch_joint", -0.005, 0.0)]
    )

    imu_msg = Imu()
    imu_msg.orientation.w = 1.0
    imu_msg.orientation.x = 0.0
    imu_msg.orientation.y = 0.0
    imu_msg.orientation.z = 0.0

    def _pub_depth_loop() -> None:
        img = Image()
        img.header.frame_id = "camera_color_optical_frame"
        img.height = 360
        img.width = 640
        img.encoding = "16UC1"
        img.is_bigendian = 0
        img.step = 1280
        img.data = depth_bytes
        next_t = time.perf_counter()
        while not stop_evt.is_set():
            img.header.stamp = _now_stamp()
            pub_depth.publish(img)
            next_t += 1.0 / 60.0
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()

    def _pub_hal_loop() -> None:
        next_t = time.perf_counter()
        while not stop_evt.is_set():
            pub_imu.publish(imu_msg)
            pub_leg.publish(leg_msg)
            pub_waist.publish(waist_msg)
            pub_arm.publish(arm_msg)
            pub_head.publish(head_msg)
            next_t += 0.01  # 100 Hz
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()

    t_depth = threading.Thread(target=_pub_depth_loop, daemon=True)
    t_hal = threading.Thread(target=_pub_hal_loop, daemon=True)
    t_depth.start()
    t_hal.start()

    # Subprocess runs with PYTHONPATH="" to prove zero dependency on ssr_mjlab or rclpy!
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = ""
    common_topic_args = [
        "--depth-topic", topics["depth"],
        "--imu-topic", topics["imu"],
        "--leg-topic", topics["leg"],
        "--waist-topic", topics["waist"],
        "--arm-topic", topics["arm"],
        "--head-topic", topics["head"],
    ]

    try:
        # Sub-case A: --env-check with live 1.5s C++ ROS 2 topic probe
        env_out = tmp_path / "env_out"
        res_env = subprocess.run(
            [
                sys.executable,
                "stress_test_head_policy.py",
                "--env-check",
                "--output-dir",
                str(env_out),
                *common_topic_args,
            ],
            cwd=str(built_bundle_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_env.returncode == 0, f"env-check failed:\n{res_env.stdout}\n{res_env.stderr}"
        env_json = json.loads((env_out / "env_check.json").read_text(encoding="utf-8"))
        assert env_json["cpp_bridge"]["built"] is True
        assert env_json["cpp_bridge"]["read_only"] is True
        assert len(env_json["topic_audit"]["seen_canonical_joints"]) == NUM_ACTIONS

        # Sub-case B: Full 3-stage stress test with C++ depth preprocessing
        cpp_out = tmp_path / "cpp_out"
        res_cpp = subprocess.run(
            [
                sys.executable,
                "stress_test_head_policy.py",
                "--output-dir", str(cpp_out),
                "--depth-preprocess", "cpp",
                "--candidates", "cpu:1,cpu:2,cpu:2:nospin",
                "--warmup-steps", "5",
                "--sweep-burst-sec", "0.3",
                "--sweep-paced-sec", "0.6",
                "--soak-sec", "1.0",
                *common_topic_args,
            ],
            cwd=str(built_bundle_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_cpp.returncode in (0, 2), f"cpp run crashed:\n{res_cpp.stdout}\n{res_cpp.stderr}"
        run_dirs = [p for p in cpp_out.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rdir = run_dirs[0]
        assert (rdir / "summary.txt").is_file()
        assert (rdir / "per_minute.csv").is_file()
        rep = json.loads((rdir / "report.json").read_text(encoding="utf-8"))
        assert len(rep["stage1_sweep"]) == 3
        assert all(row["parity"]["passed"] for row in rep["stage1_sweep"])
        assert len(rep["topic_audit"]["seen_canonical_joints"]) == NUM_ACTIONS
        assert "waist_pitch_joint" in rep["topic_audit"]["unknown_joint_names"]
        sh = rep["stage2_soak"]["sensor_health"]
        assert sh["depth_resolution"] == "640x360"
        assert sh["depth_encoding"] == "16UC1"
        assert sh["depth_rx_fps"] > 35.0
        assert sh["upright_orientation_ok"] is True
        assert rep["stage2_soak"]["cpp_depth_ms"]["count"] > 0
        assert rep["stage2_soak"]["depth_decode_errors"] == 0
        assert rep["stage2_soak"]["non_finite_count"] == 0
        assert sh["head_yaw_max_abs_deg"] == pytest.approx(np.degrees(0.01), abs=0.05)
        assert sh["head_pitch_max_abs_deg"] == pytest.approx(np.degrees(0.005), abs=0.05)
        assert rep["verdict"]["verdict"] in ("PASS", "WARN"), rep["verdict"]

        # Sub-case C: Python depth preprocessing comparison mode
        py_out = tmp_path / "py_out"
        res_py = subprocess.run(
            [
                sys.executable,
                "stress_test_head_policy.py",
                "--output-dir", str(py_out),
                "--depth-preprocess", "python",
                "--skip-sweep",
                "--soak-candidate", "cpu:2",
                "--warmup-steps", "3",
                "--soak-sec", "0.6",
                *common_topic_args,
            ],
            cwd=str(built_bundle_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_py.returncode in (0, 2), f"python depth mode failed:\n{res_py.stdout}\n{res_py.stderr}"
        py_rep = json.loads((next(py_out.iterdir()) / "report.json").read_text(encoding="utf-8"))
        assert py_rep["stage2_soak"]["py_depth_ms"]["count"] > 0
        assert py_rep["stage2_soak"]["cpp_depth_ms"]["count"] == 0

        # Sub-case D: --allow-synthetic-proprio (head camera only, absent motor/IMU topics)
        syn_out = tmp_path / "syn_out"
        res_syn = subprocess.run(
            [
                sys.executable,
                "stress_test_head_policy.py",
                "--output-dir", str(syn_out),
                "--depth-topic", topics["depth"],
                "--imu-topic", f"{ns}/absent/imu",
                "--leg-topic", f"{ns}/absent/leg",
                "--waist-topic", f"{ns}/absent/waist",
                "--arm-topic", f"{ns}/absent/arm",
                "--allow-synthetic-proprio",
                "--wait-timeout", "1.0",
                "--skip-sweep",
                "--soak-candidate", "cpu:2",
                "--warmup-steps", "3",
                "--soak-sec", "0.5",
            ],
            cwd=str(built_bundle_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_syn.returncode in (0, 2), f"synthetic proprio failed:\n{res_syn.stdout}\n{res_syn.stderr}"
        syn_rep = json.loads((next(syn_out.iterdir()) / "report.json").read_text(encoding="utf-8"))
        assert syn_rep["config"]["using_synthetic_proprio"] is True
        assert any("synthetic-proprio" in w for w in syn_rep["verdict"]["warnings"])
    finally:
        stop_evt.set()
        t_depth.join(timeout=2.0)
        t_hal.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown(context=ctx)
