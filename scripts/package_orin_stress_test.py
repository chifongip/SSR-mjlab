#!/usr/bin/env python3
"""Package the standalone Jetson Orin NX 50 Hz head-camera SSR stress test into one folder.

Default bundle output: ``out/orin_head_policy_stress_test/`` (gitignored)
Default model source:  ``runs/ssr_x2_head/2026-12-30_17-21-04/policy.onnx``

Usage:
    ./sim2sim-env.sh run python scripts/package_orin_stress_test.py
    ./mjlab-env.sh run python scripts/package_orin_stress_test.py --output-dir out/my_bundle
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "runs" / "ssr_x2_head" / "2026-12-30_17-21-04" / "policy.onnx"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "out" / "orin_head_policy_stress_test"
TEMPLATE_DIR = REPO_ROOT / "deploy" / "orin_stress_test"
PREBUILT_AARCH64_AIMDK = REPO_ROOT / "sim2sim" / ".aimdk_msgs" / "prebuilt_aarch64"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha() -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def _inspect_onnx(model_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "size_bytes": model_path.stat().st_size,
        "size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 2),
        "camera_preset": None,
        "inputs": {},
        "outputs": {},
        "num_params": None,
    }
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        meta = sess.get_modelmeta().custom_metadata_map or {}
        info["camera_preset"] = meta.get("camera_preset")
        info["inputs"] = {i.name: list(i.shape) for i in sess.get_inputs()}
        info["outputs"] = {o.name: list(o.shape) for o in sess.get_outputs()}
    except ImportError:
        pass

    try:
        import numpy as np
        import onnx

        m = onnx.load(str(model_path))
        meta = {p.key: p.value for p in m.metadata_props}
        if info["camera_preset"] is None:
            info["camera_preset"] = meta.get("camera_preset")
        if not info["inputs"]:
            info["inputs"] = {
                i.name: [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
                for i in m.graph.input
            }
        if not info["outputs"]:
            info["outputs"] = {
                o.name: [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]
                for o in m.graph.output
            }
        info["num_params"] = int(sum(int(np.prod(t.dims)) for t in m.graph.initializer))
    except ImportError:
        pass

    return info


def _render_bundle_readme(model_rel: str, model_info: dict[str, Any]) -> str:
    return f"""# AgiBot X2 Ultra Head-Camera SSR Policy — Jetson Orin NX 50 Hz 壓力測試套件

本資料夾為**完全獨立、100% 唯讀（零 ROS 2 Publisher）**的實機 50 Hz 壓力測試包，架構嚴格對齊正式 sim2real 部署（**C++ `rclcpp` + `pybind11` 背景收發與深度前處理 + Python ONNX Runtime 50 Hz 推論**）。

- **模型**：`policy.onnx`（來源 `{model_rel}`，`{model_info['size_mb']} MB`，`camera_preset={model_info['camera_preset']}`）
- **安全保證**：全程不建立任何 `/command` publisher，不更動容器內 ROS 2 / FastDDS 設定。

---

## 步驟 1：在 Orin NX Docker 內建立專用 Conda 環境

```bash
conda create -n ssr_stress python=3.10 -y
conda activate ssr_stress
pip install "numpy<2" onnxruntime pybind11
```

> 註：C++ 橋接已採標準 Python Buffer Protocol，跨 NumPy 1.x / 2.x 皆相容；固定 `"numpy<2"` 可避免與容器內其他 ROS 2 套件衝突。

## 步驟 2：一鍵編譯唯讀 C++ `rclcpp` + `pybind11` 擴充模組

確保容器已 source ROS 2 與 `aimdk_msgs`（你的容器預設已設定於 `AMENT_PREFIX_PATH`），並在 **`ssr_stress` conda 環境內**執行：

```bash
cd /home/agi/docker_ws/orin_head_policy_stress_test
./build.sh
```

成功時會輸出 `[build.sh] SUCCESS: .../_ssr_ros2_bridge...so READ_ONLY= True joints= 21`。

> 若出現 `GLIBCXX_... not found`（conda 內建 `libstdc++.so.6` 與 `/opt/ros/humble` 衝突），執行以下任一項即可解決：
> - 永久修復：`conda install -c conda-forge libstdcxx-ng -y`
> - 單次執行：`LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libstdc++.so.6 python3 stress_test_head_policy.py`

## 步驟 3：環境與線上 Topic 體檢

```bash
python3 stress_test_head_policy.py --env-check
```

會輸出硬體資訊、CPU/GPU 頻率、溫度、`onnxruntime` 可用 Providers 與線上實機 Topic/QoS 稽核，並存檔於 `results/env_check.json`。

## 步驟 4：執行實機 50 Hz 三段式壓力測試

確認頭相機（`orbbec_camera`）與機器人 HAL 狀態流均在線後執行：

```bash
python3 stress_test_head_policy.py
```

流程會依序執行：
1. **Topic / QoS / 21 關節名稽核**
2. **Stage 1（快掃）**：掃描 `cpu:1/2/4/6/8`、`cpu:2:nospin`、`cpu:4:nospin`（以及若有安裝則自動納入 `cuda`），每組做 20 步 FP32 精度核對 + 3 秒滿載 Burst + 10 秒 50 Hz 定頻。
3. **Stage 2（5 分鐘 50 Hz 持續熱壓測）**：自動選用 Stage 1 最佳組態跑 300 秒（15,000 ticks），每分鐘印出延遲、overruns、深度幀率、溫度、頻率與 RSS。
4. **Stage 3（PASS / WARN / FAIL 判定與報告）**：產出於 `results/<timestamp>/`。

### 常用選配參數

```bash
# 若機器人馬達 HAL 尚未上電、只開了頭相機，先測真實 60 Hz 深度流 + 推論：
python3 stress_test_head_policy.py --allow-synthetic-proprio

# 對比「Python 端做深度前處理」與預設「C++ 端做深度前處理」的差異：
python3 stress_test_head_policy.py --depth-preprocess python

# 快速驗證（縮短掃描與熱壓測時間）：
python3 stress_test_head_policy.py --candidates cpu:2,cpu:4,cpu:4:nospin --sweep-paced-sec 5 --soak-sec 60

# 跳過快掃，直接用指定線程數跑 5 分鐘熱壓測：
python3 stress_test_head_policy.py --skip-sweep --soak-candidate cpu:4:nospin --soak-sec 300
```

## 結果回傳

壓測完成後，請將以下檔案回傳即可進行瓶頸分析與 sim2real 參數定案：
- `results/env_check.json`
- `results/<timestamp>/summary.txt`
- `results/<timestamp>/report.json`
- `results/<timestamp>/per_minute.csv`
"""


def package_bundle(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    include_aimdk_fallback: bool = False,
    allow_camera_mismatch: bool = False,
) -> Path:
    model_path = model_path.resolve()
    output_dir = output_dir.resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not TEMPLATE_DIR.is_dir():
        raise FileNotFoundError(f"Template directory not found: {TEMPLATE_DIR}")

    model_info = _inspect_onnx(model_path)
    cam_preset = model_info.get("camera_preset")
    if cam_preset is not None and cam_preset != "head" and not allow_camera_mismatch:
        raise ValueError(
            f"Refusing to package non-head ONNX model (camera_preset={cam_preset!r}); "
            "pass --allow-camera-mismatch to override."
        )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "cpp_bridge").mkdir(parents=True, exist_ok=True)

    # Copy C++ bridge sources and standalone scripts
    copy_pairs = [
        (TEMPLATE_DIR / "cpp_bridge" / "CMakeLists.txt", output_dir / "cpp_bridge" / "CMakeLists.txt"),
        (
            TEMPLATE_DIR / "cpp_bridge" / "ssr_ros2_bridge.cpp",
            output_dir / "cpp_bridge" / "ssr_ros2_bridge.cpp",
        ),
        (TEMPLATE_DIR / "build.sh", output_dir / "build.sh"),
        (TEMPLATE_DIR / "stress_test_head_policy.py", output_dir / "stress_test_head_policy.py"),
        (model_path, output_dir / "policy.onnx"),
    ]
    for src, dst in copy_pairs:
        if not src.is_file():
            raise FileNotFoundError(f"Required source file missing: {src}")
        shutil.copy2(src, dst)

    (output_dir / "build.sh").chmod(0o755)
    (output_dir / "stress_test_head_policy.py").chmod(0o755)

    bundled_aimdk = False
    if include_aimdk_fallback:
        if not PREBUILT_AARCH64_AIMDK.is_dir():
            raise FileNotFoundError(
                f"aimdk_msgs prebuilt_aarch64 not found at {PREBUILT_AARCH64_AIMDK}; "
                "run './sim2sim-env.sh setup' first."
            )
        shutil.copytree(
            PREBUILT_AARCH64_AIMDK,
            output_dir / "third_party" / "aimdk_msgs_aarch64",
            symlinks=True,
        )
        bundled_aimdk = True

    try:
        model_rel = str(model_path.relative_to(REPO_ROOT))
    except ValueError:
        model_rel = str(model_path)

    readme_path = output_dir / "README.md"
    readme_path.write_text(_render_bundle_readme(model_rel, model_info), encoding="utf-8")

    file_hashes: dict[str, str] = {}
    for rel_path in (
        "cpp_bridge/CMakeLists.txt",
        "cpp_bridge/ssr_ros2_bridge.cpp",
        "build.sh",
        "stress_test_head_policy.py",
        "policy.onnx",
        "README.md",
    ):
        file_hashes[rel_path] = _sha256_file(output_dir / rel_path)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_head": _git_head_sha(),
        "model_source": model_rel,
        "model_info": model_info,
        "includes_aimdk_aarch64_fallback": bundled_aimdk,
        "files_sha256": file_hashes,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument(
        "--include-aimdk-fallback",
        action="store_true",
        help="Also bundle sim2sim/.aimdk_msgs/prebuilt_aarch64 (~18 MB) as fallback.",
    )
    ap.add_argument("--allow-camera-mismatch", action="store_true")
    args = ap.parse_args(argv)

    out = package_bundle(
        model_path=args.model_path,
        output_dir=args.output_dir,
        include_aimdk_fallback=args.include_aimdk_fallback,
        allow_camera_mismatch=args.allow_camera_mismatch,
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(f"[package_orin_stress_test] Packaged bundle ready at: {out}")
    print(
        f"  model: {manifest['model_source']} ({manifest['model_info']['size_mb']} MB, "
        f"camera_preset={manifest['model_info']['camera_preset']})"
    )
    print(f"  aimdk_aarch64 fallback: {manifest['includes_aimdk_aarch64_fallback']}")
    print("  files:")
    for rel, sha in manifest["files_sha256"].items():
        print(f"    - {rel:35s} sha256={sha[:12]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
