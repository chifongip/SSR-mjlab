#!/usr/bin/env python3
"""Package the standalone AgiBot X2 Ultra Head-Camera SSR Sim2Real bundle into one folder.

Default bundle output: ``out/x2_ssr_sim2real/`` (gitignored)
Default model source:  ``runs/ssr_x2_head/2026-12-30_17-21-04/policy.onnx``
Also accepts a ``.pt`` checkpoint (auto-exported via ``scripts/export_onnx.py``).

Usage:
    ./sim2sim-env.sh run python scripts/package_x2_sim2real.py
    ./sim2sim-env.sh run python scripts/package_x2_sim2real.py --model-path runs/ssr_x2_head/.../model.pt
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "runs" / "ssr_x2_head" / "2026-12-30_17-21-04" / "policy.onnx"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "out" / "x2_ssr_sim2real"
TEMPLATE_DIR = REPO_ROOT / "deploy" / "x2_sim2real"
PREBUILT_AARCH64_AIMDK = REPO_ROOT / "sim2sim" / ".aimdk_msgs" / "prebuilt_aarch64"

BUNDLE_RELATIVE_FILES: tuple[str, ...] = (
    "cpp_backend/CMakeLists.txt",
    "cpp_backend/ssr_x2_controller.hpp",
    "cpp_backend/ssr_x2_controller.cpp",
    "cpp_backend/py_binding.cpp",
    "build.sh",
    "x2_constants.py",
    "joy_controller.py",
    "ssr_policy.py",
    "flight_recorder.py",
    "run_ssr_real.py",
    "config/x2_head_real.yaml",
)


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


def _export_pt_to_onnx(pt_path: Path, dst_onnx: Path) -> None:
    export_script = REPO_ROOT / "scripts" / "export_onnx.py"
    if not export_script.is_file():
        raise FileNotFoundError(f"Cannot export .pt checkpoint: {export_script} not found")
    py_exe = REPO_ROOT / ".venv" / "bin" / "python"
    if not py_exe.exists():
        py_exe = Path(sys.executable)
    cmd = [
        str(py_exe),
        str(export_script),
        "--checkpoint",
        str(pt_path),
        "--output",
        str(dst_onnx),
    ]
    print(f"[package_x2_sim2real] Auto-exporting {pt_path.name} -> {dst_onnx.name} ...")
    subprocess.run(cmd, check=True)


def _render_bundle_readme(model_rel: str, model_info: dict[str, Any]) -> str:
    return f"""# AgiBot X2 Ultra Head-Camera SSR — 實機 50 Hz Sim2Real 部署套件

本資料夾為**完全獨立（零 `ssr_mjlab` / `mujoco` / `rclpy` 依賴）**的 AgiBot X2 Ultra 頭相機 SSR 實機部署包，採用 **C++17 `rclcpp` + `pybind11`（4 線程隔離收發、-O3 深度前處理、雙段安全看門狗）+ Python ONNX Runtime（`cpu:4:nospin`）** 架構。

- **模型**：`policy.onnx`（來源 `{model_rel}`，`{model_info['size_mb']} MB`，`camera_preset={model_info['camera_preset']}`）
- **設定檔**：`config/x2_head_real.yaml`（可現場調整 `publish_dt`、`kp_scale`/`kd_scale`、逐關節 `kp_overrides`/`kd_overrides`、速度上限、`command_decay`、手把 `profile`/`triggers` 等）
- **預設手把配置**：`ps5_bluetooth_jetson`（`/joy`）
  - `RB+A`：`PASSIVE_DEFAULT`（全 31 關節 `Kp=0, Kd=0`，僅限懸吊支撐使用）
  - `RB+B`：`DAMPING_DEFAULT`（全 31 關節 `Kp=0, Kd=5.0` 緊急阻尼）
  - `RB+Y`：`JOINT_DEFAULT`（1.5 秒線性插值至 `HOME_KEYFRAME`）
  - `RB+X`：`RL_DEFAULT`（啟動頭相機 SSR 策略；需完成 `JOINT_DEFAULT`、31 關節/IMU 新鮮、機體正立 `<= 0.5 rad`、頭相機深度新鮮 `<= 0.25 s`）
  - 左搖桿前/左 → `+vx` / `+vy`；右搖桿左 → `+wz`（逆時針）

---

## 步驟 1：確認 Conda 環境與依賴（Jetson Orin NX Docker）

若已於先前壓測建立過 `ssr_stress` 環境，只需補裝 `pyyaml`：

```bash
conda activate ssr_stress
pip install pyyaml
```

若為全新環境：

```bash
conda create -n ssr_stress python=3.10 -y
conda activate ssr_stress
pip install "numpy<2" onnxruntime pybind11 pyyaml
```

## 步驟 2：編譯 C++17 `_ssr_x2_real.so` 擴充模組

確保容器已載入 ROS 2 Humble 與 `aimdk_msgs`（不更動 `ROS_DOMAIN_ID` 與 `FASTRTPS_DEFAULT_PROFILES_FILE`），於 `ssr_stress` 環境內執行：

```bash
cd /home/agi/docker_ws/x2_ssr_sim2real
./build.sh
```

成功時會輸出 `[build.sh] SUCCESS: .../_ssr_x2_real...so`。

> 若 conda 內建 `libstdc++.so.6` 出現 `GLIBCXX` 錯誤，執行 `conda install -c conda-forge libstdcxx-ng -y` 或以 `LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libstdc++.so.6` 啟動即可。

## 步驟 3：首次上電必做 — `--dry-run` 零發令實機預檢

**掛上龍門吊帶**後先執行零發令模式（C++ 端完全不建立任何 `/command` publisher）：

```bash
python3 run_ssr_real.py --dry-run
```

請逐項確認：
1. 啟動顯示 `Startup sensor check PASSED (all 31 joints + pelvis IMU fresh)`。
2. 按 `RB+Y` 走完 1.5 s 歸位，看到 `RL_DEFAULT is now enabled`。
3. 按 `RB+X` 進入 `RL_DEFAULT`，檢查 preflight 快照：
   - `g_b ≈ [0, 0, -1]`、`tilt < 5°`
   - `upright_ok=True`（`top > bottom`）、`dep < 30ms`、`min > 0.3m`
   - `head=(yaw≈0°, pitch≈0°)`
4. 撥動左/右搖桿確認終端顯示：前推 `+vx`、左推 `+vy`、右搖桿左推 `+wz`，放開搖桿平滑衰減歸零；測試 `RB+B` 與 `RB+A` 切換正常。

## 步驟 4：正式上電部署（懸吊支撐 + 操作員手握急停）

```bash
python3 run_ssr_real.py
```

- 啟動後自動停在 **`PASSIVE_DEFAULT`**。
- 標準順序：
  1. 先按 **`RB+B`** 確認 31 關節阻尼手感正常。
  2. 按 **`RB+Y`** 執行 1.5 s 插值至 `HOME_KEYFRAME`，待機器人站穩並看到 `RL_DEFAULT is now enabled`。
  3. 按 **`RB+X`** 啟動頭相機 SSR 策略；任何異常立即按 **`RB+B`** 進阻尼或拍下硬體急停。
- `Ctrl-C` 或 `SIGTERM` 退出時，C++ 會自動主動發送 0.2 s 全關節 `Kd=5.0` 阻尼指令再關閉。

### 常用選配參數

```bash
# 開啟記憶體環形飛行紀錄器（預設關閉，結束後自動寫出 logs/<timestamp>_ssr_real.npz）
python3 run_ssr_real.py --record

# 桌面無手把測試（鍵盤模式：k=PASSIVE, l=DAMPING, i=JOINT_DEFAULT, j=RL_DEFAULT, wasd/qe=控速, z=歸零）
python3 run_ssr_real.py --dry-run --input keyboard

# 現場微調全域 Kp 比例或使用其他設定檔
python3 run_ssr_real.py --kp-scale 0.8
python3 run_ssr_real.py --config config/x2_head_real.yaml
```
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
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not TEMPLATE_DIR.is_dir():
        raise FileNotFoundError(f"Template directory not found: {TEMPLATE_DIR}")

    with tempfile.TemporaryDirectory(prefix="ssr_x2_pkg_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if model_path.suffix.lower() == ".pt":
            resolved_onnx = tmp_dir / "policy.onnx"
            _export_pt_to_onnx(model_path, resolved_onnx)
        else:
            resolved_onnx = model_path

        model_info = _inspect_onnx(resolved_onnx)
        cam_preset = model_info.get("camera_preset")
        if cam_preset != "head" and not allow_camera_mismatch:
            raise ValueError(
                f"Refusing to package non-head ONNX model (camera_preset={cam_preset!r}); "
                "pass --allow-camera-mismatch to override."
            )

        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for rel in BUNDLE_RELATIVE_FILES:
            src = TEMPLATE_DIR / rel
            dst = output_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"Required deployment file missing: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        shutil.copy2(resolved_onnx, output_dir / "policy.onnx")
        (output_dir / "build.sh").chmod(0o755)
        (output_dir / "run_ssr_real.py").chmod(0o755)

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

        (output_dir / "README.md").write_text(
            _render_bundle_readme(model_rel, model_info), encoding="utf-8"
        )

        file_hashes: dict[str, str] = {}
        for rel_path in (*BUNDLE_RELATIVE_FILES, "policy.onnx", "README.md"):
            file_hashes[rel_path] = _sha256_file(output_dir / rel_path)

        manifest = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "git_head": _git_head_sha(),
            "model_source": model_rel,
            "model_info": model_info,
            "includes_aimdk_aarch64_fallback": bundled_aimdk,
            "files_sha256": file_hashes,
        }
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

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
    print(f"[package_x2_sim2real] Packaged bundle ready at: {out}")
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
