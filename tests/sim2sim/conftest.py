"""Shared pytest fixtures for SSR-mjlab sim2sim tests."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from ssr_mjlab import REPO_ROOT


@pytest.fixture(scope="session")
def ssr_onnx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export a real deterministic SSR ONNX model (works in both Python 3.10 and 3.13 envs)."""
    out_path = tmp_path_factory.mktemp("ssr_onnx") / "ssr_test.onnx"
    export_script = REPO_ROOT / "scripts" / "export_onnx.py"
    root_py = REPO_ROOT / ".venv" / "bin" / "python"
    py_exe = root_py if root_py.exists() else Path(sys.executable)
    subprocess.run(
        [str(py_exe), str(export_script), "--output", str(out_path)],
        cwd=REPO_ROOT,
        check=True,
    )
    assert out_path.exists()
    return out_path
