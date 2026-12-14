"""SSR reproduction on AgiBot X2 Ultra in MJLab."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_ROOT.parent.parent
DOCS_ROOT: Path = REPO_ROOT / "docs"
DEFAULT_X2_SOURCE_DIR: Path = REPO_ROOT / "assets" / "robots" / "x2_ultra"


def get_x2_source_dir() -> Path:
    """Return the AgiBot X2 Ultra URDF/MJCF source asset directory."""
    env_override = os.environ.get("SSR_X2_URDF_DIR")
    path = Path(env_override) if env_override else DEFAULT_X2_SOURCE_DIR
    if not path.exists():
        raise FileNotFoundError(
            f"AgiBot X2 Ultra asset directory not found: {path}. "
            "Set SSR_X2_URDF_DIR to override."
        )
    return path
