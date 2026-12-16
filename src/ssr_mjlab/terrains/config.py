"""Configuration for SSR's 5 terrain types x 20 difficulty levels (Table 3, Fig. 10)."""

from __future__ import annotations

from dataclasses import dataclass

# Exact SSR Appendix A.1 Table 3 terrain specifications
TERRAIN_TYPES: tuple[str, ...] = ("slope", "stairs", "discrete", "gap", "platform")
TERRAIN_TYPE_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(TERRAIN_TYPES)
}

TILE_LENGTH: float = 8.0  # meters along world +X
TILE_WIDTH: float = 4.0  # meters along world Y
NUM_LEVELS: int = 20  # difficulty rows 0..19

# Exact 2.5 cm resolution matching SSR sole support-deficiency lattice (Sec. 3.2)
HEIGHT_RESOLUTION: float = 0.025
TERRAIN_GEOM_GROUP: int = 4

# Base heightmap H^b_t (18 x 10 at 0.10 m spacing, base yaw-aligned)
BASE_SCAN_X_MIN: float = -0.50
BASE_SCAN_X_MAX: float = 1.20
BASE_SCAN_Y_MIN: float = -0.45
BASE_SCAN_Y_MAX: float = 0.45
BASE_SCAN_SHAPE: tuple[int, int] = (18, 10)  # 180

# Foot heightmap H^f_t (22.5 cm x 10 cm at 2.5 cm spacing -> 10 x 5)
FOOT_PATCH_X_MIN: float = -0.1125
FOOT_PATCH_X_MAX: float = 0.1125
FOOT_PATCH_Y_MIN: float = -0.050
FOOT_PATCH_Y_MAX: float = 0.050
FOOT_PATCH_SHAPE: tuple[int, int] = (10, 5)  # 50 per foot, 100 total


@dataclass
class SsrTerrainCfg:
    """Parameters governing the procedural 5-terrain curriculum atlas."""

    tile_length: float = TILE_LENGTH
    tile_width: float = TILE_WIDTH
    num_levels: int = NUM_LEVELS
    cols_per_type: int = 2  # 5 * cols_per_type total columns
    border_width: float = 2.0
    height_resolution: float = HEIGHT_RESOLUTION
    start_pad_length: float = 1.5
    end_pad_length: float = 1.2
    floor_depth: float = -2.0
    friction: float = 1.0
    seed: int = 42

    # Table 3 difficulty ranges (level 0 -> level 19)
    slope_deg_range: tuple[float, float] = (0.0, 20.0)
    slope_roughness_range: tuple[float, float] = (0.01, 0.025)
    stairs_length_range: tuple[float, float] = (0.40, 0.25)  # harder = shorter tread
    stairs_height_range: tuple[float, float] = (0.05, 0.20)
    discrete_height_range: tuple[float, float] = (0.05, 0.20)
    gap_width_range: tuple[float, float] = (0.10, 0.80)
    gap_depth_range: tuple[float, float] = (0.30, 0.60)
    platform_height_range: tuple[float, float] = (0.05, 0.40)

    @property
    def num_rows(self) -> int:
        return self.num_levels

    @property
    def num_cols(self) -> int:
        return len(TERRAIN_TYPES) * self.cols_per_type
