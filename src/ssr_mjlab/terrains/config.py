"""Configuration for SSR's 5 terrain families across 7 Fig. 10 columns x 20 levels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# Exact SSR Appendix A.1 Table 3 semantic terrain families (5 types)
TERRAIN_TYPES: tuple[str, ...] = ("slope", "stairs", "discrete", "gap", "platform")
TERRAIN_TYPE_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(TERRAIN_TYPES)
}

# Exact 7 physical atlas columns (slope & stairs alternate raised '+' then recessed '-')
TERRAIN_COLUMNS: tuple[str, ...] = (
    "slope_smooth",
    "slope_rough",
    "stairs_up",
    "stairs_down",
    "discrete",
    "gap",
    "platform",
)
TERRAIN_COLUMN_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(TERRAIN_COLUMNS)
}
TERRAIN_COLUMN_TO_TYPE: dict[str, str] = {
    "slope_smooth": "slope",
    "slope_rough": "slope",
    "stairs_up": "stairs",
    "stairs_down": "stairs",
    "discrete": "discrete",
    "gap": "gap",
    "platform": "platform",
}
TERRAIN_COLUMN_LABELS: dict[str, str] = {
    "slope_smooth": "slope (smooth)",
    "slope_rough": "slope (rough)",
    "stairs_up": "stairs (up)",
    "stairs_down": "stairs (down)",
    "discrete": "discrete",
    "gap": "gap",
    "platform": "platform",
}
TERRAIN_SUBTYPE_COLUMNS: tuple[str, ...] = (
    "slope_smooth",
    "slope_rough",
    "stairs_up",
    "stairs_down",
)
TERRAIN_NAME_ALIASES: dict[str, str] = {
    "slope": "slope_smooth",
    "stairs": "stairs_up",
}
# Equal 20% share per semantic terrain family (10% + 10% across slope & stairs variants)
DEFAULT_TERRAIN_PROPORTIONS: tuple[float, ...] = (0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2)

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


def resolve_terrain_column(name: str) -> int:
    """Resolve a 7-column terrain name (or 'slope'/'stairs' alias) to its column index."""
    canonical = TERRAIN_NAME_ALIASES.get(name, name)
    if canonical not in TERRAIN_COLUMN_TO_ID:
        valid = (*TERRAIN_COLUMNS, *TERRAIN_NAME_ALIASES.keys())
        raise ValueError(f"Unknown terrain '{name}', expected one of {valid}")
    return TERRAIN_COLUMN_TO_ID[canonical]


def assign_terrain_columns(
    num_envs: int,
    proportions: Sequence[float] = DEFAULT_TERRAIN_PROPORTIONS,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministically assign `num_envs` across the 7 terrain columns matching `proportions`."""
    import torch

    weights = torch.tensor(proportions, dtype=torch.float64)
    if (
        weights.ndim != 1
        or len(weights) != len(TERRAIN_COLUMNS)
        or bool((weights < 0.0).any())
        or float(weights.sum()) <= 0.0
    ):
        raise ValueError(
            f"Expected {len(TERRAIN_COLUMNS)} non-negative proportions with positive sum, "
            f"got {proportions}"
        )
    cdf = torch.cumsum(weights, dim=0)
    cdf = cdf / cdf[-1]
    u = (torch.arange(num_envs, dtype=torch.float64) + 0.5) / max(1, num_envs)
    cols = torch.searchsorted(cdf, u, right=False).clamp(max=len(TERRAIN_COLUMNS) - 1)
    return cols.to(device=device, dtype=torch.long)


@dataclass
class SsrTerrainCfg:
    """Parameters governing the procedural 7-column x 20-level SSR curriculum atlas."""

    tile_length: float = TILE_LENGTH
    tile_width: float = TILE_WIDTH
    num_levels: int = NUM_LEVELS
    terrain_proportions: tuple[float, ...] = DEFAULT_TERRAIN_PROPORTIONS
    border_width: float = 15.0
    height_resolution: float = HEIGHT_RESOLUTION
    start_pad_length: float = 1.5
    end_pad_length: float = 1.2
    floor_depth: float = -2.0
    friction: float = 1.0
    seed: int = 42

    # Table 3 difficulty ranges (level 0 -> level 19)
    slope_deg_range: tuple[float, float] = (0.0, 20.0)
    slope_roughness_range: tuple[float, float] = (0.01, 0.025)
    slope_rough_grid_spacing: float = 0.05  # hfield vertex spacing (m)
    slope_rough_noise_scale: float = 0.10  # coarse noise spacing (m), >= grid_spacing
    slope_rough_edge_taper: float = 0.15  # X-boundary fade to 0 at start/end pad seams (m)
    stairs_length_range: tuple[float, float] = (0.40, 0.25)  # harder = shorter tread
    stairs_height_range: tuple[float, float] = (0.05, 0.20)
    discrete_height_range: tuple[float, float] = (0.05, 0.20)
    gap_width_range: tuple[float, float] = (0.10, 0.80)
    gap_depth_range: tuple[float, float] = (0.30, 0.60)
    platform_height_range: tuple[float, float] = (0.05, 0.40)

    def __post_init__(self) -> None:
        props = tuple(float(p) for p in self.terrain_proportions)
        if len(props) != len(TERRAIN_COLUMNS) or any(p < 0.0 for p in props) or sum(props) <= 0.0:
            raise ValueError(
                f"terrain_proportions must have {len(TERRAIN_COLUMNS)} non-negative entries "
                f"with positive sum, got {self.terrain_proportions}"
            )
        self.terrain_proportions = props
        if self.slope_rough_grid_spacing <= 0.0:
            raise ValueError(
                f"slope_rough_grid_spacing must be > 0, got {self.slope_rough_grid_spacing}"
            )
        if self.slope_rough_noise_scale < self.slope_rough_grid_spacing:
            raise ValueError(
                f"slope_rough_noise_scale ({self.slope_rough_noise_scale}) must be >= "
                f"slope_rough_grid_spacing ({self.slope_rough_grid_spacing})"
            )
        if self.slope_rough_edge_taper < 0.0:
            raise ValueError(
                f"slope_rough_edge_taper must be >= 0, got {self.slope_rough_edge_taper}"
            )
        if self.border_width < 0.0:
            raise ValueError(
                f"border_width must be >= 0, got {self.border_width}"
            )

    @property
    def num_rows(self) -> int:
        return self.num_levels

    @property
    def num_cols(self) -> int:
        return len(TERRAIN_COLUMNS)
