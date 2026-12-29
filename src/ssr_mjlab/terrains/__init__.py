"""7-column (5 semantic terrain families) x 20-level curriculum terrain atlas and broadphase."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ssr_mjlab.terrains.config import (
    DEFAULT_TERRAIN_PROPORTIONS,
    HEIGHT_RESOLUTION,
    NUM_LEVELS,
    TERRAIN_COLUMN_LABELS,
    TERRAIN_COLUMN_TO_ID,
    TERRAIN_COLUMN_TO_TYPE,
    TERRAIN_COLUMNS,
    TERRAIN_GEOM_GROUP,
    TERRAIN_NAME_ALIASES,
    TERRAIN_SUBTYPE_COLUMNS,
    TERRAIN_TYPE_TO_ID,
    TERRAIN_TYPES,
    TILE_LENGTH,
    TILE_WIDTH,
    SsrTerrainCfg,
    assign_terrain_columns,
    resolve_terrain_column,
)
from ssr_mjlab.terrains.generators import (
    GeneratedTerrain,
    build_terrain_trimesh,
    generate_ssr_terrain,
)

if TYPE_CHECKING:
    from ssr_mjlab.terrains.broadphase import TerrainBroadphase
    from ssr_mjlab.terrains.heights import TerrainHeightField

__all__ = [
    "DEFAULT_TERRAIN_PROPORTIONS",
    "GeneratedTerrain",
    "HEIGHT_RESOLUTION",
    "NUM_LEVELS",
    "SsrTerrainCfg",
    "TERRAIN_COLUMNS",
    "TERRAIN_COLUMN_LABELS",
    "TERRAIN_COLUMN_TO_ID",
    "TERRAIN_COLUMN_TO_TYPE",
    "TERRAIN_GEOM_GROUP",
    "TERRAIN_NAME_ALIASES",
    "TERRAIN_SUBTYPE_COLUMNS",
    "TERRAIN_TYPES",
    "TERRAIN_TYPE_TO_ID",
    "TILE_LENGTH",
    "TILE_WIDTH",
    "TerrainBroadphase",
    "TerrainHeightField",
    "assign_terrain_columns",
    "build_terrain_trimesh",
    "generate_ssr_terrain",
    "resolve_terrain_column",
]


def __getattr__(name: str):
    if name == "TerrainBroadphase":
        from ssr_mjlab.terrains.broadphase import TerrainBroadphase

        return TerrainBroadphase
    if name == "TerrainHeightField":
        from ssr_mjlab.terrains.heights import TerrainHeightField

        return TerrainHeightField
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
