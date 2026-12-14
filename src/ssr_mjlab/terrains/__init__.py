"""5-terrain x 20-level curriculum terrain generation, 2.5cm heightfield, and NXN broadphase."""

from ssr_mjlab.terrains.broadphase import TerrainBroadphase
from ssr_mjlab.terrains.config import (
    HEIGHT_RESOLUTION,
    NUM_LEVELS,
    TERRAIN_GEOM_GROUP,
    TERRAIN_TYPES,
    TILE_LENGTH,
    TILE_WIDTH,
    SsrTerrainCfg,
)
from ssr_mjlab.terrains.generators import (
    GeneratedTerrain,
    build_terrain_trimesh,
    generate_ssr_terrain,
)
from ssr_mjlab.terrains.heights import TerrainHeightField

__all__ = [
    "GeneratedTerrain",
    "HEIGHT_RESOLUTION",
    "NUM_LEVELS",
    "SsrTerrainCfg",
    "TERRAIN_GEOM_GROUP",
    "TERRAIN_TYPES",
    "TILE_LENGTH",
    "TILE_WIDTH",
    "TerrainBroadphase",
    "TerrainHeightField",
    "build_terrain_trimesh",
    "generate_ssr_terrain",
]
