"""Procedural 7-column x 20-level MuJoCo geometry & 2.5cm height rasterizer for SSR."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh

from ssr_mjlab.terrains.config import (
    TERRAIN_COLUMN_TO_TYPE,
    TERRAIN_COLUMNS,
    TERRAIN_GEOM_GROUP,
    TERRAIN_TYPE_TO_ID,
    SsrTerrainCfg,
)

_TERRAIN_COLORS: dict[str, tuple[float, float, float, float]] = {
    "slope": (0.41, 0.52, 0.63, 1.0),
    "stairs": (0.57, 0.49, 0.36, 1.0),
    "discrete": (0.34, 0.53, 0.40, 1.0),
    "gap": (0.58, 0.36, 0.36, 1.0),
    "platform": (0.52, 0.44, 0.58, 1.0),
    "border": (0.32, 0.34, 0.36, 1.0),
}


@dataclass
class GeneratedTerrain:
    """Outputs of procedural SSR terrain generation."""

    height_grid: np.ndarray  # float32 [nx, ny] at `resolution` m
    origin_xy: tuple[float, float]
    resolution: float
    tile_origins: np.ndarray  # [num_rows, num_cols, 3]
    tile_bounds: np.ndarray  # [num_rows, num_cols, 4] (x0, x1, y0, y1)
    tile_terrain_type: np.ndarray  # int64 [num_rows, num_cols]
    tile_is_slope: np.ndarray  # bool [num_rows, num_cols]
    tile_gap_ref_z: np.ndarray  # float32 [num_rows, num_cols]
    world_bounds: tuple[float, float, float, float]
    column_names: tuple[str, ...] = TERRAIN_COLUMNS


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * float(np.clip(t, 0.0, 1.0))


def _add_box_geom(
    body: mujoco.MjsBody,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    rgba: tuple[float, float, float, float],
    friction: float,
) -> None:
    if x1 <= x0 + 1e-6 or y1 <= y0 + 1e-6 or z1 <= z0 + 1e-6:
        return
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)],
        pos=[0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
        rgba=list(rgba),
        contype=0,
        conaffinity=1,
        group=TERRAIN_GEOM_GROUP,
        friction=[friction, 0.005, 0.0001],
    )


def _rasterize_box(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    *,
    overwrite: bool = False,
) -> None:
    nx, ny = grid.shape
    ix0 = max(0, int(np.ceil((x0 - ox) / res - 0.5 - 1e-9)))
    ix1 = min(nx, int(np.floor((x1 - ox) / res - 0.5 + 1e-9)) + 1)
    iy0 = max(0, int(np.ceil((y0 - oy) / res - 0.5 - 1e-9)))
    iy1 = min(ny, int(np.floor((y1 - oy) / res - 0.5 + 1e-9)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    if overwrite:
        grid[ix0:ix1, iy0:iy1] = z_top
    else:
        grid[ix0:ix1, iy0:iy1] = np.maximum(grid[ix0:ix1, iy0:iy1], z_top)


def _add_wedge_mesh(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_floor: float,
    z_x0: float,
    z_x1: float,
    rgba: tuple[float, float, float, float],
    friction: float,
) -> None:
    # Closed convex 8-vertex hexahedral wedge so MuJoCo contacts & Warp rays match exact ramp plane.
    verts = np.array(
        [
            [x0, y0, z_floor],
            [x1, y0, z_floor],
            [x1, y1, z_floor],
            [x0, y1, z_floor],
            [x0, y0, z_x0],
            [x1, y0, z_x1],
            [x1, y1, z_x1],
            [x0, y1, z_x0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom
            [4, 5, 6],
            [4, 6, 7],  # top ramp
            [0, 1, 5],
            [0, 5, 4],  # -Y side
            [2, 3, 7],
            [2, 7, 6],  # +Y side
            [1, 2, 6],
            [1, 6, 5],  # +X side
            [3, 0, 4],
            [3, 4, 7],  # -X side
        ],
        dtype=np.int32,
    )
    spec.add_mesh(name=name, uservert=verts.flatten(), userface=faces.flatten())
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=name,
        rgba=list(rgba),
        contype=0,
        conaffinity=1,
        group=TERRAIN_GEOM_GROUP,
        friction=[friction, 0.005, 0.0001],
    )


def _rasterize_ramp_x(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_x0: float,
    z_x1: float,
    *,
    overwrite: bool = False,
) -> None:
    nx, ny = grid.shape
    ix0 = max(0, int(np.ceil((x0 - ox) / res - 0.5 - 1e-9)))
    ix1 = min(nx, int(np.floor((x1 - ox) / res - 0.5 + 1e-9)) + 1)
    iy0 = max(0, int(np.ceil((y0 - oy) / res - 0.5 - 1e-9)))
    iy1 = min(ny, int(np.floor((y1 - oy) / res - 0.5 + 1e-9)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    xc = ox + (np.arange(ix0, ix1, dtype=np.float32) + 0.5) * res
    t = np.clip((xc - x0) / max(x1 - x0, 1e-6), 0.0, 1.0)
    z_col = z_x0 + (z_x1 - z_x0) * t
    if overwrite:
        grid[ix0:ix1, iy0:iy1] = z_col[:, None]
    else:
        grid[ix0:ix1, iy0:iy1] = np.maximum(grid[ix0:ix1, iy0:iy1], z_col[:, None])


def _build_smooth_slope(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    height_grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    mid0: float,
    mid1: float,
    ty0: float,
    ty1: float,
    crest_z: float,
    slab_bot: float,
    rgba: tuple[float, float, float, float],
    friction: float,
    wedge_idx: int,
) -> int:
    if abs(crest_z) < 1e-4:
        _add_box_geom(body, mid0, mid1, ty0, ty1, slab_bot, 0.0, rgba, friction)
        _rasterize_box(height_grid, ox, oy, res, mid0, mid1, ty0, ty1, 0.0)
        return wedge_idx

    ramp_len = 2.0
    r1_end = mid0 + ramp_len
    r2_start = mid1 - ramp_len
    z_bot = min(0.0, crest_z) - 0.35

    _add_wedge_mesh(
        spec, body, f"ssr_slope_{wedge_idx}", mid0, r1_end, ty0, ty1, z_bot, 0.0, crest_z, rgba, friction
    )
    wedge_idx += 1
    _rasterize_ramp_x(height_grid, ox, oy, res, mid0, r1_end, ty0, ty1, 0.0, crest_z, overwrite=True)

    _add_box_geom(body, r1_end, r2_start, ty0, ty1, z_bot, crest_z, rgba, friction)
    _rasterize_box(height_grid, ox, oy, res, r1_end, r2_start, ty0, ty1, crest_z, overwrite=True)

    _add_wedge_mesh(
        spec, body, f"ssr_slope_{wedge_idx}", r2_start, mid1, ty0, ty1, z_bot, crest_z, 0.0, rgba, friction
    )
    wedge_idx += 1
    _rasterize_ramp_x(height_grid, ox, oy, res, r2_start, mid1, ty0, ty1, crest_z, 0.0, overwrite=True)
    return wedge_idx


def _build_rough_slope(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    height_grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    mid0: float,
    mid1: float,
    ty0: float,
    ty1: float,
    crest_z: float,
    amp: float,
    rgba: tuple[float, float, float, float],
    friction: float,
    rng: np.random.Generator,
    wedge_idx: int,
) -> int:
    # Grid-aligned convex 8-vertex tilted wedge patches on ramps and boxes on crest (multiples of 0.025 m).
    ramp_len = 2.0
    r1_end = mid0 + ramp_len
    r2_start = mid1 - ramp_len
    z_bot = min(0.0, crest_z) - amp - 0.35

    n_ramp_x = 5  # 2.0 / 5 = 0.40 m (16 * 0.025 m)
    n_crest_x = 4  # 1.3 / 4 = 0.325 m (13 * 0.025 m)
    n_y = 8  # 4.0 / 8 = 0.50 m (20 * 0.025 m)
    dy = (ty1 - ty0) / n_y
    ramp_dx = ramp_len / n_ramp_x
    flat_slope = abs(crest_z) < 1e-4

    def _emit_ramp_section(x_start: float, z_start: float, z_end: float) -> None:
        nonlocal wedge_idx
        for ix in range(n_ramp_x):
            bx0 = x_start + ix * ramp_dx
            bx1 = bx0 + ramp_dx
            bz0 = _lerp(z_start, z_end, ix / n_ramp_x)
            bz1 = _lerp(z_start, z_end, (ix + 1) / n_ramp_x)
            for iy in range(n_y):
                by0 = ty0 + iy * dy
                by1 = by0 + dy
                dz = float(rng.uniform(-amp, amp))
                z0, z1 = bz0 + dz, bz1 + dz
                if flat_slope:
                    _add_box_geom(body, bx0, bx1, by0, by1, z_bot, z0, rgba, friction)
                    _rasterize_box(height_grid, ox, oy, res, bx0, bx1, by0, by1, z0, overwrite=True)
                else:
                    _add_wedge_mesh(
                        spec, body, f"ssr_slope_{wedge_idx}", bx0, bx1, by0, by1, z_bot, z0, z1, rgba, friction
                    )
                    wedge_idx += 1
                    _rasterize_ramp_x(
                        height_grid, ox, oy, res, bx0, bx1, by0, by1, z0, z1, overwrite=True
                    )

    _emit_ramp_section(mid0, 0.0, crest_z)

    crest_dx = (r2_start - r1_end) / n_crest_x
    for ix in range(n_crest_x):
        bx0 = r1_end + ix * crest_dx
        bx1 = bx0 + crest_dx
        for iy in range(n_y):
            by0 = ty0 + iy * dy
            by1 = by0 + dy
            z_top = crest_z + float(rng.uniform(-amp, amp))
            _add_box_geom(body, bx0, bx1, by0, by1, z_bot, z_top, rgba, friction)
            _rasterize_box(height_grid, ox, oy, res, bx0, bx1, by0, by1, z_top, overwrite=True)

    _emit_ramp_section(r2_start, crest_z, 0.0)
    return wedge_idx


def _build_stairs(
    body: mujoco.MjsBody,
    height_grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    mid0: float,
    mid1: float,
    ty0: float,
    ty1: float,
    tread: float,
    rise: float,
    slab_bot: float,
    rgba: tuple[float, float, float, float],
    friction: float,
    *,
    down_first: bool,
) -> None:
    n_steps = max(1, min(6, int(np.floor((mid1 - mid0 - 0.9) / (2.0 * tread)))))
    sign = -1.0 if down_first else 1.0

    def _emit_step(x0: float, x1: float, z_top: float) -> None:
        z_bot = (z_top - 0.35) if down_first else slab_bot
        _add_box_geom(body, x0, x1, ty0, ty1, z_bot, z_top, rgba, friction)
        _rasterize_box(height_grid, ox, oy, res, x0, x1, ty0, ty1, z_top, overwrite=down_first)

    x_cur = mid0
    for s in range(n_steps):
        _emit_step(x_cur, x_cur + tread, sign * (s + 1) * rise)
        x_cur += tread

    x_return = mid1 - n_steps * tread
    _emit_step(x_cur, x_return, sign * n_steps * rise)

    x_cur = x_return
    for s in range(n_steps):
        _emit_step(x_cur, x_cur + tread, sign * (n_steps - 1 - s) * rise)
        x_cur += tread


def generate_ssr_terrain(spec: mujoco.MjSpec, cfg: SsrTerrainCfg) -> GeneratedTerrain:
    """Populate `spec` with the 7-column x 20-level SSR terrain and rasterize its 2.5cm heightfield."""
    rng = np.random.default_rng(cfg.seed)
    res = cfg.height_resolution

    total_len = cfg.num_rows * cfg.tile_length
    total_wid = cfg.num_cols * cfg.tile_width
    atlas_x0 = -0.5 * total_len
    atlas_y0 = -0.5 * total_wid

    full_x0 = atlas_x0 - cfg.border_width
    full_x1 = atlas_x0 + total_len + cfg.border_width
    full_y0 = atlas_y0 - cfg.border_width
    full_y1 = atlas_y0 + total_wid + cfg.border_width

    nx = int(np.ceil((full_x1 - full_x0) / res))
    ny = int(np.ceil((full_y1 - full_y0) / res))
    height_grid = np.full((nx, ny), cfg.floor_depth, dtype=np.float32)

    terrain_body = None
    for b in spec.worldbody.bodies:
        if b.name == "ssr_terrain":
            terrain_body = b
            break
    if terrain_body is None:
        terrain_body = spec.worldbody.add_body(name="ssr_terrain", pos=[0.0, 0.0, 0.0])

    # Disable and lower any pre-existing default plane so recessed terrains remain collision-free at z=0.
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.pos = [0.0, 0.0, cfg.floor_depth]
            g.contype = 0
            g.conaffinity = 0
            g.rgba = [0.0, 0.0, 0.0, 0.0]
            g.group = 5

    # Surrounding flat border strips at z = 0.0 (thickness 0.25 m)
    border_rgba = _TERRAIN_COLORS["border"]
    for bx0, bx1, by0, by1 in (
        (full_x0, atlas_x0, full_y0, full_y1),
        (atlas_x0 + total_len, full_x1, full_y0, full_y1),
        (atlas_x0, atlas_x0 + total_len, full_y0, atlas_y0),
        (atlas_x0, atlas_x0 + total_len, atlas_y0 + total_wid, full_y1),
    ):
        _add_box_geom(terrain_body, bx0, bx1, by0, by1, -0.25, 0.0, border_rgba, cfg.friction)
        _rasterize_box(height_grid, full_x0, full_y0, res, bx0, bx1, by0, by1, 0.0)

    tile_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
    tile_bounds = np.zeros((cfg.num_rows, cfg.num_cols, 4), dtype=np.float32)
    tile_terrain_type = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.int64)
    tile_is_slope = np.zeros((cfg.num_rows, cfg.num_cols), dtype=bool)
    tile_gap_ref_z = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.float32)

    floor = cfg.floor_depth
    slab_bot = -0.35
    wedge_idx = 0

    for row in range(cfg.num_rows):
        difficulty = row / max(1, cfg.num_rows - 1)
        for col, col_name in enumerate(TERRAIN_COLUMNS):
            tname = TERRAIN_COLUMN_TO_TYPE[col_name]
            type_idx = TERRAIN_TYPE_TO_ID[tname]
            rgba = _TERRAIN_COLORS[tname]

            tx0 = atlas_x0 + row * cfg.tile_length
            tx1 = tx0 + cfg.tile_length
            ty0 = atlas_y0 + col * cfg.tile_width
            ty1 = ty0 + cfg.tile_width

            tile_origins[row, col] = [
                tx0 + 0.5 * cfg.start_pad_length,
                0.5 * (ty0 + ty1),
                0.0,
            ]
            tile_bounds[row, col] = [tx0, tx1, ty0, ty1]
            tile_terrain_type[row, col] = type_idx
            tile_is_slope[row, col] = tname == "slope"
            tile_gap_ref_z[row, col] = 0.0

            # Every tile starts and ends with flat pads at z = 0.0
            sx1 = tx0 + cfg.start_pad_length
            ex0 = tx1 - cfg.end_pad_length
            _add_box_geom(terrain_body, tx0, sx1, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
            _rasterize_box(height_grid, full_x0, full_y0, res, tx0, sx1, ty0, ty1, 0.0)
            _add_box_geom(terrain_body, ex0, tx1, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
            _rasterize_box(height_grid, full_x0, full_y0, res, ex0, tx1, ty0, ty1, 0.0)

            mid0, mid1 = sx1, ex0  # active 5.3 m obstacle span
            if col_name == "slope_smooth":
                deg = _lerp(cfg.slope_deg_range[0], cfg.slope_deg_range[1], difficulty)
                crest_z = 2.0 * np.tan(np.deg2rad(deg))
                wedge_idx = _build_smooth_slope(
                    spec,
                    terrain_body,
                    height_grid,
                    full_x0,
                    full_y0,
                    res,
                    mid0,
                    mid1,
                    ty0,
                    ty1,
                    crest_z,
                    slab_bot,
                    rgba,
                    cfg.friction,
                    wedge_idx,
                )

            elif col_name == "slope_rough":
                deg = _lerp(cfg.slope_deg_range[0], cfg.slope_deg_range[1], difficulty)
                crest_z = -2.0 * np.tan(np.deg2rad(deg))
                amp = _lerp(
                    cfg.slope_roughness_range[0],
                    cfg.slope_roughness_range[1],
                    difficulty,
                )
                wedge_idx = _build_rough_slope(
                    spec,
                    terrain_body,
                    height_grid,
                    full_x0,
                    full_y0,
                    res,
                    mid0,
                    mid1,
                    ty0,
                    ty1,
                    crest_z,
                    amp,
                    rgba,
                    cfg.friction,
                    rng,
                    wedge_idx,
                )

            elif col_name in ("stairs_up", "stairs_down"):
                tread = _lerp(cfg.stairs_length_range[0], cfg.stairs_length_range[1], difficulty)
                rise = _lerp(cfg.stairs_height_range[0], cfg.stairs_height_range[1], difficulty)
                _build_stairs(
                    terrain_body,
                    height_grid,
                    full_x0,
                    full_y0,
                    res,
                    mid0,
                    mid1,
                    ty0,
                    ty1,
                    tread,
                    rise,
                    slab_bot,
                    rgba,
                    cfg.friction,
                    down_first=(col_name == "stairs_down"),
                )

            elif col_name == "discrete":
                max_h = _lerp(cfg.discrete_height_range[0], cfg.discrete_height_range[1], difficulty)
                patch = 0.50
                nx_b = int(round((mid1 - mid0) / patch))
                ny_b = int(round((ty1 - ty0) / patch))
                dx = (mid1 - mid0) / nx_b
                dy = (ty1 - ty0) / ny_b
                for ix in range(nx_b):
                    for iy in range(ny_b):
                        bx0 = mid0 + ix * dx
                        bx1 = bx0 + dx
                        by0 = ty0 + iy * dy
                        by1 = by0 + dy
                        z_top = float(rng.uniform(-0.5 * max_h, 0.5 * max_h))
                        z_bot = min(floor, z_top - 0.25)
                        _add_box_geom(
                            terrain_body, bx0, bx1, by0, by1, z_bot, z_top, rgba, cfg.friction
                        )
                        _rasterize_box(
                            height_grid, full_x0, full_y0, res, bx0, bx1, by0, by1, z_top
                        )

            elif col_name == "gap":
                gap_w = _lerp(cfg.gap_width_range[0], cfg.gap_width_range[1], difficulty)
                gap_d = _lerp(cfg.gap_depth_range[0], cfg.gap_depth_range[1], difficulty)
                g1_x0 = mid0 + 0.65
                g1_x1 = g1_x0 + gap_w
                g2_x0 = mid1 - 0.65 - gap_w
                g2_x1 = mid1 - 0.65
                pit_rgba = _TERRAIN_COLORS["border"]

                for gx0, gx1 in ((mid0, g1_x0), (g1_x1, g2_x0), (g2_x1, mid1)):
                    _add_box_geom(
                        terrain_body, gx0, gx1, ty0, ty1, -gap_d - 0.25, 0.0, rgba, cfg.friction
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, gx0, gx1, ty0, ty1, 0.0
                    )
                for px0, px1 in ((g1_x0, g1_x1), (g2_x0, g2_x1)):
                    _add_box_geom(
                        terrain_body,
                        px0,
                        px1,
                        ty0,
                        ty1,
                        -gap_d - 0.25,
                        -gap_d,
                        pit_rgba,
                        cfg.friction,
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, px0, px1, ty0, ty1, -gap_d, overwrite=True
                    )

            elif col_name == "platform":
                plat_h = _lerp(
                    cfg.platform_height_range[0], cfg.platform_height_range[1], difficulty
                )
                p_x0 = mid0 + 0.8
                p_x1 = mid1 - 0.8
                _add_box_geom(terrain_body, mid0, p_x0, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
                _rasterize_box(height_grid, full_x0, full_y0, res, mid0, p_x0, ty0, ty1, 0.0)
                _add_box_geom(terrain_body, p_x1, mid1, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
                _rasterize_box(height_grid, full_x0, full_y0, res, p_x1, mid1, ty0, ty1, 0.0)
                _add_box_geom(terrain_body, p_x0, p_x1, ty0, ty1, slab_bot, plat_h, rgba, cfg.friction)
                _rasterize_box(height_grid, full_x0, full_y0, res, p_x0, p_x1, ty0, ty1, plat_h)

    return GeneratedTerrain(
        height_grid=height_grid,
        origin_xy=(full_x0, full_y0),
        resolution=res,
        tile_origins=tile_origins,
        tile_bounds=tile_bounds,
        tile_terrain_type=tile_terrain_type,
        tile_is_slope=tile_is_slope,
        tile_gap_ref_z=tile_gap_ref_z,
        world_bounds=(full_x0, full_x1, full_y0, full_y1),
        column_names=TERRAIN_COLUMNS,
    )


def build_terrain_trimesh(mj_model: mujoco.MjModel) -> trimesh.Trimesh:
    """Concatenate all static terrain geoms into one world-space triangle mesh for Warp ray-casting."""
    data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data)

    meshes: list[trimesh.Trimesh] = []
    for idx in np.flatnonzero(mj_model.geom_group == TERRAIN_GEOM_GROUP):
        gtype = mj_model.geom_type[idx]
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=2.0 * mj_model.geom_size[idx])
        elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = mj_model.geom_dataid[idx]
            vadr, vnum = mj_model.mesh_vertadr[mid], mj_model.mesh_vertnum[mid]
            fadr, fnum = mj_model.mesh_faceadr[mid], mj_model.mesh_facenum[mid]
            mesh = trimesh.Trimesh(
                vertices=mj_model.mesh_vert[vadr : vadr + vnum],
                faces=mj_model.mesh_face[fadr : fadr + fnum],
                process=False,
            )
        else:
            raise ValueError(f"Unsupported terrain geom type {gtype} at geom {idx}")
        tf = np.eye(4)
        tf[:3, :3] = data.geom_xmat[idx].reshape(3, 3)
        tf[:3, 3] = data.geom_xpos[idx]
        meshes.append(mesh.apply_transform(tf))

    if not meshes:
        # Fallback for plane-only unit tests (synthesize a thin box slab at plane z)
        plane_ids = np.flatnonzero(mj_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        if len(plane_ids) > 0:
            pid = int(plane_ids[0])
            pz = float(data.geom_xpos[pid, 2])
            slab = trimesh.creation.box(extents=[40.0, 40.0, 0.1])
            slab.apply_translation([0.0, 0.0, pz - 0.05])
            return slab
        raise ValueError("No terrain geometry found in MuJoCo model")
    return trimesh.util.concatenate(meshes)
