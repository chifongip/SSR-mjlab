"""Procedural 7-column x 20-level MuJoCo geometry & 2.5cm height rasterizer for SSR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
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


def _sample_rough_noise(
    xs: np.ndarray,
    ys: np.ndarray,
    mid0: float,
    mid1: float,
    ty0: float,
    ty1: float,
    amp: float,
    noise_scale: float,
    edge_taper: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample bounded [-amp, +amp] continuous terrain noise with seamless X-boundary taper."""
    nrow = len(ys)
    ncol = len(xs)
    if amp <= 0.0:
        return np.zeros((nrow, ncol), dtype=np.float64)

    span_x = mid1 - mid0
    span_y = ty1 - ty0
    dx = span_x / max(1, ncol - 1)
    dy = span_y / max(1, nrow - 1)

    if noise_scale <= max(dx, dy) + 1e-9:
        noise = rng.uniform(-amp, amp, size=(nrow, ncol))
    else:
        cn_x = max(2, int(round(span_x / noise_scale)) + 1)
        cn_y = max(2, int(round(span_y / noise_scale)) + 1)
        coarse = rng.uniform(-amp, amp, size=(cn_y, cn_x))

        ux = np.clip((xs - mid0) / max(span_x, 1e-9) * (cn_x - 1), 0.0, cn_x - 1 - 1e-12)
        uy = np.clip((ys - ty0) / max(span_y, 1e-9) * (cn_y - 1), 0.0, cn_y - 1 - 1e-12)
        ix = np.floor(ux).astype(np.int64)
        iy = np.floor(uy).astype(np.int64)
        wx = (ux - ix)[None, :]
        wy = (uy - iy)[:, None]

        c00 = coarse[iy[:, None], ix[None, :]]
        c10 = coarse[iy[:, None], ix[None, :] + 1]
        c01 = coarse[iy[:, None] + 1, ix[None, :]]
        c11 = coarse[iy[:, None] + 1, ix[None, :] + 1]
        noise = (1.0 - wy) * ((1.0 - wx) * c00 + wx * c10) + wy * (
            (1.0 - wx) * c01 + wx * c11
        )

    if edge_taper > 0.0:
        taper_x = np.clip(np.minimum(xs - mid0, mid1 - xs) / edge_taper, 0.0, 1.0)
        noise = noise * taper_x[None, :]
    return noise


def _rasterize_hfield(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_verts: np.ndarray,
) -> None:
    """Rasterize a MuJoCo hfield (nrow, ncol) into `grid` using exact (0,0)-(1,1) triangulation."""
    nx, ny = grid.shape
    ix0 = max(0, int(np.ceil((x0 - ox) / res - 0.5 - 1e-9)))
    ix1 = min(nx, int(np.floor((x1 - ox) / res - 0.5 + 1e-9)) + 1)
    iy0 = max(0, int(np.ceil((y0 - oy) / res - 0.5 - 1e-9)))
    iy1 = min(ny, int(np.floor((y1 - oy) / res - 0.5 + 1e-9)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return

    nrow, ncol = z_verts.shape
    dx = (x1 - x0) / max(1, ncol - 1)
    dy = (y1 - y0) / max(1, nrow - 1)

    xc = ox + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * res
    yc = oy + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * res
    fx = np.clip((xc - x0) / dx, 0.0, ncol - 1 - 1e-9)
    fy = np.clip((yc - y0) / dy, 0.0, nrow - 1 - 1e-9)
    c = np.floor(fx).astype(np.int64)
    r = np.floor(fy).astype(np.int64)
    u = (fx - c)[:, None]
    v = (fy - r)[None, :]

    h00 = z_verts[r[None, :], c[:, None]]
    h10 = z_verts[r[None, :], c[:, None] + 1]
    h01 = z_verts[r[None, :] + 1, c[:, None]]
    h11 = z_verts[r[None, :] + 1, c[:, None] + 1]
    z_tri = np.where(
        u >= v,
        h00 + u * (h10 - h00) + v * (h11 - h10),
        h00 + v * (h01 - h00) + u * (h11 - h01),
    )
    grid[ix0:ix1, iy0:iy1] = z_tri.astype(np.float32)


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
    grid_spacing: float,
    noise_scale: float,
    edge_taper: float,
    rgba: tuple[float, float, float, float],
    friction: float,
    rng: np.random.Generator,
    hfield_name: str,
) -> None:
    """Build a continuous rough slope using a native MuJoCo mjGEOM_HFIELD."""
    span_x = mid1 - mid0
    span_y = ty1 - ty0
    ncol = max(2, int(round(span_x / grid_spacing)) + 1)
    nrow = max(2, int(round(span_y / grid_spacing)) + 1)
    xs = np.linspace(mid0, mid1, ncol, dtype=np.float64)
    ys = np.linspace(ty0, ty1, nrow, dtype=np.float64)

    ramp_len = min(2.0, 0.5 * span_x)
    t_in = np.clip((xs - mid0) / max(ramp_len, 1e-6), 0.0, 1.0)
    t_out = np.clip((mid1 - xs) / max(ramp_len, 1e-6), 0.0, 1.0)
    z_profile = crest_z * np.minimum(t_in, t_out)

    noise = _sample_rough_noise(
        xs, ys, mid0, mid1, ty0, ty1, amp, noise_scale, edge_taper, rng
    )
    z_world = z_profile[None, :] + noise

    z_min = float(z_world.min())
    z_max = float(z_world.max())
    z_diff = z_max - z_min
    if z_diff <= 1e-6:
        z_span = 1e-3
        z_norm_f32 = np.zeros((nrow, ncol), dtype=np.float32)
    else:
        z_span = z_diff
        z_norm_f32 = np.clip((z_world - z_min) / z_span, 0.0, 1.0).astype(np.float32)

    spec.add_hfield(
        name=hfield_name,
        nrow=nrow,
        ncol=ncol,
        size=[0.5 * span_x, 0.5 * span_y, z_span, 0.35],
        userdata=z_norm_f32.ravel().tolist(),
    )
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname=hfield_name,
        pos=[0.5 * (mid0 + mid1), 0.5 * (ty0 + ty1), z_min],
        rgba=list(rgba),
        contype=0,
        conaffinity=1,
        group=TERRAIN_GEOM_GROUP,
        friction=[friction, 0.005, 0.0001],
    )
    z_verts = z_min + z_norm_f32.astype(np.float64) * z_span
    _rasterize_hfield(height_grid, ox, oy, res, mid0, mid1, ty0, ty1, z_verts)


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
                _build_rough_slope(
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
                    cfg.slope_rough_grid_spacing,
                    cfg.slope_rough_noise_scale,
                    cfg.slope_rough_edge_taper,
                    rgba,
                    cfg.friction,
                    rng,
                    f"ssr_rough_slope_r{row}",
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


def _hfield_to_trimesh(mj_model: mujoco.MjModel, geom_idx: int) -> trimesh.Trimesh:
    """Convert a MuJoCo mjGEOM_HFIELD into a local-frame solid trimesh matching mj_ray."""
    import trimesh

    hid = int(mj_model.geom_dataid[geom_idx])
    nrow = int(mj_model.hfield_nrow[hid])
    ncol = int(mj_model.hfield_ncol[hid])
    sx, sy, sz, base = [float(v) for v in mj_model.hfield_size[hid]]
    adr = int(mj_model.hfield_adr[hid])
    hdata = mj_model.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)

    x_arr = np.linspace(-sx, sx, ncol, dtype=np.float64)
    y_arr = np.linspace(-sy, sy, nrow, dtype=np.float64)
    xx, yy = np.meshgrid(x_arr, y_arr)
    zz = hdata.astype(np.float64) * sz
    top_verts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    ri, ci = np.mgrid[: nrow - 1, : ncol - 1]
    i0 = (ri * ncol + ci).ravel()
    top_faces = np.column_stack(
        [i0, i0 + 1, i0 + ncol + 1, i0, i0 + ncol + 1, i0 + ncol]
    ).reshape(-1, 3)

    # Close the 4 perimeter skirts down to z = -base with outward-facing CCW triangles.
    edge_bot = np.arange(0, ncol, dtype=np.int32)
    edge_right = np.arange(nrow, dtype=np.int32) * ncol + (ncol - 1)
    edge_top = (nrow - 1) * ncol + np.arange(ncol - 1, -1, -1, dtype=np.int32)
    edge_left = np.arange(nrow - 1, -1, -1, dtype=np.int32) * ncol
    ring_top = np.concatenate([edge_bot[:-1], edge_right[:-1], edge_top[:-1], edge_left[:-1]])

    n_top = nrow * ncol
    p_len = len(ring_top)
    bot_verts = top_verts[ring_top].copy()
    bot_verts[:, 2] = -base
    ring_bot = n_top + np.arange(p_len, dtype=np.int32)

    t0 = ring_top
    t1 = np.roll(ring_top, -1)
    b0 = ring_bot
    b1 = np.roll(ring_bot, -1)
    skirt_faces = np.column_stack([t0, b0, b1, t0, b1, t1]).reshape(-1, 3)

    vertices = np.vstack([top_verts, bot_verts])
    faces = np.vstack([top_faces, skirt_faces])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def build_terrain_trimesh(mj_model: mujoco.MjModel) -> trimesh.Trimesh:
    """Concatenate all static terrain geoms into one world-space triangle mesh for Warp ray-casting."""
    import trimesh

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
        elif gtype == mujoco.mjtGeom.mjGEOM_HFIELD:
            mesh = _hfield_to_trimesh(mj_model, int(idx))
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
