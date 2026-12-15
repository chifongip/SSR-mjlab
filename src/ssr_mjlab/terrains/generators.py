"""Procedural 5-terrain x 20-level MuJoCo geometry & 2.5cm height rasterizer for SSR."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh

from ssr_mjlab.terrains.config import (
    TERRAIN_GEOM_GROUP,
    TERRAIN_TYPES,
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
    # Build a closed 8-vertex hexahedral wedge so contacts are smooth analytic planes.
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
    grid[ix0:ix1, iy0:iy1] = np.maximum(grid[ix0:ix1, iy0:iy1], z_col[:, None])


def generate_ssr_terrain(spec: mujoco.MjSpec, cfg: SsrTerrainCfg) -> GeneratedTerrain:
    """Populate `spec` with the 5x20 SSR curriculum terrain and rasterize its 2.5cm heightfield."""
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

    # Disable and lower any pre-existing default plane (including child bodies like 'terrain')
    # so Gap trenches, Discrete recesses, and Downhill slopes remain open and collision-free at z=0.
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
        _add_box_geom(
            terrain_body, bx0, bx1, by0, by1, -0.25, 0.0, border_rgba, cfg.friction
        )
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
        for col in range(cfg.num_cols):
            type_idx = col % len(TERRAIN_TYPES)
            tname = TERRAIN_TYPES[type_idx]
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
            if tname == "slope":
                deg = _lerp(cfg.slope_deg_range[0], cfg.slope_deg_range[1], difficulty)
                sign = 1.0 if (col // len(TERRAIN_TYPES)) % 2 == 0 else -1.0
                ramp_len = 2.0
                crest_z = sign * ramp_len * np.tan(np.deg2rad(deg))
                if abs(crest_z) < 1e-4:
                    _add_box_geom(
                        terrain_body, mid0, mid1, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, mid0, mid1, ty0, ty1, 0.0
                    )
                else:
                    r1_end = mid0 + ramp_len
                    r2_start = mid1 - ramp_len
                    z_bot = min(0.0, crest_z) - 0.35
                    _add_wedge_mesh(
                        spec,
                        terrain_body,
                        f"ssr_slope_{wedge_idx}",
                        mid0,
                        r1_end,
                        ty0,
                        ty1,
                        z_bot,
                        0.0,
                        crest_z,
                        rgba,
                        cfg.friction,
                    )
                    wedge_idx += 1
                    _rasterize_ramp_x(
                        height_grid, full_x0, full_y0, res, mid0, r1_end, ty0, ty1, 0.0, crest_z
                    )
                    _add_box_geom(
                        terrain_body,
                        r1_end,
                        r2_start,
                        ty0,
                        ty1,
                        z_bot,
                        crest_z,
                        rgba,
                        cfg.friction,
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, r1_end, r2_start, ty0, ty1, crest_z
                    )
                    _add_wedge_mesh(
                        spec,
                        terrain_body,
                        f"ssr_slope_{wedge_idx}",
                        r2_start,
                        mid1,
                        ty0,
                        ty1,
                        z_bot,
                        crest_z,
                        0.0,
                        rgba,
                        cfg.friction,
                    )
                    wedge_idx += 1
                    _rasterize_ramp_x(
                        height_grid, full_x0, full_y0, res, r2_start, mid1, ty0, ty1, crest_z, 0.0
                    )

            elif tname == "stairs":
                tread = _lerp(cfg.stairs_length_range[0], cfg.stairs_length_range[1], difficulty)
                rise = _lerp(cfg.stairs_height_range[0], cfg.stairs_height_range[1], difficulty)
                n_steps = max(1, min(6, int(np.floor((mid1 - mid0 - 0.9) / (2.0 * tread)))))
                x_cur = mid0
                # Ascending steps
                for s in range(n_steps):
                    z_top = (s + 1) * rise
                    _add_box_geom(
                        terrain_body, x_cur, x_cur + tread, ty0, ty1, slab_bot, z_top, rgba, cfg.friction
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, x_cur, x_cur + tread, ty0, ty1, z_top
                    )
                    x_cur += tread
                # Top landing
                x_down_start = mid1 - n_steps * tread
                top_z = n_steps * rise
                _add_box_geom(
                    terrain_body, x_cur, x_down_start, ty0, ty1, slab_bot, top_z, rgba, cfg.friction
                )
                _rasterize_box(
                    height_grid, full_x0, full_y0, res, x_cur, x_down_start, ty0, ty1, top_z
                )
                # Descending steps
                x_cur = x_down_start
                for s in range(n_steps):
                    z_top = (n_steps - 1 - s) * rise
                    z_top = max(0.0, z_top)
                    _add_box_geom(
                        terrain_body, x_cur, x_cur + tread, ty0, ty1, slab_bot, z_top, rgba, cfg.friction
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, x_cur, x_cur + tread, ty0, ty1, z_top
                    )
                    x_cur += tread

            elif tname == "discrete":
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
                        # Table 3: Discrete obstacle height in [0.05, 0.20] m (peak-to-peak <= max_h)
                        z_top = float(rng.uniform(-0.5 * max_h, 0.5 * max_h))
                        z_bot = min(floor, z_top - 0.25)
                        _add_box_geom(
                            terrain_body, bx0, bx1, by0, by1, z_bot, z_top, rgba, cfg.friction
                        )
                        _rasterize_box(
                            height_grid, full_x0, full_y0, res, bx0, bx1, by0, by1, z_top
                        )

            elif tname == "gap":
                gap_w = _lerp(cfg.gap_width_range[0], cfg.gap_width_range[1], difficulty)
                gap_d = _lerp(cfg.gap_depth_range[0], cfg.gap_depth_range[1], difficulty)
                # Two gaps separated by a central landing bridge
                g1_x0 = mid0 + 0.65
                g1_x1 = g1_x0 + gap_w
                g2_x0 = mid1 - 0.65 - gap_w
                g2_x1 = mid1 - 0.65
                pit_rgba = _TERRAIN_COLORS["border"]

                # Solid ground segments before gap 1, between gap 1 & gap 2, after gap 2
                for gx0, gx1 in ((mid0, g1_x0), (g1_x1, g2_x0), (g2_x1, mid1)):
                    _add_box_geom(
                        terrain_body, gx0, gx1, ty0, ty1, -gap_d - 0.25, 0.0, rgba, cfg.friction
                    )
                    _rasterize_box(
                        height_grid, full_x0, full_y0, res, gx0, gx1, ty0, ty1, 0.0
                    )
                # Recessed pit bottoms (solid box below -gap_d)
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

            elif tname == "platform":
                plat_h = _lerp(
                    cfg.platform_height_range[0], cfg.platform_height_range[1], difficulty
                )
                p_x0 = mid0 + 0.8
                p_x1 = mid1 - 0.8
                # Approach & exit flat segments
                _add_box_geom(terrain_body, mid0, p_x0, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
                _rasterize_box(height_grid, full_x0, full_y0, res, mid0, p_x0, ty0, ty1, 0.0)
                _add_box_geom(terrain_body, p_x1, mid1, ty0, ty1, slab_bot, 0.0, rgba, cfg.friction)
                _rasterize_box(height_grid, full_x0, full_y0, res, p_x1, mid1, ty0, ty1, 0.0)
                # Raised platform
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
