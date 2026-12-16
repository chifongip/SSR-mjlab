"""GPU-vectorized 2.5cm terrain heightfield queries and SSR support-deficiency evaluation."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import yaw_quat

from ssr_mjlab.terrains.config import (
    BASE_SCAN_SHAPE,
    BASE_SCAN_X_MAX,
    BASE_SCAN_X_MIN,
    BASE_SCAN_Y_MAX,
    BASE_SCAN_Y_MIN,
    FOOT_PATCH_SHAPE,
    FOOT_PATCH_X_MAX,
    FOOT_PATCH_X_MIN,
    FOOT_PATCH_Y_MAX,
    FOOT_PATCH_Y_MIN,
)
from ssr_mjlab.terrains.generators import GeneratedTerrain


def _build_local_grid(
    x0: float, x1: float, nx: int, y0: float, y1: float, ny: int, device: torch.device | str
) -> torch.Tensor:
    xs = torch.linspace(x0, x1, nx, device=device, dtype=torch.float32)
    ys = torch.linspace(y0, y1, ny, device=device, dtype=torch.float32)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def _quat_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    q = yaw_quat(quat_wxyz)
    w, x, y, z = q.unbind(dim=-1)
    return 2.0 * torch.atan2(z, w)


class TerrainHeightField:
    """Fast GPU height lookups for H^b_t (18x10), H^f_t (2x10x5), and Eq. (2) rho(p)."""

    def __init__(self, generated: GeneratedTerrain, device: torch.device | str):
        self.device = torch.device(device)
        self.grid = torch.from_numpy(generated.height_grid).to(
            device=self.device, dtype=torch.float32
        )
        self.origin_x, self.origin_y = float(generated.origin_xy[0]), float(generated.origin_xy[1])
        self.resolution = float(generated.resolution)

        self.tile_origins = torch.from_numpy(generated.tile_origins).to(self.device)
        self.tile_bounds = torch.from_numpy(generated.tile_bounds).to(self.device)
        self.tile_terrain_type = torch.from_numpy(generated.tile_terrain_type).to(self.device)
        self.tile_is_slope = torch.from_numpy(generated.tile_is_slope).to(self.device)
        self.tile_gap_ref_z = torch.from_numpy(generated.tile_gap_ref_z).to(self.device)
        self.world_bounds = generated.world_bounds
        self._atlas_x0 = float(generated.tile_bounds[0, 0, 0])
        self._atlas_x1 = float(generated.tile_bounds[-1, 0, 1])
        self._atlas_y0 = float(generated.tile_bounds[0, 0, 2])
        self._tile_length = float(generated.tile_bounds[0, 0, 1] - generated.tile_bounds[0, 0, 0])
        self._tile_width = float(generated.tile_bounds[0, 0, 3] - generated.tile_bounds[0, 0, 2])

        self.base_scan_offsets = _build_local_grid(
            BASE_SCAN_X_MIN,
            BASE_SCAN_X_MAX,
            BASE_SCAN_SHAPE[0],
            BASE_SCAN_Y_MIN,
            BASE_SCAN_Y_MAX,
            BASE_SCAN_SHAPE[1],
            self.device,
        )  # [180, 2]
        self.foot_patch_offsets = _build_local_grid(
            FOOT_PATCH_X_MIN,
            FOOT_PATCH_X_MAX,
            FOOT_PATCH_SHAPE[0],
            FOOT_PATCH_Y_MIN,
            FOOT_PATCH_Y_MAX,
            FOOT_PATCH_SHAPE[1],
            self.device,
        )  # [50, 2]

    @property
    def atlas_x1(self) -> float:
        """World +X boundary of the highest-difficulty terrain row."""
        return self._atlas_x1

    def query_tile_metadata(
        self, xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Look up `(terrain_type, is_slope, gap_ref_z)` for the tile containing each `(x, y)`."""
        num_rows, num_cols = self.tile_terrain_type.shape
        row = torch.floor((xy[:, 0] - self._atlas_x0) / max(self._tile_length, 1e-6)).long()
        col = torch.floor((xy[:, 1] - self._atlas_y0) / max(self._tile_width, 1e-6)).long()
        row = row.clamp(0, num_rows - 1)
        col = col.clamp(0, num_cols - 1)
        return (
            self.tile_terrain_type[row, col],
            self.tile_is_slope[row, col],
            self.tile_gap_ref_z[row, col],
        )

    def sample_world(self, xy: torch.Tensor) -> torch.Tensor:
        """Sample terrain height at arbitrary world XY coordinates (nearest 2.5cm cell)."""
        ix = torch.floor((xy[..., 0] - self.origin_x) / self.resolution).long()
        iy = torch.floor((xy[..., 1] - self.origin_y) / self.resolution).long()
        ix = ix.clamp(0, self.grid.shape[0] - 1)
        iy = iy.clamp(0, self.grid.shape[1] - 1)
        return self.grid[ix, iy]

    def sample_base_heightmap(
        self, root_pos: torch.Tensor, root_quat_wxyz: torch.Tensor
    ) -> torch.Tensor:
        """Return base-centric heightmap H^b_t of shape [N, 18, 10] (z_base - z_terrain)."""
        yaw = _quat_yaw(root_quat_wxyz)  # [N]
        cos_y = torch.cos(yaw)[:, None]
        sin_y = torch.sin(yaw)[:, None]
        dx = self.base_scan_offsets[None, :, 0]
        dy = self.base_scan_offsets[None, :, 1]
        wx = root_pos[:, 0:1] + cos_y * dx - sin_y * dy
        wy = root_pos[:, 1:2] + sin_y * dx + cos_y * dy
        z_ter = self.sample_world(torch.stack([wx, wy], dim=-1))
        rel = root_pos[:, 2:3] - z_ter
        return rel.view(-1, BASE_SCAN_SHAPE[0], BASE_SCAN_SHAPE[1])

    def sample_foot_heightmaps(
        self, foot_pos: torch.Tensor, foot_quat_wxyz: torch.Tensor
    ) -> torch.Tensor:
        """Return foot heightmaps H^f_t of shape [N, 2, 10, 5] (z_foot - z_terrain)."""
        yaw = _quat_yaw(foot_quat_wxyz)  # [N, 2]
        cos_y = torch.cos(yaw)[..., None]
        sin_y = torch.sin(yaw)[..., None]
        dx = self.foot_patch_offsets[None, None, :, 0]
        dy = self.foot_patch_offsets[None, None, :, 1]
        wx = foot_pos[..., 0:1] + cos_y * dx - sin_y * dy
        wy = foot_pos[..., 1:2] + sin_y * dx + cos_y * dy
        z_ter = self.sample_world(torch.stack([wx, wy], dim=-1))
        rel = foot_pos[..., 2:3] - z_ter
        return rel.view(-1, foot_pos.shape[1], FOOT_PATCH_SHAPE[0], FOOT_PATCH_SHAPE[1])

    def compute_support_deficiency(
        self,
        points_xy: torch.Tensor,
        foot_yaw: torch.Tensor,
        sole_z: torch.Tensor | None = None,
        eps_h: float = 0.03,
    ) -> torch.Tensor:
        """Compute Eq. (2) support deficiency rho(p) in [0, 1] over 22.5cm x 10cm sole patch.

        Args:
            points_xy: Foothold center(s) in world frame, shape [..., 2].
            foot_yaw: Foot heading yaw in world frame, shape [...] matching leading dims of points_xy.
            sole_z: Known sole z height for stance feet (shape [...]), or None for imagined
                pre-contact footholds where h^f(p) = max_k h_k(p).
            eps_h: Support height tolerance threshold in meters (default 0.03 m).
        """
        cos_y = torch.cos(foot_yaw)[..., None]
        sin_y = torch.sin(foot_yaw)[..., None]
        dx = self.foot_patch_offsets[..., 0]  # [50]
        dy = self.foot_patch_offsets[..., 1]  # [50]
        shape_broadcast = (1,) * foot_yaw.ndim + (50,)
        dx_b = dx.view(shape_broadcast)
        dy_b = dy.view(shape_broadcast)

        wx = points_xy[..., 0:1] + cos_y * dx_b - sin_y * dy_b
        wy = points_xy[..., 1:2] + sin_y * dx_b + cos_y * dy_b
        h_k = self.sample_world(torch.stack([wx, wy], dim=-1))  # [..., 50]

        if sole_z is None:
            h_f = h_k.max(dim=-1, keepdim=True).values
        else:
            h_f = sole_z.unsqueeze(-1)
        supported = ((h_f - h_k) < eps_h).to(torch.float32)
        return 1.0 - supported.mean(dim=-1)
