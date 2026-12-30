"""Terrain difficulty curriculum (Rudin et al. [53]) and Foothold activation gate."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ssr_mjlab.terrains.config import (
    DEFAULT_TERRAIN_PROPORTIONS,
    TERRAIN_COLUMN_TO_ID,
    TERRAIN_SUBTYPE_COLUMNS,
    TERRAIN_TYPES,
    assign_terrain_columns,
)
from ssr_mjlab.terrains.heights import TerrainHeightField


class SsrCurriculum:
    """Tracks per-env 20-level terrain assignments, Stage-2 unlock, and foothold gate."""

    def __init__(
        self,
        num_envs: int,
        heightfield: TerrainHeightField,
        device: torch.device | str,
        *,
        initial_max_level: int = 4,
        terrain_proportions: Sequence[float] = DEFAULT_TERRAIN_PROPORTIONS,
    ):
        self.num_envs = num_envs
        self.hf = heightfield
        self.device = torch.device(device)
        self.num_rows, self.num_cols, _ = heightfield.tile_origins.shape

        # Assign envs across the 7 terrain columns matching `terrain_proportions`
        self.terrain_cols = assign_terrain_columns(
            num_envs, terrain_proportions, device=self.device
        )
        init_hi = min(initial_max_level, self.num_rows)
        self.terrain_levels = torch.randint(
            0, init_hi, (num_envs,), device=self.device, dtype=torch.long
        )
        self.cleared_max_level = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.exited_terrain = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.spawn_x = torch.zeros(num_envs, device=self.device)
        self.spawn_dir = torch.ones(num_envs, device=self.device)
        self.expected_dist = torch.zeros(num_envs, device=self.device)

        # Permanently enabled once global mean terrain level > 2 (SSR Sec. 3.2)
        self.foothold_active: bool = False
        self.curriculum_enabled: bool = True
        self.spawn_y_jitter: float = 0.6
        self._refresh_tile_cache()

    def update_live_tile_metadata(
        self, root_xy: torch.Tensor, *, env_ids: torch.Tensor | None = None
    ) -> None:
        """Refresh active tile type/slope/gap metadata based on each robot's current XY."""
        if env_ids is None:
            t_type, is_slope, gap_ref_z = self.hf.query_tile_metadata(root_xy)
            self.terrain_types.copy_(t_type)
            self.is_slope.copy_(is_slope)
            self.gap_ref_z.copy_(gap_ref_z)
            self.exited_terrain.copy_(root_xy[:, 0] >= self.hf.atlas_x1)
            return
        if len(env_ids) == 0:
            return
        t_type, is_slope, gap_ref_z = self.hf.query_tile_metadata(root_xy)
        self.terrain_types[env_ids] = t_type
        self.is_slope[env_ids] = is_slope
        self.gap_ref_z[env_ids] = gap_ref_z
        self.exited_terrain[env_ids] = root_xy[:, 0] >= self.hf.atlas_x1

    @property
    def omnidirectional_mask(self) -> torch.Tensor:
        """Stage-2 Table 5 mask: active only after exiting terrain region or cleared on slope."""
        return self.exited_terrain | (self.cleared_max_level & self.is_slope)

    def accumulate_expected_distance(self, world_fwd_speed: torch.Tensor, dt: float) -> None:
        """Integrate commanded speed over time so mid-episode resamples do not skew demotion."""
        self.expected_dist += world_fwd_speed.abs() * dt

    def _refresh_tile_cache(self) -> None:
        self.terrain_types = self.hf.tile_terrain_type[
            self.terrain_levels, self.terrain_cols
        ]
        self.is_slope = self.hf.tile_is_slope[
            self.terrain_levels, self.terrain_cols
        ]
        self.gap_ref_z = self.hf.tile_gap_ref_z[
            self.terrain_levels, self.terrain_cols
        ]

    @property
    def mean_terrain_level(self) -> float:
        return float(self.terrain_levels.float().mean().item())

    def get_curriculum_stats(
        self, global_mean_level: float | None = None
    ) -> dict[str, float]:
        """Return structured curriculum statistics matching CReF-mjlab / MJLab logging."""
        levels = self.terrain_levels.float()
        max_level_idx = self.num_rows - 1
        stats: dict[str, float] = {
            "terrain_levels/mean": (
                float(global_mean_level)
                if global_mean_level is not None
                else float(levels.mean().item())
            ),
            "terrain_levels/max": float(levels.max().item()),
            "terrain_levels/max_level_frac": float(
                ((self.terrain_levels >= max_level_idx) | self.cleared_max_level)
                .float()
                .mean()
                .item()
            ),
            "foothold_active": float(self.foothold_active),
        }
        for tid, name in enumerate(TERRAIN_TYPES):
            mask = self.terrain_types == tid
            if mask.any():
                stats[f"terrain_levels/{name}"] = float(levels[mask].mean().item())
        for cname in TERRAIN_SUBTYPE_COLUMNS:
            cid = TERRAIN_COLUMN_TO_ID[cname]
            mask = self.terrain_cols == cid
            if mask.any():
                stats[f"terrain_levels/{cname}"] = float(levels[mask].mean().item())
        return stats

    def update_foothold_gate(self, global_mean_level: float) -> bool:
        """Permanently activate imagined foothold guidance once global_mean_level > 2."""
        if not self.foothold_active and global_mean_level > 2.0:
            self.foothold_active = True
        return self.foothold_active

    def get_spawn_origins(
        self,
        env_ids: torch.Tensor,
        *,
        world_fwd_speed: torch.Tensor | None = None,
        end_pad_length: float = 1.2,
    ) -> torch.Tensor:
        rows = self.terrain_levels[env_ids]
        cols = self.terrain_cols[env_ids]
        origins = self.hf.tile_origins[rows, cols].clone()
        self.spawn_dir[env_ids] = 1.0
        if world_fwd_speed is not None:
            is_slope_sub = self.hf.tile_is_slope[rows, cols]
            back_slope = is_slope_sub & (world_fwd_speed[env_ids] < 0.0)
            if back_slope.any():
                tx1 = self.hf.tile_bounds[rows, cols, 1]
                origins[:, 0] = torch.where(
                    back_slope, tx1 - 0.5 * float(end_pad_length), origins[:, 0]
                )
            self.spawn_dir[env_ids] = torch.where(back_slope, -1.0, 1.0)
        # Small transverse jitter on the 4m wide start pad to avoid identical trajectories
        if self.spawn_y_jitter > 0.0:
            origins[:, 1] += torch.empty(len(env_ids), device=self.device).uniform_(
                -self.spawn_y_jitter, self.spawn_y_jitter
            )
        self.spawn_x[env_ids] = origins[:, 0]
        self.expected_dist[env_ids] = 0.0
        self.exited_terrain[env_ids] = False
        return origins

    def update_on_reset(
        self,
        env_ids: torch.Tensor,
        root_x: torch.Tensor,
        world_fwd_speed: torch.Tensor,
        episode_elapsed_s: torch.Tensor,
        tile_length: float = 8.0,
    ) -> None:
        if not self.curriculum_enabled or len(env_ids) == 0:
            return
        # Signed progress along the episode's initial traversal direction (spawn_dir).
        raw_dx = root_x[env_ids] - self.spawn_x[env_ids]
        signed_dx = self.spawn_dir[env_ids] * raw_dx

        integrated = self.expected_dist[env_ids]
        fallback = world_fwd_speed[env_ids].abs() * episode_elapsed_s[env_ids]
        raw_expected = torch.where(integrated > 0.0, integrated, fallback)
        expected = raw_expected.clamp(min=1.0)

        promote = (signed_dx > 0.5 * tile_length) | self.exited_terrain[env_ids]
        demote = (signed_dx < 0.5 * expected) & (~promote) & (raw_expected > 0.5)

        levels = self.terrain_levels[env_ids]
        already_cleared = self.cleared_max_level[env_ids]
        next_levels = torch.where(promote, levels + 1, levels)
        next_levels = torch.where(demote, next_levels - 1, next_levels)

        newly_cleared = next_levels >= self.num_rows
        self.cleared_max_level[env_ids] |= newly_cleared
        # Envs that have cleared level 19 (either previously or now) sample uniformly across 0..19
        use_uniform = already_cleared | newly_cleared
        rand_levels = torch.randint(0, self.num_rows, (len(env_ids),), device=self.device)
        levels = torch.where(use_uniform, rand_levels, next_levels.clamp(0, self.num_rows - 1))

        self.terrain_levels[env_ids] = levels
        self._refresh_tile_cache()
