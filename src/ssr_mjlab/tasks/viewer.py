"""Interactive MJLab viewers, policy adapters, and diagnostic snapshot renderers for SSR."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from mjlab.viewer import NativeMujocoViewer, VerbosityLevel, ViserPlayViewer

from ssr_mjlab.robots.x2_ultra.config import NUM_ACTIONS, OBS_SCALE_HEIGHT
from ssr_mjlab.tasks.rewards import TARGET_BASE_HEIGHT
from ssr_mjlab.terrains.config import (
    BASE_SCAN_SHAPE,
    FOOT_PATCH_SHAPE,
    TERRAIN_COLUMN_LABELS,
    TERRAIN_COLUMNS,
    TERRAIN_GEOM_GROUP,
    resolve_terrain_column,
)

if TYPE_CHECKING:
    import viser

    from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
    from ssr_mjlab.models.moe_actor import MoEActor
    from ssr_mjlab.tasks.environment import SsrEnv


class ZeroActionPolicy:
    """Zero-action policy returning default HOME_KEYFRAME PD targets."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)

    def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        del obs
        return torch.zeros(self.num_envs, NUM_ACTIONS, device=self.device)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        del dones


class SsrPolicyAdapter:
    """Policy callable adapting SSR encoder + velocity estimator + MoE actor for MJLab viewers."""

    def __init__(
        self,
        encoder: EquivariantEncoder,
        estimator: VelocityEstimator,
        actor: MoEActor,
        num_envs: int,
        device: torch.device | str,
        *,
        fixed_speed: float | None = None,
        env: SsrEnv | None = None,
    ) -> None:
        self.encoder = encoder
        self.estimator = estimator
        self.actor = actor
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.fixed_speed = fixed_speed
        self.env = env
        self.gru_h = torch.zeros(num_envs, 256, device=self.device)

    def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            z_hat, self.gru_h, _, _ = self.encoder.encode_step(
                obs["proprio_history"], obs["depth"], self.gru_h, sample_vae=False
            )
            v_hat = self.estimator(obs["proprio_history"])
            actor_obs = torch.cat([obs["proprio"], v_hat, z_hat], dim=-1)
            return self.actor.act_inference(actor_obs)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self.gru_h.zero_()
            if self.env is not None and self.fixed_speed is not None:
                self.env.ssr_commands.set_fixed_command(self.fixed_speed, 0.0)
            return

        done_mask = dones.bool()
        if done_mask.any():
            self.gru_h[done_mask] = 0.0


class SsrNativeViewer(NativeMujocoViewer):
    """Native MuJoCo viewer pre-configured to show SSR terrains and optional collisions/sites."""

    def __init__(
        self,
        env: SsrEnv,
        policy,
        *,
        show_collisions: bool = False,
        show_sites: bool = False,
        start_paused: bool = False,
        frame_rate: float = 60.0,
        verbosity: VerbosityLevel = VerbosityLevel.SILENT,
    ) -> None:
        super().__init__(env, policy, frame_rate=frame_rate, verbosity=verbosity)
        self._show_collisions = show_collisions
        self._show_sites = show_sites
        self._start_paused = start_paused

    def setup(self) -> None:
        super().setup()
        assert self.viewer is not None
        assert self.vopt is not None

        self.viewer.opt.geomgroup[TERRAIN_GEOM_GROUP] = 1
        self.vopt.geomgroup[TERRAIN_GEOM_GROUP] = 1
        if self._show_collisions:
            self.viewer.opt.geomgroup[3] = 1
            self.vopt.geomgroup[3] = 1
        if self._show_sites:
            self.viewer.opt.frame = int(mujoco.mjtFrame.mjFRAME_SITE)
        if self._start_paused:
            self._is_paused = True


class SsrViserViewer(ViserPlayViewer):
    """Viser web 3D viewer pre-configured to show SSR terrains and optional collisions/sites."""

    def __init__(
        self,
        env: SsrEnv,
        policy,
        *,
        viser_server: viser.ViserServer | None = None,
        show_collisions: bool = False,
        show_sites: bool = False,
        start_paused: bool = False,
        frame_rate: float = 60.0,
        verbosity: VerbosityLevel = VerbosityLevel.SILENT,
    ) -> None:
        super().__init__(
            env,
            policy,
            frame_rate=frame_rate,
            verbosity=verbosity,
            viser_server=viser_server,
        )
        self._show_collisions = show_collisions
        self._show_sites = show_sites
        self._start_paused = start_paused

    def setup(self) -> None:
        super().setup()

        def _enable_geom_group(group_idx: int) -> None:
            self._scene.geom_groups_visible[group_idx] = True
            checkboxes = getattr(self._scene, "_geom_group_checkboxes", None)
            if isinstance(checkboxes, dict) and group_idx in checkboxes:
                checkboxes[group_idx].value = True

        _enable_geom_group(TERRAIN_GEOM_GROUP)
        if self._show_collisions:
            _enable_geom_group(3)
        if self._show_sites:
            self._scene.frame_mode = "site"
            self._scene.site_groups_visible[0] = True
            site_cbs = getattr(self._scene, "_site_group_checkboxes", None)
            if isinstance(site_cbs, dict) and 0 in site_cbs:
                site_cbs[0].value = True

        self._scene._sync_visibilities()
        self._scene.refresh_visualization()
        if self._start_paused:
            self._is_paused = True
            if hasattr(self, "_pause_button"):
                self._pause_button.label = "Play"


def pin_env_to_tile(
    env: SsrEnv,
    terrain: str,
    level: int,
    *,
    speed: float | None = None,
    jitter: float = 0.0,
) -> tuple[int, int]:
    """Pin all environments in `env` onto a specific `(terrain, level)` tile and reset."""
    col_idx = resolve_terrain_column(terrain)
    clamped_level = max(0, min(env.ssr_curriculum.num_rows - 1, level))

    env.ssr_curriculum.curriculum_enabled = False
    env.ssr_curriculum.spawn_y_jitter = jitter
    env.ssr_curriculum.terrain_cols.fill_(col_idx)
    env.ssr_curriculum.terrain_levels.fill_(clamped_level)
    env.ssr_curriculum._refresh_tile_cache()
    if speed is not None:
        env.ssr_commands.set_fixed_command(speed, 0.0)
    env.reset()
    return col_idx, clamped_level


def save_depth_and_height_snapshot(
    env: SsrEnv,
    out_png: Path,
    *,
    title: str = "",
) -> Path:
    """Save a 1x4 diagnostic PNG of depth, self-occlusion, H^b (18x10), and H^f (2x10x5)."""
    obs = env.get_observations()
    depth = obs["depth"][0, 0].detach().cpu().numpy()
    if env.depth_camera is not None:
        occ = env.depth_camera.last_occlusion_mask[0].detach().cpu().numpy()
    else:
        occ = np.zeros_like(depth)

    priv = obs["privileged"][0].detach().cpu().numpy()
    h_b = priv[95:275].reshape(BASE_SCAN_SHAPE) / OBS_SCALE_HEIGHT + TARGET_BASE_HEIGHT
    h_f = priv[275:375].reshape(2, *FOOT_PATCH_SHAPE) / OBS_SCALE_HEIGHT

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=150)

    cam_label = str(getattr(env.cfg, "camera_preset", "waist")).capitalize()
    im0 = axes[0].imshow(depth, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"{cam_label} Depth I_t (36x36)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(occ, cmap="Reds", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Self-Occlusion ({int((occ > 0).sum())} px)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(h_b.T, origin="lower", cmap="terrain", aspect="auto")
    axes[2].set_title("Base Heightmap H^b (18x10)")
    axes[2].set_xlabel("X sample (back -> front)")
    axes[2].set_ylabel("Y sample")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Concatenate left (bottom) and right (top) foot patches vertically so origin="lower" matches label.
    sep = np.full((1, h_f.shape[1]), np.nan, dtype=np.float32)
    foot_stack = np.vstack([h_f[1].T, sep, h_f[0].T])
    im3 = axes[3].imshow(foot_stack, origin="lower", cmap="coolwarm", aspect="auto")
    axes[3].set_title("Foot Heightmaps H^f (R / L)")
    axes[3].set_xlabel("Foot X sample")
    axes[3].set_ylabel("L (bottom) / R (top)")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title, fontsize=11)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_terrain_atlas_overview(env: SsrEnv, out_png: Path) -> Path:
    """Save a top-down overview PNG of the generated terrain heightfield and robot position."""
    gen = env._generated_terrain
    hg = gen.height_grid
    ox, oy = gen.origin_xy
    res = gen.resolution
    x_max = ox + hg.shape[0] * res
    y_max = oy + hg.shape[1] * res

    num_rows, num_cols, _ = gen.tile_origins.shape
    fig, ax = plt.subplots(figsize=(14, max(6.0, 0.7 * num_cols)), dpi=150)
    im = ax.imshow(
        hg.T,
        origin="lower",
        extent=[ox, x_max, oy, y_max],
        cmap="terrain",
        aspect="equal",
    )
    fig.colorbar(im, ax=ax, label="Terrain height (m)", fraction=0.025, pad=0.02)

    col_names = getattr(gen, "column_names", TERRAIN_COLUMNS)
    y_mids = [float(gen.tile_origins[0, col, 1]) for col in range(num_cols)]
    y_labels = [TERRAIN_COLUMN_LABELS.get(col_names[col], col_names[col]) for col in range(num_cols)]
    ax.set_yticks(y_mids)
    ax.set_yticklabels(y_labels, fontsize=9, fontweight="bold")

    for row in range(num_rows):
        x0, x1, _, _ = gen.tile_bounds[row, 0]
        ax.axvline(x0, color="white", lw=0.4, alpha=0.35)
        ax.text(0.5 * (x0 + x1), y_max + 0.35, f"L{row}", ha="center", va="bottom", fontsize=7)

    pos = env.scene["robot"].data.root_link_pos_w[0].detach().cpu().numpy()
    ax.plot(pos[0], pos[1], marker="*", color="red", markersize=11, label="Robot (env 0)")
    ax.legend(loc="upper right")
    ax.set_title(f"SSR {num_cols}-Column Curriculum Atlas (2.5 cm GPU Heightfield)", pad=18)
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("Terrain Column (World Y)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
