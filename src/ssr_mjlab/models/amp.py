"""Terrain-specific Multi-Discriminator AMP (Sec. 3.4, Tables 6, 8, 9) — disabled by default."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ssr_mjlab.terrains.config import TERRAIN_TYPES


def _make_discriminator(in_dim: int) -> nn.Sequential:
    # Exact Table 8 Multi-Discriminator: MLP[512, 256, 128] -> 1 with ReLU
    return nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 1),
    )


class TerrainMultiDiscriminatorAMP(nn.Module):
    """Five terrain-specific AMP discriminators with LSGAN + gradient penalty."""

    def __init__(
        self,
        num_terrains: int = len(TERRAIN_TYPES),
        amp_frame_dim: int = 63,
        history_len: int = 5,
    ):
        super().__init__()
        self.num_terrains = num_terrains
        self.in_dim = amp_frame_dim * history_len  # 315
        self.discriminators = nn.ModuleList(
            [_make_discriminator(self.in_dim) for _ in range(num_terrains)]
        )

    def forward_logits(
        self, psi: torch.Tensor, terrain_type_ids: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate discriminator D_{terrain_type_ids[b]}(psi[b]) -> [B]."""
        logits = psi.new_zeros(psi.shape[0])
        for tid in range(self.num_terrains):
            mask = terrain_type_ids == tid
            if mask.any():
                logits[mask] = self.discriminators[tid](psi[mask]).squeeze(-1)
        return logits

    @torch.no_grad()
    def compute_style_reward(
        self, psi: torch.Tensor, terrain_type_ids: torch.Tensor
    ) -> torch.Tensor:
        """Exact Table 6 AMP reward: max[0, 1 - 0.25 * (D_i(psi_t) - 1)^2]."""
        d = self.forward_logits(psi, terrain_type_ids)
        return (1.0 - 0.25 * ((d - 1.0) ** 2)).clamp(min=0.0)

    def compute_discriminator_loss(
        self,
        expert_psi: torch.Tensor,
        policy_psi: torch.Tensor,
        terrain_type_ids: torch.Tensor,
        *,
        gp_coef: float = 20.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """LSGAN loss (+1 expert, -1 policy) + Table 9 gradient penalty w^gp=20.0."""
        if expert_psi.shape[0] == 0:
            zero = sum((p.sum() for p in self.parameters()), expert_psi.new_tensor(0.0)) * 0.0
            return zero, {
                "amp_loss_expert": 0.0,
                "amp_loss_policy": 0.0,
                "amp_loss_gp": 0.0,
                "amp_mean_expert_d": 0.0,
                "amp_mean_policy_d": 0.0,
            }

        expert_losses: list[torch.Tensor] = []
        policy_losses: list[torch.Tensor] = []
        gp_losses: list[torch.Tensor] = []
        expert_d_means: list[torch.Tensor] = []
        policy_d_means: list[torch.Tensor] = []

        for tid in range(self.num_terrains):
            mask = terrain_type_ids == tid
            if not mask.any():
                continue
            exp_t = expert_psi[mask].detach().requires_grad_(True)
            pol_t = policy_psi[mask].detach()
            disc = self.discriminators[tid]
            exp_d = disc(exp_t).squeeze(-1)
            pol_d = disc(pol_t).squeeze(-1)

            expert_losses.append(0.5 * ((exp_d - 1.0) ** 2).mean())
            policy_losses.append(0.5 * ((pol_d + 1.0) ** 2).mean())

            grad = torch.autograd.grad(
                outputs=exp_d.sum(),
                inputs=exp_t,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            gp_losses.append(0.5 * gp_coef * (grad.pow(2).sum(dim=-1)).mean())
            expert_d_means.append(exp_d.detach().mean())
            policy_d_means.append(pol_d.detach().mean())

        if not expert_losses:
            zero = sum((p.sum() for p in self.parameters()), expert_psi.new_tensor(0.0)) * 0.0
            return zero, {
                "amp_loss_expert": 0.0,
                "amp_loss_policy": 0.0,
                "amp_loss_gp": 0.0,
                "amp_mean_expert_d": 0.0,
                "amp_mean_policy_d": 0.0,
            }

        denom = float(max(self.num_terrains, 1))
        loss_expert = torch.stack(expert_losses).sum() / denom
        loss_policy = torch.stack(policy_losses).sum() / denom
        loss_gp = torch.stack(gp_losses).sum() / denom
        total = loss_expert + loss_policy + loss_gp

        stats = {
            "amp_loss_expert": float(loss_expert.item()),
            "amp_loss_policy": float(loss_policy.item()),
            "amp_loss_gp": float(loss_gp.item()),
            "amp_mean_expert_d": float(torch.stack(expert_d_means).mean().item()),
            "amp_mean_policy_d": float(torch.stack(policy_d_means).mean().item()),
        }
        return total, stats


class MotionClipDataset:
    """Loads per-terrain 63-dim motion clips (.npz) and samples 5-frame AMP windows."""

    def __init__(
        self,
        clips_by_terrain: dict[int, list[np.ndarray]],
        *,
        history_len: int = 5,
        frame_dim: int = 63,
        device: torch.device | str = "cpu",
    ):
        self.history_len = history_len
        self.frame_dim = frame_dim
        self.device = torch.device(device)
        self.windows_by_terrain: dict[int, torch.Tensor] = {}

        for tid, clip_list in clips_by_terrain.items():
            windows: list[np.ndarray] = []
            for clip in clip_list:
                arr = np.asarray(clip, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != frame_dim or len(arr) < history_len:
                    continue
                for start in range(len(arr) - history_len + 1):
                    windows.append(arr[start : start + history_len].reshape(-1))
            if not windows:
                raise ValueError(f"No valid {history_len}-frame windows for terrain id {tid}")
            self.windows_by_terrain[tid] = torch.from_numpy(
                np.stack(windows, axis=0)
            ).to(self.device)

        if not self.windows_by_terrain:
            raise ValueError("MotionClipDataset requires at least one valid terrain clip")
        max_tid = max(self.windows_by_terrain.keys())
        offsets = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        counts = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        chunks: list[torch.Tensor] = []
        cursor = 0
        for tid in sorted(self.windows_by_terrain.keys()):
            pool = self.windows_by_terrain[tid]
            offsets[tid] = cursor
            counts[tid] = len(pool)
            chunks.append(pool)
            cursor += len(pool)
        self._all_windows = torch.cat(chunks, dim=0)
        self._terrain_offsets = offsets
        self._terrain_counts = counts

    @classmethod
    def from_directory(
        cls,
        dataset_dir: Path,
        *,
        history_len: int = 5,
        frame_dim: int = 63,
        device: torch.device | str = "cpu",
    ) -> MotionClipDataset:
        """Load motion clips organized as <dataset_dir>/<terrain_name>/*.npz."""
        clips: dict[int, list[np.ndarray]] = {}
        for tid, tname in enumerate(TERRAIN_TYPES):
            tdir = dataset_dir / tname
            if not tdir.exists():
                raise FileNotFoundError(
                    f"Missing AMP terrain motion directory: {tdir}"
                )
            arrs = []
            for npz_path in sorted(tdir.glob("*.npz")):
                with np.load(npz_path) as data:
                    if not data.files:
                        continue
                    key = "frames" if "frames" in data else data.files[0]
                    arrs.append(np.asarray(data[key], dtype=np.float32))
            clips[tid] = arrs
        return cls(
            clips, history_len=history_len, frame_dim=frame_dim, device=device
        )

    def sample(self, terrain_type_ids: torch.Tensor) -> torch.Tensor:
        """Sample one 315-dim window matching each sample's terrain_type_ids[b]."""
        if terrain_type_ids.numel() == 0:
            return torch.empty(
                0,
                self.history_len * self.frame_dim,
                device=terrain_type_ids.device,
                dtype=torch.float32,
            )
        t_ids = terrain_type_ids.to(self.device)
        safe_ids = t_ids.clamp(0, len(self._terrain_counts) - 1)
        counts = self._terrain_counts[safe_ids]
        valid = (t_ids >= 0) & (t_ids < len(self._terrain_counts)) & (counts > 0)
        if not valid.all():
            missing = torch.unique(t_ids[~valid]).tolist()
            raise KeyError(f"MotionClipDataset missing clips for terrain ids: {missing}")
        offsets = self._terrain_offsets[t_ids]
        local_idx = (
            torch.randint(0, 2**31 - 1, (len(t_ids),), device=self.device, dtype=torch.long)
            % counts
        )
        return self._all_windows[offsets + local_idx].to(terrain_type_ids.device)


def make_synthetic_amp_dataset(
    *,
    num_clips_per_terrain: int = 3,
    clip_len: int = 40,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> MotionClipDataset:
    """Create synthetic per-terrain motion clips for unit testing AMP end-to-end."""
    rng = np.random.default_rng(seed)
    clips: dict[int, list[np.ndarray]] = {}
    for tid in range(len(TERRAIN_TYPES)):
        t_clips = []
        for _ in range(num_clips_per_terrain):
            base = rng.normal(loc=0.2 * (tid + 1), scale=0.1, size=(clip_len, 63))
            t_clips.append(base.astype(np.float32))
        clips[tid] = t_clips
    return MotionClipDataset(clips, history_len=5, frame_dim=63, device=device)
