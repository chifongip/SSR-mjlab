"""Terrain-specific Multi-Discriminator AMP (Sec. 3.4, Tables 6, 8, 9, 11) — opt-in via use_amp."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ssr_mjlab.terrains.config import TERRAIN_TYPES

if TYPE_CHECKING:
    from ssr_mjlab.learning.distributed import DistContext


class AmpObsNormalizer(nn.Module):
    """Online RunningMeanStd normalizer for AMP state histories with DDP synchronization."""

    def __init__(self, dim: int, *, eps: float = 1e-4, clip: float = 10.0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor, dist_ctx: DistContext | None = None) -> None:
        is_dist = (
            dist_ctx is not None
            and dist_ctx.is_distributed
            and dist_ctx.world_size > 1
            and dist.is_initialized()
        )
        if x.numel() > 0:
            finite_mask = torch.isfinite(x).all(dim=-1)
            x_valid = x[finite_mask]
        else:
            x_valid = x.reshape(0, self.dim)

        if not is_dist and x_valid.numel() == 0:
            return

        dev = self.mean.device
        x_f64 = x_valid.detach().to(device=dev, dtype=torch.float64)
        # Pack count, sum, and sq_sum into one float64 buffer -> 1 DDP collective instead of 3
        buf = torch.zeros(2 * self.dim + 1, device=dev, dtype=torch.float64)
        if x_f64.shape[0] > 0:
            buf[0] = float(x_f64.shape[0])
            buf[1 : 1 + self.dim] = x_f64.sum(dim=0)
            buf[1 + self.dim :] = (x_f64 * x_f64).sum(dim=0)

        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)

        batch_count = buf[0]
        if float(batch_count.item()) <= 0.0:
            return

        batch_sum = buf[1 : 1 + self.dim]
        batch_sq_sum = buf[1 + self.dim :]

        batch_mean = batch_sum / batch_count
        batch_var = (batch_sq_sum / batch_count - batch_mean * batch_mean).clamp(min=0.0)

        cur_mean = self.mean.to(dtype=torch.float64)
        cur_var = self.var.to(dtype=torch.float64)
        cur_count = self.count.to(device=dev, dtype=torch.float64)

        delta = batch_mean - cur_mean
        tot_count = cur_count + batch_count
        new_mean = cur_mean + delta * (batch_count / tot_count)
        m_a = cur_var * cur_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (cur_count * batch_count / tot_count)
        new_var = (m2 / tot_count).clamp(min=1e-6)

        self.mean.copy_(new_mean.to(dtype=torch.float32))
        self.var.copy_(new_var.to(dtype=torch.float32))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return ((x - self.mean) / std).clamp(-self.clip, self.clip)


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
        *,
        normalize_obs: bool = False,
        obs_clip: float = 10.0,
    ):
        super().__init__()
        self.num_terrains = num_terrains
        self.in_dim = amp_frame_dim * history_len  # 315
        self.normalize_obs = bool(normalize_obs)
        self.normalizer: AmpObsNormalizer | None = (
            AmpObsNormalizer(self.in_dim, clip=obs_clip) if self.normalize_obs else None
        )
        self.discriminators = nn.ModuleList(
            [_make_discriminator(self.in_dim) for _ in range(num_terrains)]
        )

    def normalize(self, psi: torch.Tensor) -> torch.Tensor:
        if self.normalizer is not None:
            return self.normalizer(psi)
        return psi

    @torch.no_grad()
    def update_normalizer(
        self,
        expert_psi: torch.Tensor,
        policy_psi: torch.Tensor,
        dist_ctx: DistContext | None = None,
    ) -> None:
        if self.normalizer is None:
            return
        if expert_psi.numel() > 0 and policy_psi.numel() > 0:
            combined = torch.cat([expert_psi.detach(), policy_psi.detach()], dim=0)
        elif expert_psi.numel() > 0:
            combined = expert_psi.detach()
        elif policy_psi.numel() > 0:
            combined = policy_psi.detach()
        else:
            combined = torch.empty(
                0, self.in_dim, device=self.normalizer.mean.device, dtype=torch.float32
            )
        self.normalizer.update(combined, dist_ctx=dist_ctx)

    def _forward_all_discriminators(self, psi: torch.Tensor) -> torch.Tensor:
        """Evaluate all 5 terrain discriminators in a single batched pass -> [B, num_terrains]."""
        b = psi.shape[0]
        e = self.num_terrains
        # Layer 0: [B, 315] -> [E, B, 512] via one fused GEMM
        w0 = torch.cat([d[0].weight for d in self.discriminators], dim=0)
        b0 = torch.cat([d[0].bias for d in self.discriminators], dim=0)
        h = F.relu(F.linear(psi, w0, b0)).view(b, e, -1).transpose(0, 1)

        # Layers 1..3: batched GEMMs [E, B, in] @ [E, in, out]
        for layer_idx in (2, 4, 6):
            w = torch.stack([d[layer_idx].weight for d in self.discriminators], dim=0)
            bias = torch.stack([d[layer_idx].bias for d in self.discriminators], dim=0)
            h = torch.bmm(h, w.transpose(1, 2)) + bias.unsqueeze(1)
            if layer_idx != 6:
                h = F.relu(h)
        return h.squeeze(-1).transpose(0, 1)

    def forward_logits(
        self, psi: torch.Tensor, terrain_type_ids: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate discriminator D_{terrain_type_ids[b]}(psi[b]) -> [B] with zero host sync."""
        if psi.shape[0] == 0:
            return psi.new_zeros(0)
        all_logits = self._forward_all_discriminators(self.normalize(psi))
        return all_logits.gather(1, terrain_type_ids.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def compute_style_reward(
        self, psi: torch.Tensor, terrain_type_ids: torch.Tensor
    ) -> torch.Tensor:
        """Exact Table 6 AMP reward: max[0, 1 - 0.25 * (D_i(psi_t) - 1)^2]."""
        d = self.forward_logits(psi, terrain_type_ids)
        return (1.0 - 0.25 * ((d - 1.0) ** 2)).clamp(min=0.0)

    def _compute_discriminator_loss_core(
        self,
        expert_psi: torch.Tensor,
        policy_psi: torch.Tensor,
        terrain_type_ids: torch.Tensor,
        *,
        gp_coef: float = 20.0,
        need_stats: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Vectorized LSGAN + GP loss returning GPU-only stat tensors (zero host sync)."""
        if expert_psi.shape[0] == 0:
            zero = sum((p.sum() for p in self.parameters()), expert_psi.new_tensor(0.0)) * 0.0
            if not need_stats:
                return zero, None, None, None, None
            return (
                zero,
                expert_psi.new_zeros(5),
                expert_psi.new_zeros(self.num_terrains),
                expert_psi.new_zeros(self.num_terrains),
                torch.zeros(self.num_terrains, dtype=torch.bool, device=expert_psi.device),
            )

        # Normalize before batched forward so GP is w.r.t. normalized discriminator inputs
        exp_t = self.normalize(expert_psi).detach().requires_grad_(True)
        pol_t = self.normalize(policy_psi).detach()
        t_idx = terrain_type_ids.unsqueeze(1)

        exp_d = self._forward_all_discriminators(exp_t).gather(1, t_idx).squeeze(1)
        pol_d = self._forward_all_discriminators(pol_t).gather(1, t_idx).squeeze(1)

        # Exact per-sample gradient w.r.t. exp_t in ONE autograd call (each row depends only on its own tid)
        grad = torch.autograd.grad(
            outputs=exp_d.sum(),
            inputs=exp_t,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        # Equal-weight per-terrain mean divided by num_terrains (exact match to per-terrain loop)
        counts = torch.bincount(terrain_type_ids, minlength=self.num_terrains)
        valid_t = counts > 0
        inv_counts = torch.where(
            valid_t,
            1.0 / counts.clamp(min=1).to(exp_d.dtype),
            torch.zeros_like(counts, dtype=exp_d.dtype),
        )
        denom = float(max(self.num_terrains, 1))
        sample_w = inv_counts[terrain_type_ids] / denom

        loss_expert = (0.5 * ((exp_d - 1.0) ** 2) * sample_w).sum()
        loss_policy = (0.5 * ((pol_d + 1.0) ** 2) * sample_w).sum()
        loss_gp = (0.5 * gp_coef * grad.pow(2).sum(dim=-1) * sample_w).sum()
        total = loss_expert + loss_policy + loss_gp

        if not need_stats:
            return total, None, None, None, None

        exp_t_mean = (
            torch.bincount(
                terrain_type_ids, weights=exp_d.detach(), minlength=self.num_terrains
            ).to(exp_d.dtype)
            * inv_counts
        )
        pol_t_mean = (
            torch.bincount(
                terrain_type_ids, weights=pol_d.detach(), minlength=self.num_terrains
            ).to(pol_d.dtype)
            * inv_counts
        )
        active_terrains = valid_t.sum().clamp(min=1).to(exp_d.dtype)
        mean_exp_d = exp_t_mean.sum() / active_terrains
        mean_pol_d = pol_t_mean.sum() / active_terrains
        stat5 = torch.stack(
            (loss_expert.detach(), loss_policy.detach(), loss_gp.detach(), mean_exp_d, mean_pol_d)
        )
        return total, stat5, exp_t_mean, pol_t_mean, valid_t

    def compute_discriminator_loss(
        self,
        expert_psi: torch.Tensor,
        policy_psi: torch.Tensor,
        terrain_type_ids: torch.Tensor,
        *,
        gp_coef: float = 20.0,
        compute_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """LSGAN loss (+1 expert, -1 policy) + Table 9 gradient penalty w^gp=20.0."""
        total, stat5, exp_t_mean, pol_t_mean, valid_t = (
            self._compute_discriminator_loss_core(
                expert_psi,
                policy_psi,
                terrain_type_ids,
                gp_coef=gp_coef,
                need_stats=compute_stats,
            )
        )
        if not compute_stats:
            return total, {}

        assert (
            stat5 is not None
            and exp_t_mean is not None
            and pol_t_mean is not None
            and valid_t is not None
        )
        packed = torch.cat(
            (stat5, exp_t_mean, pol_t_mean, valid_t.to(stat5.dtype))
        ).tolist()
        nt = self.num_terrains
        stats: dict[str, float] = {
            "amp_loss_expert": float(packed[0]),
            "amp_loss_policy": float(packed[1]),
            "amp_loss_gp": float(packed[2]),
            "amp_mean_expert_d": float(packed[3]),
            "amp_mean_policy_d": float(packed[4]),
        }
        for tid in range(min(nt, len(TERRAIN_TYPES))):
            if packed[5 + 2 * nt + tid] > 0.5:
                tname = TERRAIN_TYPES[tid]
                stats[f"amp_mean_expert_d_{tname}"] = float(packed[5 + tid])
                stats[f"amp_mean_policy_d_{tname}"] = float(packed[5 + nt + tid])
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
        balanced_sampling: bool = False,
    ):
        self.history_len = history_len
        self.frame_dim = frame_dim
        self.device = torch.device(device)
        self.balanced_sampling = bool(balanced_sampling)
        self.windows_by_terrain: dict[int, torch.Tensor] = {}
        clip_lens_by_terrain: dict[int, list[int]] = {}

        for tid, clip_list in clips_by_terrain.items():
            windows: list[np.ndarray] = []
            clip_lens: list[int] = []
            for clip in clip_list:
                arr = np.asarray(clip, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != frame_dim or len(arr) < history_len:
                    continue
                n_win = len(arr) - history_len + 1
                for start in range(n_win):
                    windows.append(arr[start : start + history_len].reshape(-1))
                clip_lens.append(n_win)
            if not windows:
                raise ValueError(f"No valid {history_len}-frame windows for terrain id {tid}")
            self.windows_by_terrain[tid] = torch.from_numpy(
                np.stack(windows, axis=0)
            ).to(self.device)
            clip_lens_by_terrain[tid] = clip_lens

        if not self.windows_by_terrain:
            raise ValueError("MotionClipDataset requires at least one valid terrain clip")
        max_tid = max(self.windows_by_terrain.keys())
        offsets = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        counts = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        terrain_clip_start = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        terrain_clip_num = torch.zeros(max_tid + 1, dtype=torch.long, device=self.device)
        clip_offsets_list: list[int] = []
        clip_counts_list: list[int] = []
        chunks: list[torch.Tensor] = []
        cursor = 0
        for tid in sorted(self.windows_by_terrain.keys()):
            pool = self.windows_by_terrain[tid]
            offsets[tid] = cursor
            counts[tid] = len(pool)
            terrain_clip_start[tid] = len(clip_offsets_list)
            terrain_clip_num[tid] = len(clip_lens_by_terrain[tid])
            clip_cursor = cursor
            for clen in clip_lens_by_terrain[tid]:
                clip_offsets_list.append(clip_cursor)
                clip_counts_list.append(clen)
                clip_cursor += clen
            chunks.append(pool)
            cursor += len(pool)
        self._all_windows = torch.cat(chunks, dim=0)
        self._terrain_offsets = offsets
        self._terrain_counts = counts
        self._all_terrains_present = bool(
            len(counts) == len(TERRAIN_TYPES) and bool((counts > 0).all().item())
        )
        self._terrain_clip_start = terrain_clip_start
        self._terrain_clip_num = terrain_clip_num
        self._clip_offsets = torch.tensor(clip_offsets_list, dtype=torch.long, device=self.device)
        self._clip_counts = torch.tensor(clip_counts_list, dtype=torch.long, device=self.device)

    @classmethod
    def from_directory(
        cls,
        dataset_dir: Path,
        *,
        history_len: int = 5,
        frame_dim: int = 63,
        device: torch.device | str = "cpu",
        balanced_sampling: bool = False,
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
            clips,
            history_len=history_len,
            frame_dim=frame_dim,
            device=device,
            balanced_sampling=balanced_sampling,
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
        if not self._all_terrains_present:
            valid = (t_ids >= 0) & (t_ids < len(self._terrain_counts)) & (counts > 0)
            if not valid.all():
                missing = torch.unique(t_ids[~valid]).tolist()
                raise KeyError(f"MotionClipDataset missing clips for terrain ids: {missing}")

        if self.balanced_sampling:
            n_clips = self._terrain_clip_num[safe_ids]
            local_clip = (
                torch.randint(0, 2**31 - 1, (len(t_ids),), device=self.device, dtype=torch.long)
                % n_clips
            )
            global_clip = self._terrain_clip_start[safe_ids] + local_clip
            c_offsets = self._clip_offsets[global_clip]
            c_counts = self._clip_counts[global_clip]
            local_win = (
                torch.randint(0, 2**31 - 1, (len(t_ids),), device=self.device, dtype=torch.long)
                % c_counts
            )
            return self._all_windows[c_offsets + local_win].to(terrain_type_ids.device)

        offsets = self._terrain_offsets[safe_ids]
        local_idx = (
            torch.randint(0, 2**31 - 1, (len(t_ids),), device=self.device, dtype=torch.long)
            % counts
        )
        return self._all_windows[offsets + local_idx].to(terrain_type_ids.device)


class AmpReplayBuffer:
    """FIFO ring buffer storing recent policy AMP histories and terrain IDs to stabilize GAN training."""

    def __init__(self, capacity: int, obs_dim: int, device: torch.device | str = "cpu") -> None:
        if capacity <= 0:
            raise ValueError(f"AmpReplayBuffer capacity must be > 0, got {capacity}")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.device = torch.device(device)
        self.obs = torch.zeros(self.capacity, self.obs_dim, dtype=torch.float32, device=self.device)
        self.terrain_types = torch.zeros(self.capacity, dtype=torch.long, device=self.device)
        self.size = 0
        self.ptr = 0

    def __len__(self) -> int:
        return self.size

    @torch.no_grad()
    def insert(self, psi: torch.Tensor, terrain_type_ids: torch.Tensor) -> None:
        n = int(psi.shape[0])
        if n == 0:
            return
        psi_d = psi.detach().to(device=self.device, dtype=torch.float32)
        t_d = terrain_type_ids.detach().to(device=self.device, dtype=torch.long)
        if n >= self.capacity:
            self.obs.copy_(psi_d[-self.capacity :])
            self.terrain_types.copy_(t_d[-self.capacity :])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.obs[self.ptr : end].copy_(psi_d)
            self.terrain_types[self.ptr : end].copy_(t_d)
        else:
            first = self.capacity - self.ptr
            self.obs[self.ptr :].copy_(psi_d[:first])
            self.terrain_types[self.ptr :].copy_(t_d[:first])
            rem = n - first
            self.obs[:rem].copy_(psi_d[first:])
            self.terrain_types[:rem].copy_(t_d[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0 or batch_size <= 0:
            return (
                torch.empty(0, self.obs_dim, dtype=torch.float32, device=self.device),
                torch.empty(0, dtype=torch.long, device=self.device),
            )
        idx = torch.randint(0, self.size, (int(batch_size),), device=self.device, dtype=torch.long)
        return self.obs[idx], self.terrain_types[idx]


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
