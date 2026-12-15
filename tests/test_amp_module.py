"""Unit tests for the 5-terrain Multi-Discriminator AMP module (disabled by default)."""

from __future__ import annotations

import unittest

import torch

from ssr_mjlab.models.amp import TerrainMultiDiscriminatorAMP, make_synthetic_amp_dataset
from ssr_mjlab.tasks.env_cfg import make_ssr_env_cfg


class TestAmpModule(unittest.TestCase):
    def test_amp_disabled_by_default_in_env_cfg(self) -> None:
        cfg = make_ssr_env_cfg(num_envs=4, enable_depth=False, spatial_broadphase=False)
        self.assertFalse(cfg.use_amp)

    def test_five_discriminators_lsgan_gp_and_style_reward(self) -> None:
        torch.manual_seed(42)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dataset = make_synthetic_amp_dataset(
            num_clips_per_terrain=3, clip_len=30, seed=0, device=device
        )
        amp = TerrainMultiDiscriminatorAMP().to(device)
        opt = torch.optim.Adam(amp.parameters(), lr=5e-4, weight_decay=1e-4)

        terrain_ids = torch.arange(5, device=device).repeat(16)  # 80 samples across all 5 terrains
        # Policy samples far from expert distributions
        policy_psi = torch.randn(80, 315, device=device) - 2.0

        # Reward check: strictly in [0, 1]
        r_s = amp.compute_style_reward(policy_psi, terrain_ids)
        self.assertEqual(r_s.shape, (80,))
        self.assertTrue(((r_s >= 0.0) & (r_s <= 1.0)).all())

        # Routing independence: modifying discriminator k only affects terrain k
        expert_psi = dataset.sample(terrain_ids)
        with torch.no_grad():
            before = amp.forward_logits(expert_psi, terrain_ids)
            for p in amp.discriminators[2].parameters():
                p.add_(1.0)
            after = amp.forward_logits(expert_psi, terrain_ids)
        mask_2 = terrain_ids == 2
        self.assertTrue(torch.allclose(before[~mask_2], after[~mask_2]))
        self.assertFalse(torch.allclose(before[mask_2], after[mask_2]))

        # Train for 25 steps on synthetic clips; loss should decrease cleanly with GP=20.0
        first_loss = None
        last_loss = None
        for step in range(25):
            expert_batch = dataset.sample(terrain_ids)
            loss, stats = amp.compute_discriminator_loss(
                expert_batch, policy_psi, terrain_ids, gp_coef=20.0
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step == 0:
                first_loss = float(loss.item())
            last_loss = float(loss.item())

        assert first_loss is not None and last_loss is not None
        self.assertTrue(torch.isfinite(torch.tensor(last_loss)))
        self.assertLess(last_loss, first_loss)

    def test_amp_empty_batch_and_cpu_dataset_cuda_ids(self) -> None:
        amp = TerrainMultiDiscriminatorAMP()
        empty = torch.zeros(0, 315)
        empty_t = torch.zeros(0, dtype=torch.long)
        loss_empty, _ = amp.compute_discriminator_loss(empty, empty, empty_t)
        loss_empty.backward()

        cpu_ds = make_synthetic_amp_dataset(num_clips_per_terrain=2, clip_len=15, device="cpu")
        target_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        t_ids = torch.tensor([0, 2, 4], device=target_dev, dtype=torch.long)
        sampled = cpu_ds.sample(t_ids)
        self.assertEqual(sampled.device.type, torch.device(target_dev).type)
        self.assertEqual(sampled.shape, (3, 315))

    def test_amp_4_vs_5_terrain_grad_scale_invariance_and_empty_npz(self) -> None:
        from pathlib import Path
        import tempfile
        import numpy as np
        from ssr_mjlab.models.amp import MotionClipDataset

        torch.manual_seed(7)
        amp = TerrainMultiDiscriminatorAMP()
        ds = make_synthetic_amp_dataset(num_clips_per_terrain=2, clip_len=20, seed=0, device="cpu")
        t_all = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        t_sub = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        pol_all = torch.randn(5, 315)
        exp_all = ds.sample(t_all)

        amp.zero_grad()
        loss_all, _ = amp.compute_discriminator_loss(exp_all, pol_all, t_all, gp_coef=0.0)
        loss_all.backward()
        g0_all = amp.discriminators[0][0].weight.grad.detach().clone()

        amp.zero_grad()
        loss_sub, _ = amp.compute_discriminator_loss(exp_all[:4], pol_all[:4], t_sub, gp_coef=0.0)
        loss_sub.backward()
        g0_sub = amp.discriminators[0][0].weight.grad.detach().clone()
        self.assertTrue(torch.allclose(g0_all, g0_sub, atol=1e-6))

        # MOD-02: empty .npz in directory must not raise IndexError
        from ssr_mjlab.terrains.config import TERRAIN_TYPES

        with tempfile.TemporaryDirectory() as tmp:
            for idx, tname in enumerate(TERRAIN_TYPES):
                tdir = Path(tmp) / tname
                tdir.mkdir()
                if idx == 0:
                    np.savez(tdir / "empty.npz")
                np.savez(tdir / "valid.npz", amp_obs=np.zeros((10, 63), dtype=np.float32))
            loaded = MotionClipDataset.from_directory(Path(tmp), device="cpu")
            self.assertEqual(int(loaded._terrain_counts[0].item()), 6)


if __name__ == "__main__":
    unittest.main()
