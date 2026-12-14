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


if __name__ == "__main__":
    unittest.main()
