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

    def test_amp_obs_normalizer_and_per_terrain_stats(self) -> None:
        torch.manual_seed(11)
        amp = TerrainMultiDiscriminatorAMP(normalize_obs=True)
        assert amp.normalizer is not None

        t_ids = torch.arange(5, dtype=torch.long).repeat(8)
        exp = torch.randn(40, 315) * 5.0 + 10.0
        pol = torch.randn(40, 315) * 5.0 - 10.0

        amp.update_normalizer(exp, pol)
        self.assertGreater(float(amp.normalizer.count.item()), 70.0)
        normed = amp.normalize(exp)
        self.assertTrue(torch.isfinite(normed).all())
        self.assertLessEqual(float(normed.abs().max().item()), 10.0)

        loss, stats = amp.compute_discriminator_loss(exp, pol, t_ids, gp_coef=20.0)
        self.assertTrue(torch.isfinite(loss))
        for tname in ("slope", "stairs", "discrete", "gap", "platform"):
            self.assertIn(f"amp_mean_expert_d_{tname}", stats)
            self.assertIn(f"amp_mean_policy_d_{tname}", stats)

        # State dict round-trip preserves normalizer buffers
        sd = amp.state_dict()
        amp2 = TerrainMultiDiscriminatorAMP(normalize_obs=True)
        amp2.load_state_dict(sd)
        self.assertTrue(torch.allclose(amp.normalizer.mean, amp2.normalizer.mean))
        self.assertTrue(torch.allclose(amp.normalizer.var, amp2.normalizer.var))

    def test_batched_normalized_amp_matches_reference_loop(self) -> None:
        from ssr_mjlab.terrains.config import TERRAIN_TYPES

        torch.manual_seed(17)
        amp = TerrainMultiDiscriminatorAMP(normalize_obs=True)
        # Intentionally omit terrain id 3 (gap) to verify partial-terrain mask parity
        t_ids = torch.tensor([0, 0, 1, 2, 2, 2, 4, 4, 1, 0, 4, 2], dtype=torch.long)
        exp = torch.randn(len(t_ids), 315) * 3.0 + 2.0
        pol = torch.randn(len(t_ids), 315) * 3.0 - 1.5
        amp.update_normalizer(exp, pol)

        # Batched forward, style reward, loss, stats, and gradients
        logits_batched = amp.forward_logits(exp, t_ids)
        r_s_batched = amp.compute_style_reward(pol, t_ids)
        amp.zero_grad()
        loss_batched, stats_batched = amp.compute_discriminator_loss(
            exp, pol, t_ids, gp_coef=20.0, compute_stats=True
        )
        loss_batched.backward()
        grads_batched = [
            (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for p in amp.parameters()
        ]

        # Reference per-terrain loop (identical to pre-rebase 5a4710a)
        with torch.no_grad():
            psi_in = amp.normalize(exp)
            logits_ref = psi_in.new_zeros(len(t_ids))
            for tid in range(amp.num_terrains):
                mask = t_ids == tid
                if mask.any():
                    logits_ref[mask] = amp.discriminators[tid](psi_in[mask]).squeeze(-1)
            pol_in = amp.normalize(pol)
            d_pol_ref = pol_in.new_zeros(len(t_ids))
            for tid in range(amp.num_terrains):
                mask = t_ids == tid
                if mask.any():
                    d_pol_ref[mask] = amp.discriminators[tid](pol_in[mask]).squeeze(-1)
            r_s_ref = (1.0 - 0.25 * ((d_pol_ref - 1.0) ** 2)).clamp(min=0.0)

        self.assertTrue(torch.allclose(logits_batched, logits_ref, atol=1e-5))
        self.assertTrue(torch.allclose(r_s_batched, r_s_ref, atol=1e-5))

        amp.zero_grad()
        exp_losses, pol_losses, gp_losses, exp_means, pol_means = [], [], [], [], []
        per_t_ref: dict[str, float] = {}
        for tid in range(amp.num_terrains):
            mask = t_ids == tid
            if not mask.any():
                continue
            exp_t = amp.normalize(exp[mask]).detach().requires_grad_(True)
            pol_t = amp.normalize(pol[mask]).detach()
            disc = amp.discriminators[tid]
            exp_d = disc(exp_t).squeeze(-1)
            pol_d = disc(pol_t).squeeze(-1)
            exp_losses.append(0.5 * ((exp_d - 1.0) ** 2).mean())
            pol_losses.append(0.5 * ((pol_d + 1.0) ** 2).mean())
            grad = torch.autograd.grad(
                outputs=exp_d.sum(), inputs=exp_t, create_graph=True, retain_graph=True, only_inputs=True
            )[0]
            gp_losses.append(0.5 * 20.0 * (grad.pow(2).sum(dim=-1)).mean())
            exp_means.append(exp_d.detach().mean())
            pol_means.append(pol_d.detach().mean())
            tname = TERRAIN_TYPES[tid]
            per_t_ref[f"amp_mean_expert_d_{tname}"] = float(exp_means[-1].item())
            per_t_ref[f"amp_mean_policy_d_{tname}"] = float(pol_means[-1].item())

        denom = float(amp.num_terrains)
        loss_ref = (
            torch.stack(exp_losses).sum() / denom
            + torch.stack(pol_losses).sum() / denom
            + torch.stack(gp_losses).sum() / denom
        )
        loss_ref.backward()
        grads_ref = [
            (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for p in amp.parameters()
        ]

        self.assertTrue(torch.allclose(loss_batched.detach(), loss_ref.detach(), atol=1e-5))
        self.assertNotIn("amp_mean_expert_d_gap", stats_batched)
        for k, v in per_t_ref.items():
            self.assertAlmostEqual(stats_batched[k], v, places=5)
        self.assertAlmostEqual(
            stats_batched["amp_mean_expert_d"],
            float(torch.stack(exp_means).mean().item()),
            places=5,
        )
        self.assertAlmostEqual(
            stats_batched["amp_mean_policy_d"],
            float(torch.stack(pol_means).mean().item()),
            places=5,
        )
        for gb, gr in zip(grads_batched, grads_ref, strict=True):
            self.assertTrue(torch.allclose(gb, gr, atol=1e-5))

    def test_balanced_clip_sampling_prevents_long_clip_dominance(self) -> None:
        import numpy as np
        from ssr_mjlab.models.amp import MotionClipDataset

        torch.manual_seed(0)
        # Short clip (value +1.0, 10 frames -> 6 windows) vs long clip (value -1.0, 200 frames -> 196 windows)
        short_clip = np.ones((10, 63), dtype=np.float32)
        long_clip = -np.ones((200, 63), dtype=np.float32)
        ds_bal = MotionClipDataset({0: [short_clip, long_clip]}, balanced_sampling=True)
        samples = ds_bal.sample(torch.zeros(4000, dtype=torch.long))
        frac_short = float((samples[:, 0] > 0.0).float().mean().item())
        # Should be ~0.50 (not 6/202 = 0.03)
        self.assertGreater(frac_short, 0.42)
        self.assertLess(frac_short, 0.58)

    def test_from_directory_balanced_sampling(self) -> None:
        from pathlib import Path
        import tempfile
        import numpy as np
        from ssr_mjlab.models.amp import MotionClipDataset
        from ssr_mjlab.terrains.config import TERRAIN_TYPES

        with tempfile.TemporaryDirectory() as tmp:
            for tname in TERRAIN_TYPES:
                tdir = Path(tmp) / tname
                tdir.mkdir()
                np.savez(tdir / "short.npz", frames=np.ones((10, 63), dtype=np.float32))
                np.savez(tdir / "long.npz", frames=-np.ones((120, 63), dtype=np.float32))
            ds = MotionClipDataset.from_directory(Path(tmp), device="cpu", balanced_sampling=True)
            t_ids = torch.arange(5, dtype=torch.long).repeat(8)
            batch = ds.sample(t_ids)
            self.assertEqual(batch.shape, (40, 315))
            self.assertTrue(torch.isfinite(batch).all())

    def test_amp_replay_buffer_ring_overwrite_and_sample(self) -> None:
        from ssr_mjlab.models.amp import AmpReplayBuffer

        buf = AmpReplayBuffer(capacity=10, obs_dim=315, device="cpu")
        self.assertEqual(len(buf), 0)
        empty_x, empty_t = buf.sample(4)
        self.assertEqual(empty_x.shape, (0, 315))
        self.assertEqual(empty_t.shape, (0,))

        # Insert 6 items -> size 6
        buf.insert(torch.ones(6, 315), torch.zeros(6, dtype=torch.long))
        self.assertEqual(len(buf), 6)
        # Insert 7 more items -> wraps around, size capped at 10
        buf.insert(torch.full((7, 315), 2.0), torch.full((7,), 3, dtype=torch.long))
        self.assertEqual(len(buf), 10)
        self.assertEqual(buf.ptr, 3)

        x_s, t_s = buf.sample(32)
        self.assertEqual(x_s.shape, (32, 315))
        self.assertEqual(t_s.shape, (32,))
        # Values must only come from inserted items (1.0 or 2.0)
        self.assertTrue(((x_s[:, 0] == 1.0) | (x_s[:, 0] == 2.0)).all())

        # Over-capacity batch keeps latest `capacity` rows cleanly
        big_x = torch.arange(15, dtype=torch.float32).unsqueeze(1).expand(15, 315)
        big_t = torch.arange(15, dtype=torch.long) % 5
        buf.insert(big_x, big_t)
        self.assertEqual(len(buf), 10)
        self.assertEqual(float(buf.obs[0, 0].item()), 5.0)
        self.assertEqual(float(buf.obs[-1, 0].item()), 14.0)

    def test_amp_normalizer_filters_non_finite_rows(self) -> None:
        from ssr_mjlab.models.amp import AmpObsNormalizer

        norm = AmpObsNormalizer(dim=6)
        x = torch.ones(4, 6)
        x[1, 2] = float("nan")
        x[3, 0] = float("inf")
        norm.update(x)
        self.assertTrue(torch.isfinite(norm.mean).all())
        self.assertTrue(torch.isfinite(norm.var).all())
        # Only 2 valid rows should have been counted
        self.assertAlmostEqual(float(norm.count.item()), 2.0 + 1e-4, places=3)
        self.assertTrue(torch.allclose(norm.mean, torch.ones(6), atol=1e-3))

    def test_real_amp_dataset_loads_if_present(self) -> None:
        import sys
        from ssr_mjlab import REPO_ROOT
        from ssr_mjlab.models.amp import MotionClipDataset

        ds_dir = REPO_ROOT / "assets" / "amp_dataset"
        if not ds_dir.is_dir():
            self.skipTest("Bundled assets/amp_dataset not present")
        ds = MotionClipDataset.from_directory(ds_dir, device="cpu", balanced_sampling=True)
        amp = TerrainMultiDiscriminatorAMP(normalize_obs=True)
        t_ids = torch.arange(5, dtype=torch.long).repeat(16)
        exp = ds.sample(t_ids)
        pol = exp + 0.05 * torch.randn_like(exp)
        amp.update_normalizer(exp, pol)
        r_s = amp.compute_style_reward(pol, t_ids)
        loss, stats = amp.compute_discriminator_loss(exp, pol, t_ids, gp_coef=20.0)
        self.assertEqual(exp.shape, (80, 315))
        self.assertTrue(((r_s >= 0.0) & (r_s <= 1.0)).all())
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("amp_mean_expert_d_platform", stats)

        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from audit_amp_dataset import audit_dataset

        ok, report = audit_dataset(ds_dir)
        self.assertTrue(ok, f"AMP dataset audit errors: {report['errors']}")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        for tname, tstats in report["terrains"].items():
            self.assertEqual(
                tstats["soft_joint_pos_violation_rate"],
                0.0,
                f"{tname} has soft joint limit violations",
            )
            self.assertLess(
                tstats["knee_lt_10deg_pct"],
                15.0,
                f"{tname} has excessive straight-knee frames",
            )
            self.assertGreaterEqual(
                tstats["knee_deg_p10"],
                9.0,
                f"{tname} knee p10 too low",
            )


if __name__ == "__main__":
    unittest.main()
