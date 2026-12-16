"""Unit tests verifying C2 mirror involutions and strict <1e-5 equivariance across all encoder modules."""

from __future__ import annotations

import unittest

import torch

from ssr_mjlab.models.encoder import EquivariantEncoder
from ssr_mjlab.models.equivariant_layers import (
    EquivariantCNN,
    EquivariantGRU,
    EquivariantLiftConv2d,
    EquivariantLinear,
    EquivariantMLP,
    EquivariantNonLiftConv2d,
)
from ssr_mjlab.models.symmetry import (
    mirror_action,
    mirror_actor_obs,
    mirror_amp_history,
    mirror_channels,
    mirror_foothold_targets,
    mirror_foothold_valid,
    mirror_image_2d,
    mirror_joint_block,
    mirror_latent,
    mirror_privileged_state,
    mirror_proprio,
    reorganize_proprio_history,
    symmetric_concat,
)


class TestSymmetryAndEquivariance(unittest.TestCase):
    def test_mirror_operators_are_exact_involutions(self) -> None:
        torch.manual_seed(0)
        b = 12
        j = torch.randn(b, 21)
        self.assertTrue(torch.equal(mirror_joint_block(mirror_joint_block(j)), j))
        self.assertTrue(torch.equal(mirror_action(mirror_action(j)), j))

        op = torch.randn(b, 72)
        self.assertTrue(torch.equal(mirror_proprio(mirror_proprio(op)), op))

        z = torch.randn(b, 48)
        self.assertTrue(torch.equal(mirror_latent(mirror_latent(z)), z))

        oa = torch.randn(b, 123)
        self.assertTrue(torch.equal(mirror_actor_obs(mirror_actor_obs(oa)), oa))

        s = torch.randn(b, 375)
        self.assertTrue(torch.equal(mirror_privileged_state(mirror_privileged_state(s)), s))

        psi = torch.randn(b, 315)
        self.assertTrue(torch.equal(mirror_amp_history(mirror_amp_history(psi)), psi))

        img = torch.randn(b, 1, 36, 36)
        self.assertTrue(torch.equal(mirror_image_2d(mirror_image_2d(img)), img))

        ft = torch.randn(b, 2, 2)
        ft_m = mirror_foothold_targets(ft)
        self.assertTrue(torch.equal(mirror_foothold_targets(ft_m), ft))
        self.assertTrue(torch.allclose(ft_m[:, 0, 0], ft[:, 1, 0]))
        self.assertTrue(torch.allclose(ft_m[:, 0, 1], -ft[:, 1, 1]))
        fv = torch.randint(0, 2, (b, 2), dtype=torch.bool)
        self.assertTrue(torch.equal(mirror_foothold_valid(mirror_foothold_valid(fv)), fv))
        self.assertTrue(torch.equal(mirror_foothold_valid(fv)[:, 0], fv[:, 1]))

        # Test T(M_p(o_p_hist)) == M_c(T(o_p_hist))
        op_hist = torch.randn(b, 5, 72)
        lhs = reorganize_proprio_history(mirror_proprio(op_hist))
        rhs = mirror_channels(reorganize_proprio_history(op_hist))
        self.assertLess((lhs - rhs).abs().max().item(), 1e-6)

        # Test symmetric_concat preservation: M_c(u (+) v) == (M_c u) (+) (M_c v)
        u = torch.randn(b, 128)
        v = torch.randn(b, 64)
        self.assertTrue(
            torch.equal(
                mirror_channels(symmetric_concat(u, v)),
                symmetric_concat(mirror_channels(u), mirror_channels(v)),
            )
        )

    def test_layerwise_and_full_encoder_equivariance(self) -> None:
        torch.manual_seed(7)
        b = 8

        lin = EquivariantLinear(64, 32)
        x = torch.randn(b, 64)
        self.assertLess((lin(mirror_channels(x)) - mirror_channels(lin(x))).abs().max().item(), 1e-5)

        mlp = EquivariantMLP(64, [128, 64], 32)
        self.assertLess((mlp(mirror_channels(x)) - mirror_channels(mlp(x))).abs().max().item(), 1e-5)

        gru = EquivariantGRU(input_size=64, hidden_size=128)
        x_seq = torch.randn(6, b, 64)
        h0 = torch.randn(b, 128)
        out1, h1 = gru(x_seq, h0)
        out2, h2 = gru(mirror_channels(x_seq), mirror_channels(h0))
        self.assertLess((out2 - mirror_channels(out1)).abs().max().item(), 1e-5)
        self.assertLess((h2 - mirror_channels(h1)).abs().max().item(), 1e-5)

        lift = EquivariantLiftConv2d(1, 32, kernel_size=8, stride=4, padding=0)
        img = torch.randn(b, 1, 36, 36)
        self.assertLess(
            (lift(mirror_image_2d(img)) - mirror_channels(mirror_image_2d(lift(img)), dim=-3)).abs().max().item(),
            1e-5,
        )

        nl = EquivariantNonLiftConv2d(32, 64, kernel_size=4, stride=2, padding=0)
        fmap = torch.randn(b, 32, 8, 8)
        self.assertLess(
            (nl(mirror_channels(mirror_image_2d(fmap), dim=-3)) - mirror_channels(mirror_image_2d(nl(fmap)), dim=-3)).abs().max().item(),
            1e-5,
        )

        cnn = EquivariantCNN()
        c_out1 = cnn(img)
        c_out2 = cnn(mirror_image_2d(img))
        self.assertEqual(c_out1.shape, (b, 128))
        self.assertLess((c_out2 - mirror_channels(c_out1)).abs().max().item(), 1e-5)

        # Full recurrent cross-modal EquivariantEncoder (all 3 latent heads)
        enc = EquivariantEncoder(proprio_history_len=5).eval()
        op_hist = torch.randn(b, 5, 72)
        h_init = torch.randn(b, 256)
        z1, h_n1, _, _ = enc.encode_step(op_hist, img, h_init, sample_vae=False)
        z2, h_n2, _, _ = enc.encode_step(
            mirror_proprio(op_hist), mirror_image_2d(img), mirror_channels(h_init), sample_vae=False
        )
        self.assertEqual(z1.shape, (b, 48))
        self.assertLess((z2 - mirror_latent(z1)).abs().max().item(), 1e-5)
        self.assertLess((h_n2 - mirror_channels(h_n1)).abs().max().item(), 1e-5)

        # Multi-step sequence rollout equivariance with done resets
        t_steps = 5
        seq_op = torch.randn(t_steps, b, 5, 72)
        seq_img = torch.randn(t_steps, b, 1, 36, 36)
        dones = torch.zeros(t_steps, b, dtype=torch.bool)
        dones[2, 3] = True
        zs1, hs1, _, _ = enc.forward_sequence(seq_op, seq_img, dones_seq=dones, sample_vae=False)
        zs2, hs2, _, _ = enc.forward_sequence(
            mirror_proprio(seq_op), mirror_image_2d(seq_img), dones_seq=dones, sample_vae=False
        )
        self.assertLess((zs2 - mirror_latent(zs1)).abs().max().item(), 1e-5)
        self.assertLess((hs2 - mirror_channels(hs1)).abs().max().item(), 1e-5)

    def test_moe_actor_min_std_non_zero_grad_and_vae_kl_sum(self) -> None:
        from ssr_mjlab.models.moe_actor import MoEActor

        # 1. MoEActor std near min_std=0.2 must still receive non-zero positive/negative gradients
        actor = MoEActor(min_std=0.2, init_std=1.0)
        with torch.no_grad():
            actor.raw_std.fill_(-8.0)  # std ~ 0.200335
        std_before = actor.get_std().detach().clone()
        self.assertTrue(torch.all(std_before >= 0.2))
        loss_up = -10.0 * actor.get_std().sum()
        loss_up.backward()
        self.assertIsNotNone(actor.raw_std.grad)
        self.assertGreater(float(actor.raw_std.grad.abs().min().item()), 1e-4)

        # 2. EquivariantEncoder VAE KL must sum over the 16 latent dims:
        # For mu=1.0, logvar=0.0 across 16 dims, analytical D_KL = 0.5 * sum(1^2) = 8.0
        enc = EquivariantEncoder(proprio_history_len=5)
        z = torch.zeros(2, 1, 48)
        mu_p = torch.ones(2, 1, 16)
        logvar_p = torch.zeros(2, 1, 16)
        _, stats = enc.compute_prediction_loss(
            z,
            mu_p,
            logvar_p,
            torch.zeros(2, 1, 180),
            torch.zeros(2, 1, 100),
            torch.zeros(2, 1, 72),
        )
        self.assertAlmostEqual(stats["loss_kl"], 8.0, delta=1e-4)

    def test_vae_elbo_avoids_posterior_collapse_and_reduces_np_loss(self) -> None:
        torch.manual_seed(42)
        enc = EquivariantEncoder(proprio_history_len=5)
        opt = torch.optim.Adam(enc.parameters(), lr=2e-3)
        # Structured synthetic dataset where next state depends deterministically on history
        b = 32
        base_feat = torch.randn(b, 1, 72)
        op_hist = base_feat.expand(b, 5, 72).clone()
        img = torch.zeros(b, 1, 36, 36)
        target_hb = torch.zeros(b, 180)
        target_hf = torch.zeros(b, 100)
        target_np = (0.8 * base_feat.squeeze(1)).clone()

        first_np = None
        last_np = None
        for _ in range(80):
            z, _, mu_p, logvar_p = enc.encode_step(op_hist, img, sample_vae=True)
            loss, stats = enc.compute_prediction_loss(
                z, mu_p, logvar_p, target_hb, target_hf, target_np
            )
            if first_np is None:
                first_np = stats["loss_next_proprio"]
            last_np = stats["loss_next_proprio"]
            opt.zero_grad()
            loss.backward()
            opt.step()

        assert first_np is not None and last_np is not None
        self.assertLess(last_np, first_np * 0.5)
        with torch.no_grad():
            _, _, mu_p_eval, logvar_p_eval = enc.encode_step(op_hist, img, sample_vae=False)
        # Posterior must carry meaningful signal (not collapsed to mu~0, std~1)
        self.assertGreater(float(mu_p_eval.pow(2).mean().sqrt().item()), 0.1)
        self.assertLess(float(torch.exp(0.5 * logvar_p_eval).mean().item()), 0.95)


if __name__ == "__main__":
    unittest.main()
