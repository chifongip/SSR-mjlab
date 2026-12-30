"""Recurrent cross-modal C2-equivariant encoder, decoders, and velocity estimator (Table 8 & 9)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssr_mjlab.models.equivariant_layers import (
    EquivariantCNN,
    EquivariantGRU,
    EquivariantLinear,
    EquivariantMLP,
)
from ssr_mjlab.models.symmetry import reorganize_proprio_history, symmetric_concat

PROPRIO_DIM: int = 72


def _mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class EquivariantEncoder(nn.Module):
    """Cross-modal C2-equivariant encoder with 3 latent heads and DreamWaQ-style training decoders."""

    def __init__(self, proprio_history_len: int = 5):
        super().__init__()
        self.proprio_history_len = proprio_history_len
        reorg_dim = 84 * proprio_history_len  # 420 for h=5

        # Table 8 branches
        self.proprio_encoder = EquivariantMLP(
            reorg_dim, (512, 256, 128), 128, nn.ELU, activate_output=True
        )
        self.depth_encoder = EquivariantCNN()  # 36x36 -> 128
        self.temporal_encoder = EquivariantGRU(input_size=256, hidden_size=256)
        self.fusion_encoder = EquivariantMLP(
            256, (512, 256, 128), 48, nn.ELU, activate_output=True
        )

        # Three symmetry-structured latent heads (16 dims each -> 48 total)
        self.head_f = EquivariantLinear(48, 16)
        self.head_b = EquivariantLinear(48, 16)
        self.head_p_mu = EquivariantLinear(48, 16)
        self.head_p_logvar = EquivariantLinear(48, 16)

        # Training-only decoders (DreamWaQ [40] expanding ELU architecture)
        self.decoder_b = _mlp(16, (128, 256), 180)
        self.decoder_f = _mlp(16, (64, 128), 100)
        self.decoder_p = _mlp(16, (64, 128), PROPRIO_DIM)

    def _project_latent_heads(
        self, h_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project fusion features through the 4 latent heads in FP32 when CUDA autocast is active."""
        if torch.is_autocast_enabled("cuda"):
            with torch.amp.autocast("cuda", enabled=False):
                h_f32 = h_feat.float()
                z_f = self.head_f(h_f32)
                z_b = self.head_b(h_f32)
                mu_p = self.head_p_mu(h_f32)
                logvar_p = self.head_p_logvar(h_f32).clamp(-10.0, 2.0)
                return z_f, z_b, mu_p, logvar_p
        z_f = self.head_f(h_feat)
        z_b = self.head_b(h_feat)
        mu_p = self.head_p_mu(h_feat).float()
        logvar_p = self.head_p_logvar(h_feat).float().clamp(-10.0, 2.0)
        return z_f, z_b, mu_p, logvar_p

    def encode_step(
        self,
        proprio_history: torch.Tensor,  # [B, h, 72]
        depth_img: torch.Tensor,  # [B, 1, 36, 36]
        gru_h: torch.Tensor | None = None,
        *,
        sample_vae: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward pass returning (z_hat [B, 48], next_gru_h [B, 256], mu_p, logvar_p)."""
        o_bar = reorganize_proprio_history(proprio_history)
        u_p = self.proprio_encoder(o_bar)
        u_v = self.depth_encoder(depth_img)
        fused_in = symmetric_concat(u_p, u_v)  # [B, 256]
        gru_out, next_h = self.temporal_encoder(fused_in, gru_h)
        h_feat = self.fusion_encoder(gru_out)

        z_f, z_b, mu_p, logvar_p = self._project_latent_heads(h_feat)

        if sample_vae:
            std_p = torch.exp(0.5 * logvar_p)
            z_p = mu_p + std_p * torch.randn_like(std_p)
        else:
            z_p = mu_p

        z_hat = torch.cat([z_f.float(), z_b.float(), z_p], dim=-1)
        return z_hat, next_h, mu_p, logvar_p

    def forward_sequence(
        self,
        proprio_history_seq: torch.Tensor,  # [T, B, h, 72]
        depth_seq: torch.Tensor,  # [T, B, 1, 36, 36]
        dones_seq: torch.Tensor | None = None,  # [T, B] bool
        h0: torch.Tensor | None = None,
        *,
        sample_vae: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recurrent sequence forward returning (z_seq [T,B,48], final_h, mu_p [T,B,16], logvar_p)."""
        t_steps, b = proprio_history_seq.shape[:2]
        o_bar = reorganize_proprio_history(
            proprio_history_seq.reshape(t_steps * b, self.proprio_history_len, 72)
        )
        u_p = self.proprio_encoder(o_bar).view(t_steps, b, 128)
        u_v = self.depth_encoder(depth_seq.reshape(t_steps * b, 1, 36, 36)).view(
            t_steps, b, 128
        )
        fused_in = symmetric_concat(u_p, u_v)  # [T, B, 256]
        gru_out, final_h = self.temporal_encoder(fused_in, h0, dones=dones_seq)
        h_feat = self.fusion_encoder(gru_out.reshape(t_steps * b, 256))

        z_f_flat, z_b_flat, mu_p_flat, logvar_p_flat = self._project_latent_heads(h_feat)
        z_f = z_f_flat.view(t_steps, b, 16)
        z_b = z_b_flat.view(t_steps, b, 16)
        mu_p = mu_p_flat.view(t_steps, b, 16)
        logvar_p = logvar_p_flat.view(t_steps, b, 16)

        if sample_vae:
            std_p = torch.exp(0.5 * logvar_p)
            z_p = mu_p + std_p * torch.randn_like(std_p)
        else:
            z_p = mu_p

        z_seq = torch.cat([z_f.float(), z_b.float(), z_p], dim=-1)
        return z_seq, final_h, mu_p, logvar_p

    def decode(self, z_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode (pred_hb [...,180], pred_hf [...,100], pred_next_proprio [...,72])."""
        z_f32 = z_hat.float()
        z_f = z_f32[..., 0:16]
        z_b = z_f32[..., 16:32]
        z_p = z_f32[..., 32:48]
        return self.decoder_b(z_b), self.decoder_f(z_f), self.decoder_p(z_p)

    def compute_prediction_loss(
        self,
        z_hat: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
        target_hb: torch.Tensor,
        target_hf: torch.Tensor,
        target_next_proprio: torch.Tensor,
        *,
        hb_coef: float = 2.0,
        hf_coef: float = 1.0,
        proprio_coef: float = 5.0,
        kl_coef: float = 1.0,
        return_tensors: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | dict[str, torch.Tensor]]:
        """Exact Table 9 hybrid prediction + ELBO-normalized VAE KL losses."""
        pred_hb, pred_hf, pred_np = self.decode(z_hat)
        loss_hb = F.mse_loss(pred_hb.float(), target_hb.float())
        loss_hf = F.mse_loss(pred_hf.float(), target_hf.float())
        loss_np = F.mse_loss(pred_np.float(), target_next_proprio.float())
        mu_f = mu_p.float()
        logvar_f = logvar_p.float()
        loss_kl = -0.5 * torch.sum(
            1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=-1
        ).mean()
        # Normalize KL by proprioception dim (72) to match F.mse_loss mean reduction (ELBO consistency)
        total = (
            hb_coef * loss_hb
            + hf_coef * loss_hf
            + proprio_coef * loss_np
            + kl_coef * (loss_kl / float(PROPRIO_DIM))
        )
        if return_tensors:
            stats_t: dict[str, torch.Tensor] = {
                "loss_hb": loss_hb.detach(),
                "loss_hf": loss_hf.detach(),
                "loss_next_proprio": loss_np.detach(),
                "loss_kl": loss_kl.detach(),
            }
            return total, stats_t
        stats: dict[str, float] = {
            "loss_hb": float(loss_hb.item()),
            "loss_hf": float(loss_hf.item()),
            "loss_next_proprio": float(loss_np.item()),
            "loss_kl": float(loss_kl.item()),
        }
        return total, stats


class VelocityEstimator(nn.Module):
    """Base linear velocity estimator MLP[512, 256, 128] -> 3 (Table 8)."""

    def __init__(self, proprio_history_len: int = 5):
        super().__init__()
        self.net = _mlp(72 * proprio_history_len, (512, 256, 128), 3)

    def forward(self, proprio_history: torch.Tensor) -> torch.Tensor:
        h = proprio_history.reshape(*proprio_history.shape[:-2], -1)
        for layer in self.net[:-1]:
            h = layer(h)
        if torch.is_autocast_enabled("cuda"):
            with torch.amp.autocast("cuda", enabled=False):
                return self.net[-1](h.float())
        return self.net[-1](h)
