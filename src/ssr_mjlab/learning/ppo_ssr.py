"""SSR PPO update with Latent-Space Symmetry Augmentation and 4 separate Adam optimizers."""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

from ssr_mjlab.learning.config import SsrTrainCfg
from ssr_mjlab.learning.distributed import DistContext, all_reduce_grads, all_reduce_mean
from ssr_mjlab.learning.storage import RolloutStorage
from ssr_mjlab.models.amp import MotionClipDataset, TerrainMultiDiscriminatorAMP
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.foothold import FootholdImaginationModel, gaussian_nll_loss
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.models.multi_critic import MultiCritic
from ssr_mjlab.models.symmetry import (
    mirror_action,
    mirror_actor_obs,
    mirror_foothold_targets,
    mirror_foothold_valid,
    mirror_privileged_state,
    mirror_proprio,
    mirror_velocity,
)
from ssr_mjlab.robots.x2_ultra.config import ACTION_CLIP


class SsrPPO:
    """Four-optimizer update engine implementing SSR Sec. 3.1-3.4 and Appendix A.5."""

    def __init__(
        self,
        cfg: SsrTrainCfg,
        dist_ctx: DistContext,
        *,
        amp_dataset: MotionClipDataset | None = None,
    ):
        self.cfg = cfg
        self.dist_ctx = dist_ctx
        self.device = torch.device(dist_ctx.device)

        self.encoder = EquivariantEncoder(cfg.proprio_history_len).to(self.device)
        self.estimator = VelocityEstimator(cfg.proprio_history_len).to(self.device)
        self.actor = MoEActor(min_std=cfg.min_std, init_std=cfg.init_std).to(self.device)
        self.critics = MultiCritic().to(self.device)
        self.foothold = FootholdImaginationModel().to(self.device)
        self.amp = (
            TerrainMultiDiscriminatorAMP().to(self.device) if cfg.use_amp else None
        )
        self.amp_dataset = amp_dataset

        # Table 9: four separate Adam optimizers initialized at lr = 5e-4 (standard rsl_rl PPO optimizer).
        self.opt_ppo = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critics.parameters()),
            lr=cfg.learning_rate,
        )
        self.opt_encoder_est = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.estimator.parameters()),
            lr=cfg.learning_rate,
        )
        self.opt_foothold = torch.optim.Adam(
            self.foothold.parameters(), lr=cfg.learning_rate
        )
        self.opt_amp = (
            torch.optim.Adam(
                self.amp.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.amp_weight_decay,
            )
            if self.amp is not None
            else None
        )
        self.ppo_lr = cfg.learning_rate

    @staticmethod
    def _clipped_value_loss(
        values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        clip_param: float,
    ) -> torch.Tensor:
        """Standard rsl_rl clipped value function loss."""
        value_clipped = old_values + (values - old_values).clamp(-clip_param, clip_param)
        loss_unclipped = (values - returns).pow(2)
        loss_clipped = (value_clipped - returns).pow(2)
        return torch.max(loss_unclipped, loss_clipped).mean()

    def _adjust_learning_rate(self, kl_mean: float) -> None:
        """Symmetric per-epoch adaptive KL schedule."""
        desired = self.cfg.desired_kl
        if desired <= 0.0:
            return
        if kl_mean > desired * 2.0:
            self.ppo_lr = max(self.cfg.min_lr, self.ppo_lr / 1.5)
        elif 0.0 < kl_mean < desired / 2.0:
            self.ppo_lr = min(self.cfg.max_lr, self.ppo_lr * 1.5)
        for param_group in self.opt_ppo.param_groups:
            param_group["lr"] = self.ppo_lr

    def update(self, storage: RolloutStorage) -> dict[str, float]:
        cfg = self.cfg
        num_experts = self.actor.num_experts
        metrics: dict[str, float] = {
            "loss_surrogate": 0.0,
            "loss_value": 0.0,
            "loss_entropy": 0.0,
            "loss_symmetry": 0.0,
            "kl_mean": 0.0,
            "loss_encoder": 0.0,
            "loss_enc_hb": 0.0,
            "loss_enc_hf": 0.0,
            "loss_enc_np": 0.0,
            "loss_enc_kl": 0.0,
            "loss_velocity": 0.0,
            "loss_foothold_nll": 0.0,
            "grad_norm_actor": 0.0,
            "grad_norm_critic": 0.0,
            "policy/mirror_action_err": 0.0,
            "policy/action_mean_abs": 0.0,
        }
        gate_prob_accum = torch.zeros(num_experts, device=self.device)
        ppo_updates = 0

        # 1. PPO + Multi-Critic with Latent-Space Symmetry Augmentation (Sec. 3.3, standard rsl_rl [8])
        for _epoch in range(cfg.num_learning_epochs):
            epoch_kl_sum = 0.0
            epoch_kl_cnt = 0
            for batch in storage.mini_batch_generator(cfg.num_mini_batches, num_epochs=1):
                obs_orig = batch["actor_obs"]
                priv_orig = batch["privileged"]
                act_orig = batch["actions"]
                mean_orig = batch["old_means"]
                std_orig = batch["old_stds"]
                logp_orig = batch["old_log_probs"]

                obs_mirr = mirror_actor_obs(obs_orig)
                priv_mirr = mirror_privileged_state(priv_orig)
                act_mirr = mirror_action(act_orig)

                obs_aug = torch.cat([obs_orig, obs_mirr], dim=0)
                priv_aug = torch.cat([priv_orig, priv_mirr], dim=0)
                act_aug = torch.cat([act_orig, act_mirr], dim=0)
                # True sampling density of a^g = M_a(a) is pi_old(a | o) since |det(J_{M_a})| = 1 (rsl_rl [8]).
                old_logp_aug = logp_orig.repeat(2)
                adv_aug = batch["advantages"].repeat(2)
                ret_l_aug = batch["returns_l"].repeat(2)
                ret_f_aug = batch["returns_f"].repeat(2)
                ret_s_aug = batch["returns_s"].repeat(2)

                orig_b = obs_orig.shape[0]
                new_logp, entropy, new_mean, new_std, gate_weights = (
                    self.actor.evaluate_with_gate(obs_aug, act_aug)
                )
                # Evaluate KL and entropy on the original slice matching rsl_rl PPO ([8])
                with torch.no_grad():
                    new_mean_orig_kl = new_mean[:orig_b]
                    new_std_orig_kl = new_std[:orig_b]
                    kl = (
                        torch.log(new_std_orig_kl / std_orig.clamp(min=1e-8))
                        + (std_orig.pow(2) + (mean_orig - new_mean_orig_kl).pow(2))
                        / (2.0 * new_std_orig_kl.pow(2).clamp(min=1e-8))
                        - 0.5
                    ).clamp(min=0.0).sum(dim=-1).mean()
                kl_mean = all_reduce_mean(float(kl.item()), self.dist_ctx)
                epoch_kl_sum += kl_mean
                epoch_kl_cnt += 1

                ratio = torch.exp((new_logp - old_logp_aug).clamp(-20.0, 20.0))
                surr1 = -adv_aug * ratio
                surr2 = -adv_aug * ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
                loss_surr = torch.max(surr1, surr2).mean()

                v_l, v_f, v_s = self.critics(priv_aug)
                if cfg.use_clipped_value_loss:
                    loss_v = self._clipped_value_loss(
                        v_l, batch["values_l"].repeat(2), ret_l_aug, cfg.clip_param
                    ) + self._clipped_value_loss(
                        v_f, batch["values_f"].repeat(2), ret_f_aug, cfg.clip_param
                    )
                    if cfg.use_amp:
                        loss_v = loss_v + self._clipped_value_loss(
                            v_s, batch["values_s"].repeat(2), ret_s_aug, cfg.clip_param
                        )
                else:
                    loss_v = F.mse_loss(v_l, ret_l_aug) + F.mse_loss(v_f, ret_f_aug)
                    if cfg.use_amp:
                        loss_v = loss_v + F.mse_loss(v_s, ret_s_aug)

                ent_orig = entropy[:orig_b].mean()
                loss_ent = -ent_orig
                total_ppo = (
                    loss_surr
                    + cfg.value_loss_coef * loss_v
                    + cfg.entropy_coef * loss_ent
                )

                new_mean_orig = new_mean[:orig_b]
                new_mean_mirr = new_mean[orig_b:]
                if cfg.symmetry_loss_coef > 0.0:
                    target_mean_mirr = mirror_action(new_mean_orig).detach()
                    loss_sym = F.mse_loss(new_mean_mirr, target_mean_mirr)
                    total_ppo = total_ppo + cfg.symmetry_loss_coef * loss_sym
                else:
                    with torch.no_grad():
                        target_mean_mirr = mirror_action(new_mean_orig)
                        loss_sym = F.mse_loss(new_mean_mirr, target_mean_mirr)

                if all_reduce_mean(0.0 if torch.isfinite(total_ppo) else 1.0, self.dist_ctx) > 0.0:
                    warnings.warn(
                        "Non-finite PPO loss detected; skipping optimizer step for this mini-batch.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue

                self.opt_ppo.zero_grad()
                total_ppo.backward()
                all_reduce_grads(self.actor, self.dist_ctx)
                all_reduce_grads(self.critics, self.dist_ctx)
                grad_norm_actor = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), cfg.max_grad_norm
                )
                grad_norm_critic = torch.nn.utils.clip_grad_norm_(
                    self.critics.parameters(), cfg.max_grad_norm
                )
                self.opt_ppo.step()

                with torch.no_grad():
                    mirr_err = float((new_mean_mirr - target_mean_mirr).abs().mean().item())
                    act_mean_abs = float(new_mean_orig.abs().mean().item())
                    gate_prob_accum += gate_weights.detach().mean(dim=0)

                metrics["loss_surrogate"] += float(loss_surr.item())
                metrics["loss_value"] += float(loss_v.item())
                metrics["loss_entropy"] += float(ent_orig.item())
                metrics["loss_symmetry"] += float(loss_sym.item())
                metrics["kl_mean"] += kl_mean
                metrics["grad_norm_actor"] += float(grad_norm_actor.item())
                metrics["grad_norm_critic"] += float(grad_norm_critic.item())
                metrics["policy/mirror_action_err"] += mirr_err
                metrics["policy/action_mean_abs"] += act_mean_abs
                ppo_updates += 1

            if epoch_kl_cnt > 0:
                self._adjust_learning_rate(epoch_kl_sum / epoch_kl_cnt)

        denom_ppo = max(ppo_updates, 1)
        for k in (
            "loss_surrogate",
            "loss_value",
            "loss_entropy",
            "loss_symmetry",
            "kl_mean",
            "grad_norm_actor",
            "grad_norm_critic",
            "policy/mirror_action_err",
            "policy/action_mean_abs",
        ):
            metrics[k] /= denom_ppo
        gate_probs = (gate_prob_accum / denom_ppo).tolist()
        for e_idx, g_prob in enumerate(gate_probs):
            metrics[f"policy/expert_{e_idx}_prob"] = float(g_prob)

        # 2. Equivariant Encoder + Velocity Estimator update (sequence chunks)
        enc_updates = 0
        for sbatch in storage.sequence_batch_generator(
            cfg.num_mini_batches, num_epochs=cfg.num_encoder_epochs
        ):
            z_seq, _, mu_p, logvar_p = self.encoder.forward_sequence(
                sbatch["proprio_history"],
                sbatch["depth"],
                dones_seq=sbatch["dones"],
                h0=sbatch["init_gru_h"],
                sample_vae=True,
            )
            priv_seq = sbatch["privileged"]
            target_hb = priv_seq[..., 95:275]
            target_hf = priv_seq[..., 275:375]
            target_next_p = sbatch["next_proprio"]
            loss_enc, enc_stats = self.encoder.compute_prediction_loss(
                z_seq,
                mu_p,
                logvar_p,
                target_hb,
                target_hf,
                target_next_p,
                hb_coef=cfg.hb_mse_coef,
                hf_coef=cfg.hf_mse_coef,
                proprio_coef=cfg.next_proprio_mse_coef,
                kl_coef=cfg.kl_coef,
            )

            v_pred = self.estimator(sbatch["proprio_history"])
            v_pred_m = self.estimator(mirror_proprio(sbatch["proprio_history"]))
            target_v = priv_seq[..., 72:75]
            loss_vel = 0.5 * (
                F.mse_loss(v_pred, target_v)
                + F.mse_loss(v_pred_m, mirror_velocity(target_v))
            )
            total_enc = loss_enc + cfg.vel_mse_coef * loss_vel

            if all_reduce_mean(0.0 if torch.isfinite(total_enc) else 1.0, self.dist_ctx) > 0.0:
                warnings.warn(
                    "Non-finite encoder/estimator loss detected; skipping optimizer step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            self.opt_encoder_est.zero_grad()
            total_enc.backward()
            all_reduce_grads(self.encoder, self.dist_ctx)
            all_reduce_grads(self.estimator, self.dist_ctx)
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.estimator.parameters()),
                cfg.max_grad_norm,
            )
            self.opt_encoder_est.step()

            metrics["loss_encoder"] += float(loss_enc.item())
            metrics["loss_enc_hb"] += enc_stats["loss_hb"]
            metrics["loss_enc_hf"] += enc_stats["loss_hf"]
            metrics["loss_enc_np"] += enc_stats["loss_next_proprio"]
            metrics["loss_enc_kl"] += enc_stats["loss_kl"]
            metrics["loss_velocity"] += float(loss_vel.item())
            enc_updates += 1

        for k in (
            "loss_encoder",
            "loss_enc_hb",
            "loss_enc_hf",
            "loss_enc_np",
            "loss_enc_kl",
            "loss_velocity",
        ):
            metrics[k] /= max(enc_updates, 1)

        # 3. Foothold Imagination Model update (swing-only targets + C2 mirror augmentation)
        fi_updates = 0
        for batch in storage.mini_batch_generator(cfg.num_mini_batches, num_epochs=1):
            priv_fi = batch["privileged"]
            act_fi = batch["actions"].clamp(-ACTION_CLIP, ACTION_CLIP)
            tgt_fi = batch["foothold_targets"]
            val_fi = batch["foothold_valid"]

            priv_fi_aug = torch.cat([priv_fi, mirror_privileged_state(priv_fi)], dim=0)
            act_fi_aug = torch.cat([act_fi, mirror_action(act_fi)], dim=0)
            tgt_fi_aug = torch.cat([tgt_fi, mirror_foothold_targets(tgt_fi)], dim=0)
            val_fi_aug = torch.cat([val_fi, mirror_foothold_valid(val_fi)], dim=0)

            local_has_valid = bool(val_fi_aug.any().item())
            global_has_valid = (
                all_reduce_mean(1.0 if local_has_valid else 0.0, self.dist_ctx) > 0.0
            )
            if not global_has_valid:
                continue

            mu, sigma = self.foothold(priv_fi_aug, act_fi_aug)
            if local_has_valid:
                loss_fi = gaussian_nll_loss(mu, sigma, tgt_fi_aug, val_fi_aug)
            else:
                # Zero-grad dummy path keeps DDP all_reduce_grads synchronized when only other ranks have swing frames.
                loss_fi = 0.0 * (mu.sum() + sigma.sum())
            if all_reduce_mean(0.0 if torch.isfinite(loss_fi) else 1.0, self.dist_ctx) > 0.0:
                warnings.warn(
                    "Non-finite foothold loss detected; skipping optimizer step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            self.opt_foothold.zero_grad()
            loss_fi.backward()
            all_reduce_grads(self.foothold, self.dist_ctx)
            torch.nn.utils.clip_grad_norm_(self.foothold.parameters(), cfg.max_grad_norm)
            self.opt_foothold.step()
            metrics["loss_foothold_nll"] += float(loss_fi.item())
            fi_updates += 1

        metrics["loss_foothold_nll"] /= max(fi_updates, 1)

        # 4. Multi-Discriminator AMP update (ONLY when use_amp=True and dataset present)
        if self.amp is not None and self.opt_amp is not None and self.amp_dataset is not None:
            amp_updates = 0
            amp_loss_sum = 0.0
            total_samples = storage.num_steps * storage.num_envs
            flat_amp = storage.amp_obs.reshape(total_samples, -1)
            flat_t = storage.terrain_types.reshape(total_samples)
            perm = torch.randperm(total_samples, device=self.device)
            num_amp_batches = max(1, math.ceil(total_samples / max(1, cfg.amp_batch_size)))
            for idx in torch.tensor_split(perm, num_amp_batches):
                if len(idx) == 0:
                    continue
                policy_psi = flat_amp[idx]
                t_ids = flat_t[idx]
                expert_psi = self.amp_dataset.sample(t_ids)
                loss_amp, _ = self.amp.compute_discriminator_loss(
                    expert_psi, policy_psi, t_ids, gp_coef=cfg.amp_gp_coef
                )
                self.opt_amp.zero_grad()
                loss_amp.backward()
                all_reduce_grads(self.amp, self.dist_ctx)
                torch.nn.utils.clip_grad_norm_(self.amp.parameters(), cfg.max_grad_norm)
                self.opt_amp.step()
                amp_loss_sum += float(loss_amp.item())
                amp_updates += 1
            metrics["loss_amp"] = amp_loss_sum / max(amp_updates, 1)

        metrics["ppo_lr"] = float(self.ppo_lr)
        return metrics
