"""SSR PPO update with Latent-Space Symmetry Augmentation and 4 separate Adam optimizers."""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

from ssr_mjlab.learning.config import SsrTrainCfg, configure_torch_precision
from ssr_mjlab.learning.distributed import (
    CoalescedGradAllReducer,
    DistContext,
    all_reduce_tensor_mean,
)
from ssr_mjlab.learning.storage import RolloutStorage
from ssr_mjlab.models.amp import (
    AmpReplayBuffer,
    MotionClipDataset,
    TerrainMultiDiscriminatorAMP,
)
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
from ssr_mjlab.terrains.config import TERRAIN_TYPES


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
        self.precision = configure_torch_precision(cfg.precision)
        self._use_bf16 = bool(self.precision == "bf16" and self.device.type == "cuda")
        self._use_fused_adam = bool(self.device.type == "cuda")

        self.encoder = EquivariantEncoder(cfg.proprio_history_len).to(self.device)
        self.estimator = VelocityEstimator(cfg.proprio_history_len).to(self.device)
        self.actor = MoEActor(min_std=cfg.min_std, init_std=cfg.init_std).to(self.device)
        self.critics = MultiCritic().to(self.device)
        self.foothold = FootholdImaginationModel().to(self.device)
        self.amp = (
            TerrainMultiDiscriminatorAMP(
                history_len=cfg.amp_history_len,
                normalize_obs=cfg.amp_normalize_obs,
            ).to(self.device)
            if cfg.use_amp
            else None
        )
        self.amp_dataset = amp_dataset
        self.amp_replay_buffer: AmpReplayBuffer | None = None

        # Table 9: four separate Adam optimizers initialized at lr = 5e-4 (standard rsl_rl PPO optimizer).
        self.opt_ppo = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critics.parameters()),
            lr=cfg.learning_rate,
            fused=self._use_fused_adam,
        )
        self.opt_encoder_est = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.estimator.parameters()),
            lr=cfg.learning_rate,
            fused=self._use_fused_adam,
        )
        self.opt_foothold = torch.optim.Adam(
            self.foothold.parameters(),
            lr=cfg.learning_rate,
            fused=self._use_fused_adam,
        )
        self.opt_amp = (
            torch.optim.Adam(
                self.amp.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.amp_weight_decay,
                fused=self._use_fused_adam,
            )
            if self.amp is not None
            else None
        )
        self.ppo_lr = cfg.learning_rate

        # Coalesced single-buffer gradient reducers (skip inactive critic_style when use_amp=False)
        active_critic_params = (
            list(self.critics.parameters())
            if cfg.use_amp
            else list(self.critics.critic_locomotion.parameters())
            + list(self.critics.critic_foothold.parameters())
        )
        self._active_critic_params = active_critic_params
        self._ppo_reducer = CoalescedGradAllReducer(
            list(self.actor.parameters()) + active_critic_params, dist_ctx
        )
        self._enc_est_params = list(self.encoder.parameters()) + list(self.estimator.parameters())
        self._enc_reducer = CoalescedGradAllReducer(self._enc_est_params, dist_ctx)
        self._fi_reducer = CoalescedGradAllReducer(self.foothold.parameters(), dist_ctx)
        self._amp_reducer = (
            CoalescedGradAllReducer(self.amp.parameters(), dist_ctx)
            if self.amp is not None
            else None
        )

        # Compile bound forward/loss callables only (keeps raw nn.Module state_dict & ONNX untouched)
        if cfg.compile_models and self.device.type == "cuda":
            self._ppo_fwd_fn = torch.compile(self._ppo_forward_loss, dynamic=False)
            self._enc_fwd_fn = torch.compile(self._enc_forward_loss, dynamic=False)
            self._fi_fwd_fn = torch.compile(self._fi_forward_loss, dynamic=False)
        else:
            self._ppo_fwd_fn = self._ppo_forward_loss
            self._enc_fwd_fn = self._enc_forward_loss
            self._fi_fwd_fn = self._fi_forward_loss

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
        """Standard rsl_rl symmetric per-mini-batch adaptive KL schedule."""
        desired = self.cfg.desired_kl
        if desired <= 0.0:
            return
        if kl_mean > desired * 2.0:
            self.ppo_lr = max(self.cfg.min_lr, self.ppo_lr / 1.5)
        elif 0.0 < kl_mean < desired / 2.0:
            self.ppo_lr = min(self.cfg.max_lr, self.ppo_lr * 1.5)
        for param_group in self.opt_ppo.param_groups:
            param_group["lr"] = self.ppo_lr

    def _ppo_forward_loss(
        self,
        obs_orig: torch.Tensor,
        priv_orig: torch.Tensor,
        act_orig: torch.Tensor,
        mean_orig: torch.Tensor,
        std_orig: torch.Tensor,
        logp_orig: torch.Tensor,
        adv_orig: torch.Tensor,
        ret_l_orig: torch.Tensor,
        ret_f_orig: torch.Tensor,
        ret_s_orig: torch.Tensor,
        val_l_orig: torch.Tensor,
        val_f_orig: torch.Tensor,
        val_s_orig: torch.Tensor,
        symmetry_loss_coef: float,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        cfg = self.cfg
        obs_mirr = mirror_actor_obs(obs_orig)
        priv_mirr = mirror_privileged_state(priv_orig)
        act_mirr = mirror_action(act_orig)

        obs_aug = torch.cat([obs_orig, obs_mirr], dim=0)
        priv_aug = torch.cat([priv_orig, priv_mirr], dim=0)
        act_aug = torch.cat([act_orig, act_mirr], dim=0)
        # True sampling density of a^g = M_a(a) is pi_old(a | o) since |det(J_{M_a})| = 1 (rsl_rl [8]).
        old_logp_aug = logp_orig.repeat(2)
        adv_aug = adv_orig.repeat(2)
        ret_l_aug = ret_l_orig.repeat(2)
        ret_f_aug = ret_f_orig.repeat(2)

        orig_b = obs_orig.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            new_logp, entropy, new_mean, new_std, gate_weights = (
                self.actor.evaluate_with_gate(obs_aug, act_aug)
            )
            v_l_raw, v_f_raw, v_s_raw = self.critics(priv_aug, include_style=cfg.use_amp)

        # Keep KL, PPO ratio, value loss, entropy, and symmetry loss strictly in FP32
        v_l = v_l_raw.float()
        v_f = v_f_raw.float()
        with torch.no_grad():
            new_mean_orig_kl = new_mean[:orig_b]
            new_std_orig_kl = new_std[:orig_b]
            kl = (
                torch.log(new_std_orig_kl / std_orig.clamp(min=1e-8))
                + (std_orig.pow(2) + (mean_orig - new_mean_orig_kl).pow(2))
                / (2.0 * new_std_orig_kl.pow(2).clamp(min=1e-8))
                - 0.5
            ).clamp(min=0.0).sum(dim=-1).mean()

        ratio = torch.exp((new_logp - old_logp_aug).clamp(-20.0, 20.0))
        surr1 = -adv_aug * ratio
        surr2 = -adv_aug * ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
        loss_surr = torch.max(surr1, surr2).mean()

        if cfg.use_clipped_value_loss:
            loss_v = self._clipped_value_loss(
                v_l, val_l_orig.repeat(2), ret_l_aug, cfg.clip_param
            ) + self._clipped_value_loss(
                v_f, val_f_orig.repeat(2), ret_f_aug, cfg.clip_param
            )
            if cfg.use_amp:
                loss_v = loss_v + self._clipped_value_loss(
                    v_s_raw.float(), val_s_orig.repeat(2), ret_s_orig.repeat(2), cfg.clip_param
                )
        else:
            loss_v = F.mse_loss(v_l, ret_l_aug) + F.mse_loss(v_f, ret_f_aug)
            if cfg.use_amp:
                loss_v = loss_v + F.mse_loss(v_s_raw.float(), ret_s_orig.repeat(2))

        ent_orig = entropy[:orig_b].mean()
        loss_ent = -ent_orig
        total_ppo = (
            loss_surr + cfg.value_loss_coef * loss_v + cfg.entropy_coef * loss_ent
        )

        new_mean_orig = new_mean[:orig_b]
        new_mean_mirr = new_mean[orig_b:]
        if symmetry_loss_coef > 0.0:
            target_mean_mirr = mirror_action(new_mean_orig).detach()
            loss_sym = F.mse_loss(new_mean_mirr, target_mean_mirr)
            total_ppo = total_ppo + symmetry_loss_coef * loss_sym
        else:
            with torch.no_grad():
                target_mean_mirr = mirror_action(new_mean_orig)
                loss_sym = F.mse_loss(new_mean_mirr, target_mean_mirr)

        with torch.no_grad():
            mirr_err = (new_mean_mirr - target_mean_mirr).abs().mean()
            act_mean_abs = new_mean_orig.abs().mean()
            gate_mean = gate_weights.detach().mean(dim=0)

        return (
            total_ppo,
            kl,
            loss_surr.detach(),
            loss_v.detach(),
            ent_orig.detach(),
            loss_sym.detach(),
            mirr_err,
            act_mean_abs,
            gate_mean,
        )

    def _enc_forward_loss(
        self,
        proprio_history: torch.Tensor,
        depth: torch.Tensor,
        dones: torch.Tensor,
        init_gru_h: torch.Tensor,
        priv_seq: torch.Tensor,
        next_proprio: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        cfg = self.cfg
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            z_seq, _, mu_p, logvar_p = self.encoder.forward_sequence(
                proprio_history,
                depth,
                dones_seq=dones,
                h0=init_gru_h,
                sample_vae=True,
            )
            v_pred = self.estimator(proprio_history)
            v_pred_m = self.estimator(mirror_proprio(proprio_history))

        target_hb = priv_seq[..., 95:275]
        target_hf = priv_seq[..., 275:375]
        loss_enc, enc_stats = self.encoder.compute_prediction_loss(
            z_seq,
            mu_p,
            logvar_p,
            target_hb,
            target_hf,
            next_proprio,
            hb_coef=cfg.hb_mse_coef,
            hf_coef=cfg.hf_mse_coef,
            proprio_coef=cfg.next_proprio_mse_coef,
            kl_coef=cfg.kl_coef,
            return_tensors=True,
        )
        target_v = priv_seq[..., 72:75].float()
        loss_vel = 0.5 * (
            F.mse_loss(v_pred.float(), target_v)
            + F.mse_loss(v_pred_m.float(), mirror_velocity(target_v))
        )
        total_enc = loss_enc + cfg.vel_mse_coef * loss_vel
        return (
            total_enc,
            loss_enc.detach(),
            enc_stats["loss_hb"],
            enc_stats["loss_hf"],
            enc_stats["loss_next_proprio"],
            enc_stats["loss_kl"],
            loss_vel.detach(),
        )

    def _fi_forward_loss(
        self,
        priv_fi: torch.Tensor,
        act_fi: torch.Tensor,
        tgt_fi: torch.Tensor,
        val_fi: torch.Tensor,
    ) -> torch.Tensor:
        priv_fi_aug = torch.cat([priv_fi, mirror_privileged_state(priv_fi)], dim=0)
        act_fi_aug = torch.cat([act_fi, mirror_action(act_fi)], dim=0)
        tgt_fi_aug = torch.cat([tgt_fi, mirror_foothold_targets(tgt_fi)], dim=0)
        val_fi_aug = torch.cat([val_fi, mirror_foothold_valid(val_fi)], dim=0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            mu, sigma = self.foothold(priv_fi_aug, act_fi_aug)
        # gaussian_nll_loss returns 0.0 (with zero grad) when val_fi_aug is all False
        return gaussian_nll_loss(mu.float(), sigma.float(), tgt_fi_aug.float(), val_fi_aug)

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
        ppo_acc = torch.zeros(8, device=self.device)
        kl_sum = 0.0
        ppo_updates = 0
        sym_coef = float(cfg.symmetry_loss_coef)

        # 1. PPO + Multi-Critic with Latent-Space Symmetry Augmentation (Sec. 3.3, standard rsl_rl [8])
        for batch in storage.mini_batch_generator(
            cfg.num_mini_batches, cfg.num_learning_epochs
        ):
            (
                total_ppo,
                kl,
                loss_surr,
                loss_v,
                ent_orig,
                loss_sym,
                mirr_err,
                act_mean_abs,
                gate_mean,
            ) = self._ppo_fwd_fn(
                batch["actor_obs"],
                batch["privileged"],
                batch["actions"],
                batch["old_means"],
                batch["old_stds"],
                batch["old_log_probs"],
                batch["advantages"],
                batch["returns_l"],
                batch["returns_f"],
                batch["returns_s"],
                batch["values_l"],
                batch["values_f"],
                batch["values_s"],
                sym_coef,
            )

            # Pack adaptive KL and non-finite guard into ONE 2-element all_reduce + host read
            sync_vec = torch.stack(
                [kl.float(), (~torch.isfinite(total_ppo)).to(torch.float32)]
            )
            all_reduce_tensor_mean(sync_vec, self.dist_ctx)
            kl_mean, nonfinite_frac = sync_vec.tolist()
            self._adjust_learning_rate(kl_mean)

            if nonfinite_frac > 0.0:
                warnings.warn(
                    "Non-finite PPO loss detected; skipping optimizer step for this mini-batch.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            self.opt_ppo.zero_grad(set_to_none=True)
            total_ppo.backward()
            self._ppo_reducer.reduce()
            grad_norm_actor = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), cfg.max_grad_norm
            )
            grad_norm_critic = torch.nn.utils.clip_grad_norm_(
                self._active_critic_params, cfg.max_grad_norm
            )
            self.opt_ppo.step()

            with torch.no_grad():
                ppo_acc[0] += loss_surr
                ppo_acc[1] += loss_v
                ppo_acc[2] += ent_orig
                ppo_acc[3] += loss_sym
                ppo_acc[4] += grad_norm_actor
                ppo_acc[5] += grad_norm_critic
                ppo_acc[6] += mirr_err
                ppo_acc[7] += act_mean_abs
                gate_prob_accum += gate_mean
            kl_sum += kl_mean
            ppo_updates += 1

        denom_ppo = max(ppo_updates, 1)
        ppo_vals = (ppo_acc / denom_ppo).tolist()
        metrics["loss_surrogate"] = float(ppo_vals[0])
        metrics["loss_value"] = float(ppo_vals[1])
        metrics["loss_entropy"] = float(ppo_vals[2])
        metrics["loss_symmetry"] = float(ppo_vals[3])
        metrics["kl_mean"] = float(kl_sum / denom_ppo)
        metrics["grad_norm_actor"] = float(ppo_vals[4])
        metrics["grad_norm_critic"] = float(ppo_vals[5])
        metrics["policy/mirror_action_err"] = float(ppo_vals[6])
        metrics["policy/action_mean_abs"] = float(ppo_vals[7])
        gate_probs = (gate_prob_accum / denom_ppo).tolist()
        for e_idx, g_prob in enumerate(gate_probs):
            metrics[f"policy/expert_{e_idx}_prob"] = float(g_prob)

        # 2. Equivariant Encoder + Velocity Estimator update (sequence chunks)
        enc_acc = torch.zeros(6, device=self.device)
        enc_updates = 0
        for sbatch in storage.sequence_batch_generator(
            cfg.num_mini_batches, num_epochs=cfg.num_encoder_epochs
        ):
            (
                total_enc,
                loss_enc,
                loss_hb,
                loss_hf,
                loss_np,
                loss_kl,
                loss_vel,
            ) = self._enc_fwd_fn(
                sbatch["proprio_history"],
                sbatch["depth"],
                sbatch["dones"],
                sbatch["init_gru_h"],
                sbatch["privileged"],
                sbatch["next_proprio"],
            )

            self.opt_encoder_est.zero_grad(set_to_none=True)
            total_enc.backward()
            self._enc_reducer.reduce()
            enc_grad_norm = torch.nn.utils.clip_grad_norm_(
                self._enc_est_params, cfg.max_grad_norm
            )
            # IEEE-754 NaN propagates identically across all ranks via _enc_reducer.reduce()
            if not bool(torch.isfinite(enc_grad_norm).item()):
                warnings.warn(
                    "Non-finite encoder/estimator gradient detected; skipping optimizer step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            self.opt_encoder_est.step()

            with torch.no_grad():
                enc_acc[0] += loss_enc
                enc_acc[1] += loss_hb
                enc_acc[2] += loss_hf
                enc_acc[3] += loss_np
                enc_acc[4] += loss_kl
                enc_acc[5] += loss_vel
            enc_updates += 1

        enc_vals = (enc_acc / max(enc_updates, 1)).tolist()
        metrics["loss_encoder"] = float(enc_vals[0])
        metrics["loss_enc_hb"] = float(enc_vals[1])
        metrics["loss_enc_hf"] = float(enc_vals[2])
        metrics["loss_enc_np"] = float(enc_vals[3])
        metrics["loss_enc_kl"] = float(enc_vals[4])
        metrics["loss_velocity"] = float(enc_vals[5])

        # 3. Foothold Imagination Model update (swing-only targets + C2 mirror augmentation)
        fi_loss_acc = torch.zeros(1, device=self.device)
        fi_updates = 0
        for batch in storage.mini_batch_generator(cfg.num_mini_batches, num_epochs=1):
            priv_fi = batch["privileged"]
            act_fi = batch["actions"].clamp(-ACTION_CLIP, ACTION_CLIP)
            tgt_fi = batch["foothold_targets"]
            val_fi = batch["foothold_valid"]

            local_has_valid = val_fi.any().to(torch.float32).reshape(1)
            all_reduce_tensor_mean(local_has_valid, self.dist_ctx)
            if float(local_has_valid.item()) <= 0.0:
                continue

            loss_fi = self._fi_fwd_fn(priv_fi, act_fi, tgt_fi, val_fi)
            self.opt_foothold.zero_grad(set_to_none=True)
            loss_fi.backward()
            self._fi_reducer.reduce()
            fi_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.foothold.parameters(), cfg.max_grad_norm
            )
            if not bool(torch.isfinite(fi_grad_norm).item()):
                warnings.warn(
                    "Non-finite foothold gradient detected; skipping optimizer step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            self.opt_foothold.step()
            fi_loss_acc += loss_fi.detach()
            fi_updates += 1

        metrics["loss_foothold_nll"] = float((fi_loss_acc / max(fi_updates, 1)).item())

        # 4. Multi-Discriminator AMP update (ONLY when use_amp=True and dataset present; FP32+TF32 for 2nd-order GP)
        if (
            self.amp is not None
            and self.opt_amp is not None
            and self.amp_dataset is not None
            and self._amp_reducer is not None
        ):
            amp_updates = 0
            num_terrains = self.amp.num_terrains
            amp_scalar_acc = torch.zeros(6, device=self.device, dtype=torch.float32)
            amp_t_exp_acc = torch.zeros(num_terrains, device=self.device, dtype=torch.float32)
            amp_t_pol_acc = torch.zeros(num_terrains, device=self.device, dtype=torch.float32)
            amp_t_cnt_acc = torch.zeros(num_terrains, device=self.device, dtype=torch.float32)
            total_samples = storage.num_steps * storage.num_envs
            flat_amp = storage.amp_obs.reshape(total_samples, -1)
            flat_t = storage.terrain_types.reshape(total_samples)

            finite_mask = torch.isfinite(flat_amp).all(dim=-1)
            valid_amp = flat_amp[finite_mask]
            valid_t = flat_t[finite_mask]

            # Update RunningMeanStd normalizer once per iteration on fresh (expert, policy) samples
            # so stats never double-count replay draws or drift mid-iteration.
            fresh_expert = self.amp_dataset.sample(valid_t)
            self.amp.update_normalizer(fresh_expert, valid_amp, dist_ctx=self.dist_ctx)

            # Lazily allocate per-rank policy replay buffer (bounded for small smoke/unit runs)
            if cfg.amp_replay_buffer_size > 0:
                if self.amp_replay_buffer is None:
                    per_rank_cap = max(
                        total_samples,
                        math.ceil(cfg.amp_replay_buffer_size / max(1, self.dist_ctx.world_size)),
                    )
                    per_rank_cap = min(per_rank_cap, max(1, total_samples * 10))
                    self.amp_replay_buffer = AmpReplayBuffer(
                        capacity=per_rank_cap,
                        obs_dim=flat_amp.shape[-1],
                        device=self.device,
                    )
                self.amp_replay_buffer.insert(valid_amp, valid_t)

            per_rank_batch = max(
                1, math.ceil(cfg.amp_batch_size / max(1, self.dist_ctx.world_size))
            )
            num_amp_updates = max(1, int(cfg.amp_num_updates))
            for _ in range(num_amp_updates):
                if self.amp_replay_buffer is not None and len(self.amp_replay_buffer) > 0:
                    bsize = min(per_rank_batch, len(self.amp_replay_buffer))
                    policy_psi, t_ids = self.amp_replay_buffer.sample(bsize)
                elif len(valid_amp) > 0:
                    bsize = min(per_rank_batch, len(valid_amp))
                    ridx = torch.randint(0, len(valid_amp), (bsize,), device=self.device)
                    policy_psi, t_ids = valid_amp[ridx], valid_t[ridx]
                else:
                    policy_psi = flat_amp[:0]
                    t_ids = flat_t[:0]

                expert_psi = self.amp_dataset.sample(t_ids)
                loss_amp, stat5, exp_t_mean, pol_t_mean, valid_t_mask = (
                    self.amp._compute_discriminator_loss_core(
                        expert_psi,
                        policy_psi,
                        t_ids,
                        gp_coef=cfg.amp_gp_coef,
                        need_stats=True,
                    )
                )

                self.opt_amp.zero_grad(set_to_none=True)
                loss_amp.backward()
                self._amp_reducer.reduce()
                assert valid_t_mask is not None
                global_t_valid = valid_t_mask.to(dtype=torch.float32).clone()
                all_reduce_tensor_mean(global_t_valid, self.dist_ctx)
                amp_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.amp.parameters(), cfg.max_grad_norm
                )
                # Pack global terrain presence + finite-grad flag into ONE host sync; IEEE-754 NaN propagates identically across ranks
                guard_vals = torch.cat(
                    (
                        global_t_valid,
                        torch.isfinite(amp_grad_norm).to(dtype=torch.float32).reshape(1),
                    )
                ).tolist()
                if guard_vals[-1] < 0.5:
                    warnings.warn(
                        "Non-finite AMP discriminator loss/gradient detected; skipping optimizer step.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                # Skip weight_decay on discriminators with zero samples globally across all ranks (Sec. 3.4, Table 9)
                for tid in range(self.amp.num_terrains):
                    if guard_vals[tid] == 0.0:
                        for p in self.amp.discriminators[tid].parameters():
                            p.grad = None
                self.opt_amp.step()
                with torch.no_grad():
                    amp_scalar_acc[0] += loss_amp.detach().float()
                    assert (
                        stat5 is not None
                        and exp_t_mean is not None
                        and pol_t_mean is not None
                        and valid_t_mask is not None
                    )
                    amp_scalar_acc[1:6] += stat5.float()
                    t_valid_f = valid_t_mask.to(torch.float32)
                    amp_t_exp_acc += exp_t_mean.float() * t_valid_f
                    amp_t_pol_acc += pol_t_mean.float() * t_valid_f
                    amp_t_cnt_acc += t_valid_f
                amp_updates += 1

            # Pack all 6 global + 3*num_terrains per-terrain diagnostics into ONE deadlock-free all_reduce
            denom_amp = float(max(amp_updates, 1))
            t_has = (amp_t_cnt_acc > 0.0).to(torch.float32)
            t_denom = amp_t_cnt_acc.clamp(min=1.0)
            amp_pack = torch.cat(
                (
                    amp_scalar_acc / denom_amp,
                    (amp_t_exp_acc / t_denom) * t_has,
                    (amp_t_pol_acc / t_denom) * t_has,
                    t_has,
                )
            )
            all_reduce_tensor_mean(amp_pack, self.dist_ctx)
            vals = amp_pack.tolist()
            metrics["loss_amp"] = float(vals[0])
            if amp_updates > 0:
                metrics["loss_amp_expert"] = float(vals[1])
                metrics["loss_amp_policy"] = float(vals[2])
                metrics["loss_amp_gp"] = float(vals[3])
                metrics["amp/expert_d"] = float(vals[4])
                metrics["amp/policy_d"] = float(vals[5])
                for tid in range(min(num_terrains, len(TERRAIN_TYPES))):
                    g_w = vals[6 + 2 * num_terrains + tid]
                    if g_w > 0.0:
                        tname = TERRAIN_TYPES[tid]
                        metrics[f"amp/expert_d_{tname}"] = float(vals[6 + tid] / g_w)
                        metrics[f"amp/policy_d_{tname}"] = float(
                            vals[6 + num_terrains + tid] / g_w
                        )

        metrics["ppo_lr"] = float(self.ppo_lr)
        return metrics
