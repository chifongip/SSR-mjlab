"""Single-stage SSR trainer loop, DDP sync, foothold gate, TensorBoard/W&B, and checkpoints."""

from __future__ import annotations

from pathlib import Path
import time
import warnings

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from ssr_mjlab.learning.config import SsrTrainCfg
from ssr_mjlab.learning.distributed import (
    DistContext,
    all_reduce_mean,
    broadcast_module,
)
from ssr_mjlab.learning.logger import SsrLogger
from ssr_mjlab.learning.ppo_ssr import SsrPPO
from ssr_mjlab.learning.storage import RolloutStorage
from ssr_mjlab.models.amp import MotionClipDataset
from ssr_mjlab.robots.x2_ultra.config import (
    ACTION_CLIP,
    DEFAULT_CAMERA_PRESET,
    get_camera_mount,
)
from ssr_mjlab.terrains.config import (
    TERRAIN_COLUMN_TO_ID,
    TERRAIN_SUBTYPE_COLUMNS,
    TERRAIN_TYPES,
)


def resolve_checkpoint_camera_preset(
    ckpt: dict | None,
    cli_camera: str | None = None,
) -> str:
    """Resolve and validate camera preset against checkpoint metadata.

    Legacy checkpoints without ``camera_preset`` default to ``'waist'``. When ``cli_camera``
    is ``None``, the checkpoint's preset is adopted automatically; when both are present and
    disagree, raises ``ValueError`` to prevent silent camera/model mismatches.
    """
    if ckpt is None:
        return str(get_camera_mount(cli_camera or DEFAULT_CAMERA_PRESET)["preset"])
    ckpt_cam = str(
        get_camera_mount(str(ckpt.get("camera_preset", DEFAULT_CAMERA_PRESET)))["preset"]
    )
    if cli_camera is None:
        return ckpt_cam
    req_cam = str(get_camera_mount(cli_camera)["preset"])
    if req_cam != ckpt_cam:
        raise ValueError(
            f"Camera preset mismatch: requested --camera {req_cam!r}, "
            f"but checkpoint was trained with camera_preset={ckpt_cam!r}."
        )
    return req_cam


class SsrTrainer:
    """Orchestrates rollout collection, foothold activation, and 4-optimizer SSR updates."""

    def __init__(
        self,
        env,
        cfg: SsrTrainCfg,
        dist_ctx: DistContext,
        *,
        amp_dataset: MotionClipDataset | None = None,
    ):
        self.env = env
        self.cfg = cfg
        self.dist_ctx = dist_ctx
        self.device = torch.device(dist_ctx.device)
        self.iteration = 0

        self.ppo = SsrPPO(cfg, dist_ctx, amp_dataset=amp_dataset)
        for mod in (
            self.ppo.encoder,
            self.ppo.estimator,
            self.ppo.actor,
            self.ppo.critics,
            self.ppo.foothold,
        ):
            broadcast_module(mod, dist_ctx)
        if self.ppo.amp is not None:
            broadcast_module(self.ppo.amp, dist_ctx)

        if cfg.use_amp and self.ppo.amp is not None:
            env.amp_style_fn = self.ppo.amp.compute_style_reward
        else:
            env.amp_style_fn = None

        self.storage = RolloutStorage(
            cfg.num_steps_per_iter,
            env.num_envs,
            self.device,
            proprio_history_len=cfg.proprio_history_len,
            depth_shape=(1, env.cfg.depth_cfg.height, env.cfg.depth_cfg.width),
        )

        self.log_dir = Path(cfg.log_dir)
        self.logger = SsrLogger(
            log_dir=self.log_dir,
            cfg=cfg,
            env_cfg=getattr(env, "cfg", None),
            num_envs=env.num_envs,
            dist_ctx=dist_ctx,
            device=self.device,
        )
        if dist_ctx.is_main:
            self.logger.init_logging_writer()

        # Align rollout precision identically with PPO/Encoder/Foothold updates across eager & compiled modes
        self._use_rollout_bf16 = self.ppo._use_bf16
        if cfg.compile_models and self.device.type == "cuda":
            self._rollout_infer_fn = torch.compile(self._rollout_infer_step, dynamic=False)
        else:
            self._rollout_infer_fn = self._rollout_infer_step

    @property
    def writer(self) -> SummaryWriter | None:
        return self.logger.writer

    def _build_actor_obs(
        self, obs: dict[str, torch.Tensor], gru_h: torch.Tensor, *, sample_vae: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with (
            torch.no_grad(),
            torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self._use_rollout_bf16
            ),
        ):
            z_hat, next_h, _, _ = self.ppo.encoder.encode_step(
                obs["proprio_history"], obs["depth"], gru_h, sample_vae=sample_vae
            )
            v_hat = self.ppo.estimator(obs["proprio_history"]).float()
            actor_obs = torch.cat([obs["proprio"], v_hat, z_hat], dim=-1)
        return actor_obs.float(), next_h.float()

    def _rollout_infer_step(
        self,
        proprio: torch.Tensor,
        proprio_history: torch.Tensor,
        depth: torch.Tensor,
        gru_h: torch.Tensor,
        priv: torch.Tensor,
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
        torch.Tensor,
        torch.Tensor,
    ]:
        # Use BF16 autocast when compiled (matches PPO/Encoder training precision) while keeping
        # Normal sampling, VAE outputs, GRU hidden state, and returned rollout tensors in FP32.
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self._use_rollout_bf16
        ):
            z_hat, next_h, _, _ = self.ppo.encoder.encode_step(
                proprio_history, depth, gru_h, sample_vae=False
            )
            v_hat = self.ppo.estimator(proprio_history).float()
            actor_obs = torch.cat([proprio, v_hat, z_hat], dim=-1)
            actions, log_probs, means = self.ppo.actor.act(actor_obs)
            stds = self.ppo.actor.get_std().float().unsqueeze(0).expand_as(means)
            v_l, v_f, v_s = self.ppo.critics(priv, include_style=self.cfg.use_amp)
            mu_b, sigma = self.ppo.foothold(
                priv, actions.clamp(-ACTION_CLIP, ACTION_CLIP)
            )
        return (
            actor_obs.float(),
            next_h.float(),
            actions.float(),
            log_probs.float(),
            means.float(),
            stds,
            v_l.float(),
            v_f.float(),
            v_s.float(),
            mu_b.float(),
            sigma.float(),
        )

    def train(self, max_iterations: int | None = None) -> list[dict[str, float]]:
        target_iters = (
            self.cfg.max_iterations if max_iterations is None else max_iterations
        )
        obs, _ = self.env.reset()
        gru_h = torch.zeros(self.env.num_envs, 256, device=self.device)
        history: list[dict[str, float]] = []

        start_iter = self.iteration
        total_iter = start_iter + target_iters
        try:
            for it in range(start_iter, total_iter):
                t_collect_start = time.perf_counter()
                self.storage.clear(gru_h)

                for _ in range(self.cfg.num_steps_per_iter):
                    with torch.no_grad():
                        priv = obs["privileged"]
                        (
                            actor_obs,
                            next_h,
                            actions,
                            log_probs,
                            means,
                            stds,
                            v_l,
                            v_f,
                            v_s,
                            mu_b,
                            sigma,
                        ) = self._rollout_infer_fn(
                            obs["proprio"],
                            obs["proprio_history"],
                            obs["depth"],
                            gru_h,
                            priv,
                        )
                        if hasattr(self.env, "root_pos_w"):
                            root_pos_t = self.env.root_pos_w.clone()
                            root_quat_t = self.env.root_quat_w.clone()
                        else:
                            robot = self.env.scene["robot"]
                            root_pos_t = robot.data.root_link_pos_w.clone()
                            root_quat_t = robot.data.root_link_quat_w.clone()

                    next_obs, rewards, dones, extras = self.env.step(
                        actions, imagined_mu_b=mu_b, imagined_sigma=sigma
                    )
                    next_proprio = extras["final_obs"]["proprio"]
                    self.logger.process_env_step(
                        rewards,
                        dones,
                        extras,
                        foothold_active=self.env.ssr_curriculum.foothold_active,
                    )

                    boot_mask = extras["time_outs"]
                    bv_l = v_l.clone()
                    bv_f = v_f.clone()
                    bv_s = v_s.clone()
                    if boot_mask.any():
                        with (
                            torch.no_grad(),
                            torch.amp.autocast(
                                "cuda",
                                dtype=torch.bfloat16,
                                enabled=self._use_rollout_bf16,
                            ),
                        ):
                            tb_l, tb_f, tb_s = self.ppo.critics(
                                extras["final_obs"]["privileged"][boot_mask],
                                include_style=self.cfg.use_amp,
                            )
                        bv_l[boot_mask] = tb_l.float()
                        bv_f[boot_mask] = tb_f.float()
                        bv_s[boot_mask] = tb_s.float()

                    self.storage.add(
                        proprio=obs["proprio"],
                        next_proprio=next_proprio,
                        proprio_history=obs["proprio_history"],
                        depth=obs["depth"],
                        privileged=priv,
                        actor_obs=actor_obs,
                        actions=actions,
                        old_log_probs=log_probs,
                        old_means=means,
                        old_stds=stds,
                        values_l=v_l,
                        values_f=v_f,
                        values_s=v_s,
                        boot_values_l=bv_l,
                        boot_values_f=bv_f,
                        boot_values_s=bv_s,
                        rewards_l=rewards["locomotion"],
                        rewards_f=rewards["foothold"],
                        rewards_s=rewards["style"],
                        dones=dones,
                        time_outs=extras["time_outs"],
                        root_pos_w=root_pos_t,
                        root_quat_w=root_quat_t,
                        foot_sole_pos_w=extras["pre_reset_foot_sole_pos_w"],
                        foot_contacts=extras["pre_reset_foot_contact"],
                        amp_obs=extras["final_obs"]["amp_obs"],
                        terrain_types=extras["final_obs"]["terrain_type"],
                    )

                    gru_h = torch.where(dones.unsqueeze(-1), torch.zeros_like(next_h), next_h)
                    obs = next_obs

                with (
                    torch.no_grad(),
                    torch.amp.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                        enabled=self._use_rollout_bf16,
                    ),
                ):
                    last_v_l, last_v_f, last_v_s = self.ppo.critics(
                        obs["privileged"], include_style=self.cfg.use_amp
                    )
                last_v_l = last_v_l.float()
                last_v_f = last_v_f.float()
                last_v_s = last_v_s.float()

                # Cross-rank Foothold activation check: permanently enabled once global mean level > 2
                global_mean_level = all_reduce_mean(
                    self.env.ssr_curriculum.mean_terrain_level, self.dist_ctx
                )
                foothold_active = self.env.ssr_curriculum.update_foothold_gate(
                    global_mean_level
                )

                self.storage.compute_future_foothold_targets()
                w_f = self.cfg.w_foothold if foothold_active else 0.0
                w_s = self.cfg.w_style if self.cfg.use_amp else 0.0
                self.storage.compute_returns_and_advantages(
                    last_v_l,
                    last_v_f,
                    last_v_s,
                    gamma=self.cfg.gamma,
                    gae_lambda=self.cfg.gae_lambda,
                    w_l=self.cfg.w_locomotion,
                    w_f=w_f,
                    w_s=w_s,
                    compute_style_returns=self.cfg.use_amp,
                )
                t_learn_start = time.perf_counter()
                collect_time = t_learn_start - t_collect_start

                loss_dict = self.ppo.update(self.storage)
                learn_time = time.perf_counter() - t_learn_start
                elapsed = collect_time + learn_time
                steps_total = (
                    self.cfg.num_steps_per_iter
                    * self.env.num_envs
                    * self.dist_ctx.world_size
                )

                mean_r_l = all_reduce_mean(
                    float(self.storage.rewards_l.mean().item()), self.dist_ctx
                )
                mean_r_f = all_reduce_mean(
                    float(self.storage.rewards_f.mean().item()), self.dist_ctx
                )
                mean_r_s = all_reduce_mean(
                    float(self.storage.rewards_s.mean().item()), self.dist_ctx
                )

                metrics = dict(loss_dict)
                metrics["mean_reward_l"] = mean_r_l
                metrics["mean_reward_f"] = mean_r_f
                metrics["mean_reward_s"] = mean_r_s
                metrics["global_mean_terrain_level"] = global_mean_level
                metrics["foothold_active"] = float(foothold_active)
                metrics["collect_time"] = float(collect_time)
                metrics["learn_time"] = float(learn_time)
                metrics["fps"] = float(steps_total / max(elapsed, 1e-6))

                self.iteration = it + 1
                history.append(metrics)

                curriculum_stats = self._gather_global_curriculum_stats(global_mean_level)
                self.logger.log(
                    it=self.iteration,
                    start_it=start_iter,
                    total_it=total_iter,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=self.ppo.ppo_lr,
                    action_std=self.ppo.actor.get_std(),
                    step_rewards={
                        "locomotion": mean_r_l,
                        "foothold": mean_r_f,
                        "style": mean_r_s,
                    },
                    curriculum_stats=curriculum_stats,
                )

                if (
                    self.iteration % self.cfg.save_interval == 0
                    or self.iteration == total_iter
                ):
                    ckpt_path = self.log_dir / f"model_{self.iteration:06d}.pt"
                    self.save_checkpoint(ckpt_path)
        except BaseException:
            self.logger.abort()
            raise

        return history

    def _gather_global_curriculum_stats(self, global_mean_level: float) -> dict[str, float]:
        """Aggregate curriculum statistics across all DDP ranks without collective mismatch."""
        cur = self.env.ssr_curriculum
        if not (
            self.dist_ctx.is_distributed
            and self.dist_ctx.world_size > 1
            and dist.is_initialized()
        ):
            return cur.get_curriculum_stats(global_mean_level=global_mean_level)

        levels = cur.terrain_levels.float()
        max_level_idx = cur.num_rows - 1
        local_max = levels.max().reshape(1)
        dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        n_t = len(TERRAIN_TYPES)
        n_s = len(TERRAIN_SUBTYPE_COLUMNS)
        base_s = 2 + 2 * n_t
        vec = torch.zeros(base_s + 2 * n_s, dtype=torch.float64, device=self.device)
        vec[0] = ((cur.terrain_levels >= max_level_idx) | cur.cleared_max_level).sum().to(torch.float64)
        vec[1] = float(cur.num_envs)
        for tid in range(n_t):
            mask = cur.terrain_types == tid
            if mask.any():
                vec[2 + tid] = levels[mask].sum().to(torch.float64)
                vec[2 + n_t + tid] = float(mask.sum().item())
        terrain_cols = getattr(cur, "terrain_cols", None)
        if terrain_cols is not None:
            for sid, cname in enumerate(TERRAIN_SUBTYPE_COLUMNS):
                cid = TERRAIN_COLUMN_TO_ID[cname]
                mask = terrain_cols == cid
                if mask.any():
                    vec[base_s + sid] = levels[mask].sum().to(torch.float64)
                    vec[base_s + n_s + sid] = float(mask.sum().item())
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

        total_envs = max(float(vec[1].item()), 1.0)
        stats: dict[str, float] = {
            "terrain_levels/mean": float(global_mean_level),
            "terrain_levels/max": float(local_max.item()),
            "terrain_levels/max_level_frac": float(vec[0].item()) / total_envs,
            "foothold_active": float(cur.foothold_active),
        }
        for tid, name in enumerate(TERRAIN_TYPES):
            cnt = float(vec[2 + n_t + tid].item())
            if cnt > 0.0:
                stats[f"terrain_levels/{name}"] = float(vec[2 + tid].item()) / cnt
        for sid, cname in enumerate(TERRAIN_SUBTYPE_COLUMNS):
            cnt = float(vec[base_s + n_s + sid].item())
            if cnt > 0.0:
                stats[f"terrain_levels/{cname}"] = float(vec[base_s + sid].item()) / cnt
        return stats

    def _restore_curriculum_tensor(
        self, ckpt: dict, key: str, target: torch.Tensor
    ) -> None:
        if key not in ckpt:
            return
        saved = ckpt[key].to(self.device)
        n_local = target.shape[0]
        if saved.shape == target.shape:
            target.copy_(saved)
        elif saved.ndim == 1 and saved.shape[0] == n_local * self.dist_ctx.world_size:
            start = self.dist_ctx.rank * n_local
            target.copy_(saved[start : start + n_local])
        elif self.dist_ctx.is_main:
            warnings.warn(
                f"Checkpoint '{key}' shape {tuple(saved.shape)} does not match "
                f"local shape {tuple(target.shape)} (world_size={self.dist_ctx.world_size}); "
                "keeping initialized curriculum state.",
                RuntimeWarning,
                stacklevel=2,
            )

    def save_checkpoint(self, path: Path) -> None:
        local_levels = self.env.ssr_curriculum.terrain_levels.detach()
        local_cleared = self.env.ssr_curriculum.cleared_max_level.detach()
        if (
            self.dist_ctx.is_distributed
            and self.dist_ctx.world_size > 1
            and dist.is_initialized()
        ):
            gathered_levels = [
                torch.empty_like(local_levels) for _ in range(self.dist_ctx.world_size)
            ]
            gathered_cleared = [
                torch.empty_like(local_cleared) for _ in range(self.dist_ctx.world_size)
            ]
            dist.all_gather(gathered_levels, local_levels)
            dist.all_gather(gathered_cleared, local_cleared)
            all_levels = torch.cat(gathered_levels, dim=0).cpu()
            all_cleared = torch.cat(gathered_cleared, dim=0).cpu()
        else:
            all_levels = local_levels.cpu()
            all_cleared = local_cleared.cpu()

        if not self.dist_ctx.is_main:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        env_cam = str(
            getattr(getattr(self.env, "cfg", None), "camera_preset", self.cfg.camera_preset)
        )
        payload = {
            "iteration": self.iteration,
            "camera_preset": env_cam,
            "tot_timesteps": int(self.logger.tot_timesteps),
            "tot_time": float(self.logger.tot_time),
            "foothold_active": self.env.ssr_curriculum.foothold_active,
            "terrain_levels": all_levels,
            "cleared_max_level": all_cleared,
            "encoder": self.ppo.encoder.state_dict(),
            "estimator": self.ppo.estimator.state_dict(),
            "actor": self.ppo.actor.state_dict(),
            "critics": self.ppo.critics.state_dict(),
            "foothold": self.ppo.foothold.state_dict(),
            "opt_ppo": self.ppo.opt_ppo.state_dict(),
            "opt_encoder_est": self.ppo.opt_encoder_est.state_dict(),
            "opt_foothold": self.ppo.opt_foothold.state_dict(),
            "ppo_lr": self.ppo.ppo_lr,
        }
        if self.ppo.amp is not None and self.ppo.opt_amp is not None:
            payload["amp"] = self.ppo.amp.state_dict()
            payload["opt_amp"] = self.ppo.opt_amp.state_dict()
        torch.save(payload, path)

    def _restore_optimizer_runtime_flags(self, opt: torch.optim.Optimizer) -> None:
        """Preserve fused=True across legacy non-fused checkpoint loads."""
        use_fused = self.device.type == "cuda"
        for group in opt.param_groups:
            group["fused"] = use_fused
            if use_fused:
                group["foreach"] = None
        if use_fused:
            for st in opt.state.values():
                step = st.get("step")
                if isinstance(step, torch.Tensor):
                    st["step"] = step.to(device=self.device, dtype=torch.float32)

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        env_cam = str(
            getattr(getattr(self.env, "cfg", None), "camera_preset", self.cfg.camera_preset)
        )
        resolve_checkpoint_camera_preset(ckpt, env_cam)
        self.iteration = int(ckpt["iteration"])
        default_steps = (
            self.iteration
            * self.cfg.num_steps_per_iter
            * self.env.num_envs
            * self.dist_ctx.world_size
        )
        self.logger.tot_timesteps = int(ckpt.get("tot_timesteps", default_steps))
        self.logger.tot_time = float(ckpt.get("tot_time", 0.0))
        self.env.ssr_curriculum.foothold_active = bool(ckpt.get("foothold_active", False))
        self._restore_curriculum_tensor(
            ckpt, "terrain_levels", self.env.ssr_curriculum.terrain_levels
        )
        self._restore_curriculum_tensor(
            ckpt, "cleared_max_level", self.env.ssr_curriculum.cleared_max_level
        )
        self.env.ssr_curriculum._refresh_tile_cache()
        self.ppo.encoder.load_state_dict(ckpt["encoder"])
        self.ppo.estimator.load_state_dict(ckpt["estimator"])
        self.ppo.actor.load_state_dict(ckpt["actor"])
        self.ppo.critics.load_state_dict(ckpt["critics"])
        self.ppo.foothold.load_state_dict(ckpt["foothold"])
        saved_opt_ppo = ckpt["opt_ppo"]
        if len(saved_opt_ppo.get("param_groups", [])) == len(
            self.ppo.opt_ppo.param_groups
        ):
            self.ppo.opt_ppo.load_state_dict(saved_opt_ppo)
            self._restore_optimizer_runtime_flags(self.ppo.opt_ppo)
            if (
                self.cfg.actor_weight_decay > 0.0
                and len(self.ppo.opt_ppo.param_groups) >= 2
            ):
                self.ppo.opt_ppo.param_groups[0]["weight_decay"] = float(
                    self.cfg.actor_weight_decay
                )
                self.ppo.opt_ppo.param_groups[1]["weight_decay"] = 0.0
        elif self.dist_ctx.is_main:
            warnings.warn(
                f"Checkpoint 'opt_ppo' has {len(saved_opt_ppo.get('param_groups', []))} "
                f"param group(s), but current optimizer has {len(self.ppo.opt_ppo.param_groups)} "
                f"(actor_weight_decay={self.cfg.actor_weight_decay}); "
                "keeping freshly initialized PPO optimizer moments while preserving weights and ppo_lr.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.ppo.opt_encoder_est.load_state_dict(ckpt["opt_encoder_est"])
        self._restore_optimizer_runtime_flags(self.ppo.opt_encoder_est)
        self.ppo.opt_foothold.load_state_dict(ckpt["opt_foothold"])
        self._restore_optimizer_runtime_flags(self.ppo.opt_foothold)
        self.ppo.ppo_lr = float(ckpt.get("ppo_lr", self.cfg.learning_rate))
        for param_group in self.ppo.opt_ppo.param_groups:
            param_group["lr"] = self.ppo.ppo_lr
        if self.ppo.amp is not None and "amp" in ckpt:
            self.ppo.amp.load_state_dict(ckpt["amp"])
            if self.ppo.opt_amp is not None and "opt_amp" in ckpt:
                self.ppo.opt_amp.load_state_dict(ckpt["opt_amp"])
                self._restore_optimizer_runtime_flags(self.ppo.opt_amp)
        for mod in (
            self.ppo.encoder,
            self.ppo.estimator,
            self.ppo.actor,
            self.ppo.critics,
            self.ppo.foothold,
        ):
            broadcast_module(mod, self.dist_ctx)
        if self.ppo.amp is not None:
            broadcast_module(self.ppo.amp, self.dist_ctx)

    def close(self) -> None:
        self.logger.close()
