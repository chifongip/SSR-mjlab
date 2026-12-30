"""Structured TensorBoard/W&B/console logger and timestamped run directory helpers.

Modeled after CReF-mjlab / RSL-RL / MJLab logging conventions:
- Timestamped run directories: ``<log_dir>/<YYYY-MM-DD_HH-MM-SS>[_<run_name>]``
- Structured TensorBoard tags: ``Train/``, ``Loss/``, ``Policy/``, ``Perf/``,
  ``Curriculum/``, ``Episode_Reward/``, ``Episode_Termination/``
- Rolling 100-episode return & length buffers + wall-clock ``*/time`` curves
- Formatted console progress blocks with collection/learning time, FPS, and ETA
- Automatic ``params/{train,env}.yaml`` config dumps and ``git/<repo>.diff`` snapshots
"""

from __future__ import annotations

from collections import deque
from dataclasses import fields, is_dataclass
import datetime
from enum import Enum
import os
from pathlib import Path
import statistics
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
import yaml

import ssr_mjlab
from ssr_mjlab.learning.config import SsrTrainCfg
from ssr_mjlab.learning.distributed import DistContext
from ssr_mjlab.learning.metrics import SAFE_FOOTHOLD_RHO_THRESHOLD
from ssr_mjlab.terrains.config import TERRAIN_TYPE_TO_ID, TERRAIN_TYPES

# Map SsrPPO flat loss keys to structured TensorBoard ``Loss/<name>`` tags.
_LOSS_KEY_MAP: dict[str, str] = {
    "loss_surrogate": "surrogate",
    "loss_value": "value",
    "loss_entropy": "entropy",
    "loss_symmetry": "symmetry",
    "kl_mean": "kl_mean",
    "loss_encoder": "encoder",
    "loss_enc_hb": "enc_hb",
    "loss_enc_hf": "enc_hf",
    "loss_enc_np": "enc_np",
    "loss_enc_kl": "enc_kl",
    "loss_velocity": "velocity",
    "loss_foothold_nll": "foothold_nll",
    "loss_amp": "amp",
    "loss_amp_expert": "amp_expert",
    "loss_amp_policy": "amp_policy",
    "loss_amp_gp": "amp_gp",
}


def resolve_run_log_dir(
    log_dir: Path | str,
    run_name: str = "",
    dist_ctx: DistContext | None = None,
    *,
    now: datetime.datetime | None = None,
) -> Path:
    """Build a timestamped run directory ``<log_dir>/<YYYY-MM-DD_HH-MM-SS>[_<run_name>]``.

    In multi-GPU DDP training, rank 0 generates the timestamped folder name and broadcasts
    it to all ranks so every worker agrees on the exact same run directory even across
    a 1-second boundary.
    """
    base_dir = Path(log_dir)
    clean_name = run_name.strip()

    is_dist = (
        dist_ctx is not None
        and dist_ctx.is_distributed
        and dist_ctx.world_size > 1
        and dist.is_initialized()
    )
    if is_dist:
        payload: list[str | None] = [None]
        if dist_ctx.is_main:
            ts = (now or datetime.datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
            payload[0] = f"{ts}_{clean_name}" if clean_name else ts
        dist.broadcast_object_list(payload, src=0)
        dir_name = str(payload[0])
    else:
        ts = (now or datetime.datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        dir_name = f"{ts}_{clean_name}" if clean_name else ts

    return base_dir / dir_name


def _to_yaml_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert configs/dataclasses into plain YAML-serializable primitives."""
    if _depth > 8:
        return repr(obj)
    if isinstance(obj, Enum):
        return _to_yaml_safe(obj.value, _depth + 1)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        if obj.numel() <= 32:
            return obj.detach().cpu().tolist()
        return f"<Tensor shape={tuple(obj.shape)} dtype={obj.dtype}>"
    if is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {}
        for f in fields(obj):
            try:
                val = getattr(obj, f.name)
            except Exception:
                continue
            out[f.name] = _to_yaml_safe(val, _depth + 1)
        return out
    if isinstance(obj, dict):
        return {str(k): _to_yaml_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_yaml_safe(v, _depth + 1) for v in obj]
    return str(obj)


def _dump_yaml(path: Path, data: Any) -> None:
    """Write a YAML-safe snapshot of ``data`` to ``path`` without leaving empty files on error."""
    safe_data = _to_yaml_safe(data)
    text = yaml.safe_dump(safe_data, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class SsrLogger:
    """Structured logger for SSR training with TensorBoard, optional W&B, and console tables."""

    def __init__(
        self,
        log_dir: Path | str | None,
        cfg: SsrTrainCfg,
        env_cfg: object | None,
        num_envs: int,
        dist_ctx: DistContext,
        device: torch.device | str,
    ) -> None:
        self.log_dir: Path | None = Path(log_dir) if log_dir is not None else None
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.num_envs = num_envs
        self.dist_ctx = dist_ctx
        self.device = torch.device(device)
        self.disable_logs = not dist_ctx.is_main

        self.git_status_repos: list[str] = [ssr_mjlab.__file__]
        self.tot_timesteps: int = 0
        self.tot_time: float = 0.0

        self.writer: SummaryWriter | None = None
        self._wandb_run: Any = None
        self._initialized: bool = False

        # Rolling 100-episode completion buffers (matching RSL-RL Logger)
        self.rewbuffer: deque[float] = deque(maxlen=100)
        self.rew_l_buffer: deque[float] = deque(maxlen=100)
        self.rew_f_buffer: deque[float] = deque(maxlen=100)
        self.rew_s_buffer: deque[float] = deque(maxlen=100)
        self.lenbuffer: deque[float] = deque(maxlen=100)

        # Per-env running episode accumulators on device
        self.cur_reward_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cur_reward_l_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cur_reward_f_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cur_reward_s_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cur_episode_length = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        # Per-iteration completed-episode sums [rew, rew_l, rew_f, rew_s, len, count] for DDP sync
        self._iter_ep_stats = torch.zeros(6, dtype=torch.float64, device=self.device)
        # Per-iteration stance foothold sums [num_terrains, 3]: (safe_cnt, support_sum, total_cnt)
        self._iter_foothold_stats = torch.zeros(
            len(TERRAIN_TYPES), 3, dtype=torch.float64, device=self.device
        )
        # Per-iteration imagined foothold sigma accumulator: [sum_mean_sigma, count]
        self._iter_foothold_sigma = torch.zeros(2, dtype=torch.float64, device=self.device)
        # Per-iteration per-terrain AMP style reward sums [num_terrains, 2]: (sum_r_s, count)
        self._iter_style_stats = torch.zeros(
            len(TERRAIN_TYPES), 2, dtype=torch.float64, device=self.device
        )

        # Per-iteration accumulators for step extras (cleared after each log())
        self._reward_term_sums: dict[str, float] = {}
        self._reward_term_steps: int = 0
        self._term_reason_counts: dict[str, float] = {}
        self._term_total_resets: float = 0.0

    def init_logging_writer(self) -> None:
        """Create SummaryWriter (and optional W&B run), dump YAML configs, and store git diff."""
        if self._initialized or self.disable_logs or self.log_dir is None:
            return
        self._initialized = True
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)

        # Save config snapshots (matching mjlab's params/{env,agent}.yaml convention)
        try:
            _dump_yaml(self.log_dir / "params" / "train.yaml", self.cfg)
            if self.env_cfg is not None:
                _dump_yaml(self.log_dir / "params" / "env.yaml", self.env_cfg)
        except Exception as exc:
            print(f"[WARN] Failed to dump config YAML snapshots: {exc}")

        # Save git status/diff snapshot (matching RSL-RL Logger._store_code_state)
        git_files = self._store_code_state()

        if self.cfg.use_wandb:
            import wandb

            self._wandb_run = wandb.init(
                project=self.cfg.wandb_project,
                name=self.log_dir.name,
                config=_to_yaml_safe(self.cfg),
            )
            for path in git_files:
                try:
                    self._wandb_run.save(path, base_path=str(self.log_dir))
                except Exception:
                    pass

    def _is_ddp_active(self) -> bool:
        return (
            self.dist_ctx.is_distributed
            and self.dist_ctx.world_size > 1
            and dist.is_initialized()
        )

    def process_env_step(
        self,
        rewards: dict[str, torch.Tensor],
        dones: torch.Tensor,
        extras: dict[str, Any],
        *,
        foothold_active: bool = True,
        style_weight: float | None = None,
    ) -> None:
        """Accumulate per-step rewards, episode lengths, reward terms, and termination reasons."""
        ddp_active = self._is_ddp_active()
        if self.disable_logs and not ddp_active:
            return

        r_l = rewards["locomotion"]
        r_f = rewards["foothold"]
        r_s = rewards["style"]
        w_f = self.cfg.w_foothold if foothold_active else 0.0
        w_s = (
            float(style_weight)
            if style_weight is not None
            else (self.cfg.w_style if self.cfg.use_amp else 0.0)
        )
        total_r = self.cfg.w_locomotion * r_l + w_f * r_f + w_s * r_s

        self.cur_reward_l_sum += r_l
        self.cur_reward_f_sum += r_f
        self.cur_reward_s_sum += r_s
        self.cur_reward_sum += total_r
        self.cur_episode_length += 1.0

        # Record completed episodes into rolling buffers
        done_mask = dones > 0
        if done_mask.any():
            new_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
            self._iter_ep_stats[0] += self.cur_reward_sum[new_ids].sum().to(torch.float64)
            self._iter_ep_stats[1] += self.cur_reward_l_sum[new_ids].sum().to(torch.float64)
            self._iter_ep_stats[2] += self.cur_reward_f_sum[new_ids].sum().to(torch.float64)
            self._iter_ep_stats[3] += self.cur_reward_s_sum[new_ids].sum().to(torch.float64)
            self._iter_ep_stats[4] += self.cur_episode_length[new_ids].sum().to(torch.float64)
            self._iter_ep_stats[5] += float(new_ids.numel())

            if not ddp_active and not self.disable_logs:
                self.rewbuffer.extend(self.cur_reward_sum[new_ids].detach().cpu().tolist())
                self.rew_l_buffer.extend(self.cur_reward_l_sum[new_ids].detach().cpu().tolist())
                self.rew_f_buffer.extend(self.cur_reward_f_sum[new_ids].detach().cpu().tolist())
                if self.cfg.use_amp:
                    self.rew_s_buffer.extend(
                        self.cur_reward_s_sum[new_ids].detach().cpu().tolist()
                    )
                self.lenbuffer.extend(self.cur_episode_length[new_ids].detach().cpu().tolist())

            self.cur_reward_sum[new_ids] = 0.0
            self.cur_reward_l_sum[new_ids] = 0.0
            self.cur_reward_f_sum[new_ids] = 0.0
            self.cur_reward_s_sum[new_ids] = 0.0
            self.cur_episode_length[new_ids] = 0.0

            # Accumulate termination reason counts over reset events (rank 0)
            if not self.disable_logs:
                term_reasons = extras.get("terminations")
                if isinstance(term_reasons, dict):
                    num_resets = float(new_ids.numel())
                    self._term_total_resets += num_resets
                    for reason_name, reason_mask in term_reasons.items():
                        count = float((reason_mask & done_mask).sum().item())
                        self._term_reason_counts[reason_name] = (
                            self._term_reason_counts.get(reason_name, 0.0) + count
                        )

        # Accumulate per-terrain stance foothold SFR/MSR and imagined sigma (zero GPU-CPU sync)
        rho_stance = extras.get("foothold_stance_rho")
        contacts = extras.get("pre_reset_foot_contact")
        final_obs = extras.get("final_obs")
        if (
            isinstance(rho_stance, torch.Tensor)
            and isinstance(contacts, torch.Tensor)
            and isinstance(final_obs, dict)
            and isinstance(final_obs.get("terrain_type"), torch.Tensor)
        ):
            t_types = final_obs["terrain_type"].to(device=self.device, dtype=torch.long)
            rho_dev = rho_stance.to(device=self.device)
            c_bool = contacts.to(device=self.device, dtype=torch.bool)
            safe_env = (
                ((rho_dev < SAFE_FOOTHOLD_RHO_THRESHOLD) & c_bool)
                .to(torch.float64)
                .sum(dim=-1)
            )
            supp_env = (
                ((1.0 - rho_dev) * c_bool.to(rho_dev.dtype))
                .to(torch.float64)
                .sum(dim=-1)
            )
            cnt_env = c_bool.to(torch.float64).sum(dim=-1)
            self._iter_foothold_stats[:, 0].index_add_(0, t_types, safe_env)
            self._iter_foothold_stats[:, 1].index_add_(0, t_types, supp_env)
            self._iter_foothold_stats[:, 2].index_add_(0, t_types, cnt_env)
        sigma_mean = extras.get("foothold_imagined_sigma_mean")
        if sigma_mean is not None:
            self._iter_foothold_sigma[0] += float(sigma_mean)
            self._iter_foothold_sigma[1] += 1.0

        # Accumulate per-terrain AMP style reward when enabled (zero GPU-CPU sync)
        if (
            self.cfg.use_amp
            and isinstance(final_obs, dict)
            and isinstance(final_obs.get("terrain_type"), torch.Tensor)
        ):
            t_types_s = final_obs["terrain_type"].to(device=self.device, dtype=torch.long)
            self._iter_style_stats[:, 0].index_add_(
                0, t_types_s, r_s.to(device=self.device, dtype=torch.float64)
            )
            self._iter_style_stats[:, 1].index_add_(
                0, t_types_s, torch.ones_like(r_s, device=self.device, dtype=torch.float64)
            )

        # Accumulate per-term locomotion reward breakdown (rank 0)
        if not self.disable_logs:
            reward_terms = extras.get("reward_terms")
            if isinstance(reward_terms, dict) and reward_terms:
                self._reward_term_steps += 1
                for term_name, term_val in reward_terms.items():
                    val = (
                        float(term_val.item())
                        if isinstance(term_val, torch.Tensor)
                        else float(term_val)
                    )
                    self._reward_term_sums[term_name] = (
                        self._reward_term_sums.get(term_name, 0.0) + val
                    )

    def log(
        self,
        *,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict[str, float],
        learning_rate: float,
        action_std: torch.Tensor,
        step_rewards: dict[str, float],
        curriculum_stats: dict[str, float],
        width: int = 80,
        pad: int = 40,
    ) -> dict[str, float]:
        """Write structured scalars to TensorBoard/W&B and print a formatted console block."""
        if self._is_ddp_active():
            dist.all_reduce(self._iter_ep_stats, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._iter_foothold_stats, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._iter_foothold_sigma, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._iter_style_stats, op=dist.ReduceOp.SUM)
            ep_count = float(self._iter_ep_stats[5].item())
            if not self.disable_logs and ep_count > 0.0:
                inv_cnt = 1.0 / ep_count
                self.rewbuffer.append(float(self._iter_ep_stats[0].item()) * inv_cnt)
                self.rew_l_buffer.append(float(self._iter_ep_stats[1].item()) * inv_cnt)
                self.rew_f_buffer.append(float(self._iter_ep_stats[2].item()) * inv_cnt)
                if self.cfg.use_amp:
                    self.rew_s_buffer.append(float(self._iter_ep_stats[3].item()) * inv_cnt)
                self.lenbuffer.append(float(self._iter_ep_stats[4].item()) * inv_cnt)
        foothold_stats_cpu = self._iter_foothold_stats.detach().cpu().clone()
        foothold_sigma_cpu = self._iter_foothold_sigma.detach().cpu().clone()
        style_stats_cpu = self._iter_style_stats.detach().cpu().clone()
        self._iter_ep_stats.zero_()
        self._iter_foothold_stats.zero_()
        self._iter_foothold_sigma.zero_()
        self._iter_style_stats.zero_()

        if self.disable_logs:
            return {}

        if not self._initialized:
            self.init_logging_writer()

        collection_size = self.cfg.num_steps_per_iter * self.num_envs * self.dist_ctx.world_size
        iteration_time = collect_time + learn_time
        self.tot_timesteps += collection_size
        self.tot_time += iteration_time
        fps = int(collection_size / max(iteration_time, 1e-6))

        scalars: dict[str, float] = {}

        # 1. Episode_Reward/<term>
        ep_reward_lines = ""
        if self._reward_term_steps > 0:
            inv_steps = 1.0 / float(self._reward_term_steps)
            for term_name, term_sum in self._reward_term_sums.items():
                val = term_sum * inv_steps
                tag = f"Episode_Reward/{term_name}"
                scalars[tag] = val
                ep_reward_lines += f"{f'{tag}:':>{pad}} {val:.4f}\n"

        # 2. Episode_Termination/<reason>
        ep_term_lines = ""
        if self._term_total_resets > 0.0:
            inv_resets = 1.0 / self._term_total_resets
            for reason_name, count in self._term_reason_counts.items():
                val = count * inv_resets
                tag = f"Episode_Termination/{reason_name}"
                scalars[tag] = val
                ep_term_lines += f"{f'{tag}:':>{pad}} {val:.4f}\n"

        # 3. Curriculum/*
        curriculum_lines = ""
        for key, val in curriculum_stats.items():
            tag = key if key.startswith("Curriculum/") else f"Curriculum/{key}"
            scalars[tag] = float(val)
            curriculum_lines += f"{f'{tag}:':>{pad}} {val:.4f}\n"

        # 4. Loss/*, Policy/*, AMP/*
        loss_entries: list[tuple[str, float]] = []
        for raw_key, val in loss_dict.items():
            if raw_key == "ppo_lr":
                continue
            if raw_key.startswith("policy/"):
                scalars[f"Policy/{raw_key.split('/', 1)[1]}"] = float(val)
                continue
            if raw_key.startswith("amp/"):
                scalars[f"AMP/{raw_key.split('/', 1)[1]}"] = float(val)
                continue
            clean_key = _LOSS_KEY_MAP.get(raw_key, raw_key)
            scalars[f"Loss/{clean_key}"] = float(val)
            loss_entries.append((clean_key, float(val)))
        scalars["Loss/learning_rate"] = float(learning_rate)

        if self.cfg.use_amp:
            for tid, tname in enumerate(TERRAIN_TYPES):
                cnt = float(style_stats_cpu[tid, 1].item())
                if cnt > 0.0:
                    scalars[f"AMP/style_reward_{tname}"] = (
                        float(style_stats_cpu[tid, 0].item()) / cnt
                    )

        # 5. Policy/* & Foothold/*
        mean_std = float(action_std.mean().item())
        scalars["Policy/mean_std"] = mean_std
        if action_std.numel() >= 21:
            scalars["Policy/leg_std_mean"] = float(action_std[:12].mean().item())
            scalars["Policy/waist_std"] = float(action_std[12].item())
            scalars["Policy/arm_std_mean"] = float(action_std[13:21].mean().item())

        slope_id = TERRAIN_TYPE_TO_ID["slope"]
        ns_safe = 0.0
        ns_supp = 0.0
        ns_cnt = 0.0
        for tid, tname in enumerate(TERRAIN_TYPES):
            if tid == slope_id:
                continue
            cnt = float(foothold_stats_cpu[tid, 2].item())
            if cnt > 0.0:
                safe = float(foothold_stats_cpu[tid, 0].item())
                supp = float(foothold_stats_cpu[tid, 1].item())
                scalars[f"Foothold/SFR_{tname}"] = safe / cnt
                scalars[f"Foothold/MSR_{tname}"] = supp / cnt
                ns_safe += safe
                ns_supp += supp
                ns_cnt += cnt
        if ns_cnt > 0.0:
            scalars["Foothold/SFR_non_slope"] = ns_safe / ns_cnt
            scalars["Foothold/MSR_non_slope"] = ns_supp / ns_cnt
        sigma_steps = float(foothold_sigma_cpu[1].item())
        if sigma_steps > 0.0:
            scalars["Foothold/imagined_sigma_mean"] = (
                float(foothold_sigma_cpu[0].item()) / sigma_steps
            )

        # 6. Perf/*
        scalars["Perf/total_fps"] = float(fps)
        scalars["Perf/collection_time"] = float(collect_time)
        scalars["Perf/learning_time"] = float(learn_time)

        # 7. Train/* (per-step global rewards + rolling 100-episode returns/lengths)
        scalars["Train/step_reward_locomotion"] = float(step_rewards["locomotion"])
        scalars["Train/step_reward_foothold"] = float(step_rewards["foothold"])
        if self.cfg.use_amp:
            scalars["Train/step_reward_style"] = float(step_rewards["style"])

        mean_ep_reward: float | None = None
        mean_ep_reward_l: float | None = None
        mean_ep_reward_f: float | None = None
        mean_ep_reward_s: float | None = None
        mean_ep_len: float | None = None
        if len(self.rewbuffer) > 0:
            mean_ep_reward = statistics.mean(self.rewbuffer)
            mean_ep_reward_l = statistics.mean(self.rew_l_buffer)
            mean_ep_reward_f = statistics.mean(self.rew_f_buffer)
            mean_ep_len = statistics.mean(self.lenbuffer)
            scalars["Train/mean_reward"] = mean_ep_reward
            scalars["Train/mean_reward_locomotion"] = mean_ep_reward_l
            scalars["Train/mean_reward_foothold"] = mean_ep_reward_f
            scalars["Train/mean_episode_length"] = mean_ep_len
            if self.cfg.use_amp and len(self.rew_s_buffer) > 0:
                mean_ep_reward_s = statistics.mean(self.rew_s_buffer)
                scalars["Train/mean_reward_style"] = mean_ep_reward_s

        # Write to TensorBoard
        if self.writer is not None:
            for tag, val in scalars.items():
                self.writer.add_scalar(tag, val, it)
            # Wall-clock curves (matching RSL-RL Logger)
            if mean_ep_reward is not None and mean_ep_len is not None:
                self.writer.add_scalar("Train/mean_reward/time", mean_ep_reward, int(self.tot_time))
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", mean_ep_len, int(self.tot_time)
                )

        # Write to W&B
        if self._wandb_run is not None:
            self._wandb_run.log(scalars, step=it)

        # Print formatted console block (matching CReF-mjlab / RSL-RL style)
        should_print = (
            self.cfg.log_interval > 0
            and (it % self.cfg.log_interval == 0 or it == total_it)
        )
        if should_print:
            log_string = f"{'#' * width}\n"
            log_string += f"\033[1m{f' Learning iteration {it}/{total_it} '.center(width)}\033[0m\n\n"

            run_label = self.cfg.run_name or (self.log_dir.name if self.log_dir is not None else "")
            if run_label:
                log_string += f"{'Run name:':>{pad}} {run_label}\n"

            log_string += (
                f"{'Total steps:':>{pad}} {self.tot_timesteps}\n"
                f"{'Steps per second:':>{pad}} {fps}\n"
                f"{'Collection time:':>{pad}} {collect_time:.3f}s\n"
                f"{'Learning time:':>{pad}} {learn_time:.3f}s\n"
            )

            for loss_name, loss_val in loss_entries:
                log_string += f"{f'Mean {loss_name} loss:':>{pad}} {loss_val:.4f}\n"
            if (
                self.cfg.use_amp
                and "AMP/expert_d" in scalars
                and "AMP/policy_d" in scalars
            ):
                w_s_tag = (
                    f" (w_s={scalars['AMP/w_style']:.3f})"
                    if "AMP/w_style" in scalars
                    else ""
                )
                log_string += (
                    f"{'AMP D(expert / policy):':>{pad}} "
                    f"{scalars['AMP/expert_d']:+.3f} / {scalars['AMP/policy_d']:+.3f}{w_s_tag}\n"
                )
            log_string += f"{'Learning rate:':>{pad}} {learning_rate:.6f}\n"

            if mean_ep_reward is not None and mean_ep_len is not None:
                log_string += f"{'Mean reward:':>{pad}} {mean_ep_reward:.2f}\n"
                log_string += f"{'Mean episode length:':>{pad}} {mean_ep_len:.2f}\n"
                assert mean_ep_reward_l is not None and mean_ep_reward_f is not None
                log_string += f"{'Mean reward (locomotion):':>{pad}} {mean_ep_reward_l:.2f}\n"
                log_string += f"{'Mean reward (foothold):':>{pad}} {mean_ep_reward_f:.2f}\n"
                if mean_ep_reward_s is not None:
                    log_string += f"{'Mean reward (style):':>{pad}} {mean_ep_reward_s:.2f}\n"

            log_string += f"{'Mean action std:':>{pad}} {mean_std:.2f}\n"
            log_string += curriculum_lines

            if not self.cfg.print_minimal:
                log_string += ep_reward_lines
                log_string += ep_term_lines

            done_it = max(1, it - start_it)
            remaining_it = max(0, total_it - it)
            eta = self.tot_time / done_it * remaining_it
            log_string += (
                f"{'-' * width}\n"
                f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
                f"{'Time elapsed:':>{pad}} {datetime.timedelta(seconds=int(self.tot_time))}\n"
                f"{'ETA:':>{pad}} {datetime.timedelta(seconds=int(eta))}\n"
            )
            print(log_string, flush=True)

        # Clear per-iteration accumulators
        self._reward_term_sums.clear()
        self._reward_term_steps = 0
        self._term_reason_counts.clear()
        self._term_total_resets = 0.0

        return scalars

    def close(self) -> None:
        """Flush and close TensorBoard and W&B writers cleanly."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

    def abort(self) -> None:
        """Abort logging cleanly on interruption or exception."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None
        if self._wandb_run is not None:
            self._wandb_run.finish(exit_code=1)
            self._wandb_run = None

    def _store_code_state(self) -> list[str]:
        """Store current git commit, status, and diff into ``<log_dir>/git/``."""
        files_to_upload: list[str] = []
        if self.log_dir is None or self.disable_logs:
            return files_to_upload
        try:
            import git
        except ImportError:
            return files_to_upload

        git_log_dir = self.log_dir / "git"
        git_log_dir.mkdir(parents=True, exist_ok=True)
        for repo_file in self.git_status_repos:
            try:
                repo = git.Repo(repo_file, search_parent_directories=True)
                tree = repo.head.commit.tree
                commit_hash = repo.head.commit.hexsha
            except Exception:
                continue
            repo_name = Path(repo.working_dir).name
            diff_file = git_log_dir / f"{repo_name}.diff"
            if diff_file.is_file():
                continue
            try:
                with open(diff_file, "x", encoding="utf-8") as f:
                    content = (
                        f"--- git commit ---\n{commit_hash}\n\n\n"
                        f"--- git status ---\n{repo.git.status()} \n\n\n"
                        f"--- git diff ---\n{repo.git.diff(tree)}"
                    )
                    f.write(content)
                files_to_upload.append(str(diff_file))
            except Exception:
                continue
        return files_to_upload
