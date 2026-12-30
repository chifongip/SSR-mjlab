"""CLI entrypoint for SSR single-GPU (default) and multi-GPU DDP training."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.learning import SsrTrainCfg, SsrTrainer, resolve_run_log_dir
from ssr_mjlab.learning.config import VALID_PRECISIONS, configure_torch_precision
from ssr_mjlab.learning.distributed import cleanup_distributed, init_distributed
from ssr_mjlab.models.amp import MotionClipDataset, make_synthetic_amp_dataset
from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg
from ssr_mjlab.terrains import SsrTerrainCfg


def _str_to_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "t", "yes", "y"):
        return True
    if low in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {val!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SSR policy on AgiBot X2 Ultra in MJLab.")
    parser.add_argument("--num-envs", type=int, default=4096, help="Total parallel environments across ranks.")
    parser.add_argument("--per-gpu-envs", type=int, default=None, help="Override environments per rank.")
    parser.add_argument("--max-iterations", type=int, default=20000, help="Number of PPO iterations.")
    parser.add_argument("--num-steps", type=int, default=24, help="Rollout horizon per iteration.")
    parser.add_argument("--use-amp", type=_str_to_bool, default=False, help="Enable 5-terrain AMP (default: false).")
    parser.add_argument(
        "--amp-guardrails",
        type=_str_to_bool,
        default=True,
        help="Enable minimal AMP task-alignment guardrails (anti-stall + multiplicative r^s gate); false restores pure Table 6 (default: true).",
    )
    parser.add_argument(
        "--amp-dataset-dir",
        type=Path,
        default=None,
        help="Directory with <terrain>/*.npz motion clips (defaults to assets/amp_dataset when --use-amp true).",
    )
    parser.add_argument("--amp-normalize-obs", type=_str_to_bool, default=True, help="Enable RunningMeanStd normalization on AMP inputs (default: true).")
    parser.add_argument("--amp-balanced-sampling", type=_str_to_bool, default=True, help="Sample uniformly across clips per terrain (default: true).")
    parser.add_argument("--amp-batch-size", type=int, default=4096, help="Global AMP discriminator batch size across all ranks (default: 4096).")
    parser.add_argument("--amp-num-updates", type=int, default=2, help="AMP discriminator gradient steps per iteration (default: 2).")
    parser.add_argument("--amp-replay-buffer-size", type=int, default=500_000, help="Global AMP policy replay buffer size across ranks; <=0 disables (default: 500000).")
    parser.add_argument("--amp-style-warmup-iters", type=int, default=0, help="Linear warmup iterations for AMP style advantage weight w_s; 0 disables warmup (default: 0).")
    parser.add_argument("--amp-style-warmup-init-weight", type=float, default=0.05, help="Initial AMP style advantage weight at iteration 0 when warmup > 0 (default: 0.05).")
    parser.add_argument("--synthetic-amp", action="store_true", help="Use synthetic AMP clips for testing.")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("runs/ssr_x2_ultra"),
        help="Base experiment directory; a timestamped subdirectory (YYYY-MM-DD_HH-MM-SS[_<run_name>]) is created inside.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional suffix appended to the timestamped run directory.",
    )
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument(
        "--log-interval",
        type=int,
        default=1,
        help="Console logging interval in iterations (TensorBoard logs every iteration).",
    )
    parser.add_argument(
        "--print-minimal",
        action="store_true",
        help="Omit per-term reward and termination lines from console output (still written to TensorBoard).",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume training.")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging on rank 0.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-depth", action="store_true", help="Disable Warp depth rendering.")
    parser.add_argument("--no-dr", action="store_true", help="Disable Table 10 domain randomization.")
    parser.add_argument("--no-broadphase", action="store_true", help="Disable TerrainBroadphase NXN optimization.")
    parser.add_argument(
        "--precision",
        type=str,
        choices=VALID_PRECISIONS,
        default="bf16",
        help="Training matmul/autocast precision (default: bf16).",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile on training and rollout network callables.",
    )
    parser.add_argument("--num-levels", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    precision = configure_torch_precision(args.precision)
    dist_ctx = init_distributed()
    try:
        if args.per_gpu_envs is not None:
            envs_per_rank = args.per_gpu_envs
        else:
            envs_per_rank = max(1, args.num_envs // dist_ctx.world_size)

        rank_seed = args.seed + dist_ctx.rank * 100
        torch.manual_seed(rank_seed)

        terrain_cfg = SsrTerrainCfg(
            num_levels=args.num_levels,
            seed=args.seed,
        )
        env_cfg = make_ssr_env_cfg(
            num_envs=envs_per_rank,
            terrain_cfg=terrain_cfg,
            enable_depth=not args.no_depth,
            enable_dr=not args.no_dr,
            use_amp=args.use_amp,
            amp_guardrails=args.amp_guardrails,
            spatial_broadphase=not args.no_broadphase,
            compile_env_kernels=not args.no_compile,
            seed=rank_seed,
        )
        env = SsrEnv(env_cfg, device=dist_ctx.device)

        amp_dataset: MotionClipDataset | None = None
        resolved_amp_dir: Path | None = args.amp_dataset_dir
        if args.use_amp:
            if resolved_amp_dir is None and not args.synthetic_amp:
                default_amp_dir = REPO_ROOT / "assets" / "amp_dataset"
                if default_amp_dir.is_dir():
                    resolved_amp_dir = default_amp_dir
                    if dist_ctx.is_main:
                        print(f"[train] Using default AMP dataset: {resolved_amp_dir}")
            if resolved_amp_dir is not None:
                amp_dataset = MotionClipDataset.from_directory(
                    resolved_amp_dir,
                    history_len=env_cfg.amp_history_len,
                    device=dist_ctx.device,
                    balanced_sampling=args.amp_balanced_sampling,
                )
            elif args.synthetic_amp:
                amp_dataset = make_synthetic_amp_dataset(device=dist_ctx.device)
            else:
                raise ValueError(
                    "--use-amp true requires --amp-dataset-dir <path> or --synthetic-amp"
                )

        run_log_dir = resolve_run_log_dir(args.log_dir, args.run_name, dist_ctx)

        train_cfg = SsrTrainCfg(
            num_envs=envs_per_rank * dist_ctx.world_size,
            num_steps_per_iter=args.num_steps,
            max_iterations=args.max_iterations,
            use_amp=args.use_amp,
            amp_guardrails=args.amp_guardrails,
            amp_dataset_dir=str(resolved_amp_dir) if resolved_amp_dir else None,
            amp_normalize_obs=args.amp_normalize_obs,
            amp_balanced_sampling=args.amp_balanced_sampling,
            amp_batch_size=args.amp_batch_size,
            amp_num_updates=args.amp_num_updates,
            amp_replay_buffer_size=args.amp_replay_buffer_size,
            amp_style_warmup_iters=args.amp_style_warmup_iters,
            amp_style_warmup_init_weight=args.amp_style_warmup_init_weight,
            log_dir=str(run_log_dir),
            run_name=args.run_name,
            save_interval=args.save_interval,
            log_interval=args.log_interval,
            print_minimal=args.print_minimal,
            use_wandb=args.wandb,
            precision=precision,
            compile_models=not args.no_compile,
            seed=args.seed,
        )

        trainer = SsrTrainer(env, train_cfg, dist_ctx, amp_dataset=amp_dataset)
        if args.resume is not None:
            trainer.load_checkpoint(args.resume)

        if dist_ctx.is_main:
            print(
                f"[INFO] Logging experiment in directory: {run_log_dir}\n"
                f"[train] world_size={dist_ctx.world_size}, envs_per_rank={envs_per_rank}, "
                f"use_amp={args.use_amp}, precision={precision}, "
                f"compile={not args.no_compile}, device={dist_ctx.device}"
            )
        target_iters = (
            max(0, args.max_iterations - trainer.iteration)
            if args.resume is not None
            else args.max_iterations
        )
        history = trainer.train(max_iterations=target_iters)
        if dist_ctx.is_main and history:
            last = history[-1]
            style_str = f" | r_s={last['mean_reward_s']:.4f}" if args.use_amp else ""
            print(
                f"[train] finished iter={trainer.iteration} | "
                f"r_l={last['mean_reward_l']:.4f}{style_str} | "
                f"mean_lvl={last['global_mean_terrain_level']:.2f} | "
                f"foothold={bool(last['foothold_active'])} | fps={last['fps']:.0f}"
            )
        trainer.close()
        env.close()
    finally:
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
