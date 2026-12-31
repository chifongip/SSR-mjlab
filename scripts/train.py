"""CLI entrypoint for SSR single-GPU (default) and multi-GPU DDP training."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ssr_mjlab.learning import (
    SsrTrainCfg,
    SsrTrainer,
    resolve_checkpoint_camera_preset,
    resolve_run_log_dir,
)
from ssr_mjlab.learning.config import VALID_PRECISIONS, configure_torch_precision
from ssr_mjlab.learning.distributed import cleanup_distributed, init_distributed
from ssr_mjlab.models.amp import MotionClipDataset, make_synthetic_amp_dataset
from ssr_mjlab.robots.x2_ultra.config import CAMERA_PRESETS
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
    parser.add_argument("--amp-dataset-dir", type=Path, default=None, help="Directory with <terrain>/*.npz motion clips.")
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
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Depth camera preset ('waist' default, or 'head'; auto-resolved from --resume when omitted).",
    )
    parser.add_argument("--no-depth", action="store_true", help="Disable Warp depth rendering.")
    parser.add_argument("--no-dr", action="store_true", help="Disable Table 10 domain randomization.")
    parser.add_argument(
        "--proprio-noise",
        type=_str_to_bool,
        default=None,
        help="Enable proprioception sensor noise (default: follows DR, i.e., true unless --no-dr).",
    )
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
    parser.add_argument(
        "--actor-weight-decay",
        type=float,
        default=0.0,
        help="Optional decoupled AdamW weight decay on MoEActor 2D weights only (default: 0.0 = pure Adam).",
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

        resume_meta = (
            torch.load(args.resume, map_location="cpu", weights_only=True)
            if args.resume is not None
            else None
        )
        camera_preset = resolve_checkpoint_camera_preset(resume_meta, args.camera)
        del resume_meta

        terrain_cfg = SsrTerrainCfg(
            num_levels=args.num_levels,
            seed=args.seed,
        )
        env_cfg = make_ssr_env_cfg(
            num_envs=envs_per_rank,
            terrain_cfg=terrain_cfg,
            camera_preset=camera_preset,
            enable_depth=not args.no_depth,
            enable_dr=not args.no_dr,
            enable_proprio_noise=args.proprio_noise,
            use_amp=args.use_amp,
            spatial_broadphase=not args.no_broadphase,
            compile_env_kernels=not args.no_compile,
            seed=rank_seed,
        )
        env = SsrEnv(env_cfg, device=dist_ctx.device)

        amp_dataset: MotionClipDataset | None = None
        if args.use_amp:
            if args.amp_dataset_dir is not None:
                amp_dataset = MotionClipDataset.from_directory(
                    args.amp_dataset_dir, device=dist_ctx.device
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
            amp_dataset_dir=str(args.amp_dataset_dir) if args.amp_dataset_dir else None,
            camera_preset=camera_preset,
            log_dir=str(run_log_dir),
            run_name=args.run_name,
            save_interval=args.save_interval,
            log_interval=args.log_interval,
            print_minimal=args.print_minimal,
            use_wandb=args.wandb,
            actor_weight_decay=args.actor_weight_decay,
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
                f"camera={camera_preset}, use_amp={args.use_amp}, "
                f"proprio_noise={env_cfg.enable_proprio_noise}, "
                f"actor_wd={args.actor_weight_decay:g}, precision={precision}, "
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
            print(
                f"[train] finished iter={trainer.iteration} | "
                f"r_l={last['mean_reward_l']:.4f} | "
                f"mean_lvl={last['global_mean_terrain_level']:.2f} | "
                f"foothold={bool(last['foothold_active'])} | fps={last['fps']:.0f}"
            )
        trainer.close()
        env.close()
    finally:
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
