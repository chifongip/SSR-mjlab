"""Training hyperparameters for SSR (Appendix A.5 Table 9)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ssr_mjlab.robots.x2_ultra.config import DEFAULT_CAMERA_PRESET

VALID_PRECISIONS: tuple[str, ...] = ("fp32", "tf32", "bf16")


def configure_torch_precision(precision: str) -> str:
    """Configure PyTorch TF32 matmul/cuDNN settings for 'fp32', 'tf32', or 'bf16'."""
    mode = precision.strip().lower()
    if mode not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}")
    use_tf32 = mode != "fp32"
    torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = use_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return mode


@dataclass
class SsrTrainCfg:
    """Hyperparameters matching SSR Table 9 with AMP disabled by default."""

    # Rollout & batch geometry
    num_envs: int = 4096  # Total environments across all DDP ranks
    num_steps_per_iter: int = 24
    max_iterations: int = 20000

    # PPO & optimization (Table 9: 4 separate Adam optimizers at 5e-4)
    num_learning_epochs: int = 5
    num_encoder_epochs: int = 1
    num_mini_batches: int = 4
    learning_rate: float = 5e-4
    actor_weight_decay: float = 0.0  # Optional decoupled AdamW decay on MoEActor 2D weights only; 0.0 keeps pure Table 9 Adam
    min_lr: float = 1e-5
    max_lr: float = 1e-2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    dual_clip_param: float = 3.0  # Ye et al. (AAAI 2020) Dual-Clip PPO; <=1.0 disables
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    entropy_coef: float = 0.005
    symmetry_loss_coef: float = 0.0  # Pure latent data augmentation [8] by default; >0 enables mirror loss
    desired_kl: float = 0.01
    kl_early_stop_factor: float = 10.0  # DDP-synced KL circuit breaker (> factor * desired_kl); <=0 disables
    max_grad_norm: float = 1.0
    min_std: float = 0.2
    init_std: float = 1.0

    # Multi-critic advantage weights (Table 6)
    w_locomotion: float = 1.0
    w_foothold: float = 0.25
    w_style: float = 0.2  # Masked to 0.0 automatically when use_amp=False

    # Encoder & estimator hybrid prediction losses (Table 9)
    hb_mse_coef: float = 2.0
    hf_mse_coef: float = 1.0
    next_proprio_mse_coef: float = 5.0
    kl_coef: float = 1.0
    vel_mse_coef: float = 2.0

    # Multi-Discriminator AMP (Sec. 3.4, Table 9 — disabled by default)
    use_amp: bool = False
    amp_dataset_dir: str | None = None
    amp_weight_decay: float = 1e-4
    amp_gp_coef: float = 20.0
    amp_batch_size: int = 2048

    # Architecture & perception dimensions
    proprio_history_len: int = 5
    amp_history_len: int = 5
    camera_preset: str = DEFAULT_CAMERA_PRESET

    # Runtime execution & precision
    precision: str = "bf16"  # "fp32" | "tf32" | "bf16" (autocast on hidden linear/conv; output heads/VAE/Normal/losses/KL/GAE FP32)
    compile_models: bool = False  # Enabled by default in scripts/train.py CLI (--no-compile to disable)

    # Checkpointing & logging
    log_dir: str = "runs/ssr_x2_ultra"
    run_name: str = ""
    save_interval: int = 200
    log_interval: int = 1
    print_minimal: bool = False
    use_wandb: bool = False
    wandb_project: str = "ssr-mjlab"
    seed: int = 1
