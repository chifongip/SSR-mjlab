"""Evaluate SSR policy across all 5 terrain types reporting SR, SFR, MSR, AP, and PFCF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ssr_mjlab.learning import resolve_checkpoint_camera_preset
from ssr_mjlab.learning.config import configure_torch_precision
from ssr_mjlab.learning.metrics import EvalMetricsAccumulator
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra.config import CAMERA_PRESETS
from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg
from ssr_mjlab.terrains import SsrTerrainCfg, assign_terrain_columns


def evaluate_policy(
    *,
    checkpoint: Path | None,
    camera_preset: str | None = None,
    num_envs: int = 100,
    steps: int = 1000,
    forward_speed: float = 1.0,
    num_levels: int = 20,
    enable_depth: bool = True,
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
) -> dict[str, object]:
    configure_torch_precision("fp32")
    ckpt = (
        torch.load(checkpoint, map_location=device, weights_only=True)
        if checkpoint is not None
        else None
    )
    resolved_camera = resolve_checkpoint_camera_preset(ckpt, camera_preset)
    tcfg = SsrTerrainCfg(
        num_levels=num_levels,
        border_width=15.0,
        seed=101,
    )
    env_cfg = make_ssr_env_cfg(
        num_envs=num_envs,
        terrain_cfg=tcfg,
        camera_preset=resolved_camera,
        enable_depth=enable_depth,
        enable_dr=False,
        use_amp=False,
        spatial_broadphase=False,
        seed=101,
        episode_length_s=20.0,
    )
    env_cfg.initial_max_terrain_level = num_levels
    env = SsrEnv(env_cfg, device=device)
    try:
        encoder = EquivariantEncoder(env_cfg.proprio_history_len).to(device).eval()
        estimator = VelocityEstimator(env_cfg.proprio_history_len).to(device).eval()
        actor = MoEActor().to(device).eval()
        if ckpt is not None:
            encoder.load_state_dict(ckpt["encoder"])
            estimator.load_state_dict(ckpt["estimator"])
            actor.load_state_dict(ckpt["actor"])

        # Distribute envs across the 7 columns by terrain_proportions and spread levels evenly per column
        env.ssr_curriculum.curriculum_enabled = False
        cols = assign_terrain_columns(num_envs, tcfg.terrain_proportions, device=device)
        levels = torch.zeros(num_envs, dtype=torch.long, device=device)
        for col in range(tcfg.num_cols):
            mask = cols == col
            cnt = int(mask.sum().item())
            if cnt == 0:
                continue
            if cnt < num_levels:
                levels[mask] = (torch.arange(cnt, device=device) * num_levels) // cnt
            else:
                levels[mask] = torch.arange(cnt, device=device) % num_levels
        env.ssr_curriculum.terrain_cols = cols
        env.ssr_curriculum.terrain_levels = levels
        env.ssr_curriculum._refresh_tile_cache()

        # Protocol (Sec. 4.1): fixed forward command locked BEFORE reset so initial obs/history match
        env.ssr_commands.set_fixed_command(forward_speed, 0.0)
        obs, _ = env.reset()

        gru_h = torch.zeros(num_envs, 256, device=device)
        acc = EvalMetricsAccumulator(num_envs, device=device)
        jctrl = env.action_manager.get_term("joint_control")

        for _ in range(steps):
            with torch.no_grad():
                z_hat, next_h, _, _ = encoder.encode_step(
                    obs["proprio_history"], obs["depth"], gru_h, sample_vae=False
                )
                v_hat = estimator(obs["proprio_history"])
                actor_obs = torch.cat([obs["proprio"], v_hat, z_hat], dim=-1)
                action_mean = actor.act_inference(actor_obs)

            next_obs, _, dones, extras = env.step(action_mean)
            acc.record_step(
                env=env,
                torques=extras.get("pre_reset_torques", jctrl.torques),
                dof_vel=extras["pre_reset_dof_vel"],
                dones=dones,
                terminated=env.reset_terminated,
                time_outs=extras["time_outs"],
                terrain_types=extras["final_obs"]["terrain_type"],
                foot_pos_w=extras["pre_reset_foot_sole_pos_w"],
                foot_quat_w=extras["pre_reset_foot_site_quat_w"],
                foot_contacts=extras["pre_reset_foot_contact"],
                foot_forces_w=extras["pre_reset_foot_contact_forces_w"],
            )
            gru_h = torch.where(dones.unsqueeze(-1), torch.zeros_like(next_h), next_h)
            obs = next_obs
        summary = acc.summarize()
        summary["camera_preset"] = resolved_camera
        return summary
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SSR policy across all 5 terrains.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Depth camera preset (auto-resolved from checkpoint metadata when omitted).",
    )
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--forward-speed", type=float, default=1.0)
    parser.add_argument("--num-levels", type=int, default=20)
    parser.add_argument("--no-depth", action="store_true")
    args = parser.parse_args()

    summary = evaluate_policy(
        checkpoint=args.checkpoint,
        camera_preset=args.camera,
        num_envs=args.num_envs,
        steps=args.steps,
        forward_speed=args.forward_speed,
        num_levels=args.num_levels,
        enable_depth=not args.no_depth,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
