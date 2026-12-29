"""Interactive and headless playback script for trained SSR policies on selected terrains."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ssr_mjlab.learning import resolve_checkpoint_camera_preset
from ssr_mjlab.learning.config import configure_torch_precision
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra.config import CAMERA_PRESETS
from ssr_mjlab.tasks import (
    SsrEnv,
    SsrNativeViewer,
    SsrPolicyAdapter,
    SsrViserViewer,
    make_ssr_env_cfg,
    pin_env_to_tile,
    render_terrain_atlas_overview,
    save_depth_and_height_snapshot,
)
from ssr_mjlab.terrains import (
    TERRAIN_COLUMNS,
    TERRAIN_NAME_ALIASES,
    SsrTerrainCfg,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roll out an SSR checkpoint on a selected terrain.")
    terrain_choices = (*TERRAIN_COLUMNS, *TERRAIN_NAME_ALIASES.keys())
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Depth camera preset (auto-resolved from checkpoint metadata when omitted).",
    )
    parser.add_argument("--terrain", choices=terrain_choices, default="stairs_up")
    parser.add_argument("--level", type=int, default=10)
    parser.add_argument("--num-levels", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--viewer", choices=("none", "native", "viser"), default="none")
    parser.add_argument("--show-collisions", action="store_true")
    parser.add_argument("--show-sites", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--depth-png", type=Path, default=None)
    parser.add_argument("--atlas-png", type=Path, default=None)
    args = parser.parse_args()
    configure_torch_precision("fp32")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt = (
        torch.load(args.checkpoint, map_location=device, weights_only=True)
        if args.checkpoint is not None
        else None
    )
    camera_preset = resolve_checkpoint_camera_preset(ckpt, args.camera)

    tcfg = SsrTerrainCfg(
        num_levels=args.num_levels,
        seed=args.seed,
    )
    env_cfg = make_ssr_env_cfg(
        num_envs=1,
        terrain_cfg=tcfg,
        camera_preset=camera_preset,
        enable_depth=True,
        enable_dr=False,
        use_amp=False,
        spatial_broadphase=False,
        seed=args.seed,
    )
    env = SsrEnv(env_cfg, device=device)
    try:
        col_idx, clamped_level = pin_env_to_tile(
            env,
            args.terrain,
            args.level,
            speed=args.speed,
            jitter=0.0,
        )
        col_name = TERRAIN_COLUMNS[col_idx]
        if args.atlas_png is not None:
            render_terrain_atlas_overview(env, args.atlas_png)

        encoder = EquivariantEncoder(env_cfg.proprio_history_len).to(device).eval()
        estimator = VelocityEstimator(env_cfg.proprio_history_len).to(device).eval()
        actor = MoEActor().to(device).eval()
        if ckpt is not None:
            encoder.load_state_dict(ckpt["encoder"])
            estimator.load_state_dict(ckpt["estimator"])
            actor.load_state_dict(ckpt["actor"])

        policy = SsrPolicyAdapter(
            encoder,
            estimator,
            actor,
            num_envs=1,
            device=device,
            fixed_speed=args.speed,
            env=env,
        )

        if args.viewer == "native":
            if args.depth_png is not None:
                save_depth_and_height_snapshot(
                    env,
                    args.depth_png,
                    title=f"SSR Play Initial View: {args.terrain} L{clamped_level}",
                )
            SsrNativeViewer(
                env,
                policy,
                show_collisions=args.show_collisions,
                show_sites=args.show_sites,
                start_paused=False,
            ).run()
            return

        if args.viewer == "viser":
            if args.depth_png is not None:
                save_depth_and_height_snapshot(
                    env,
                    args.depth_png,
                    title=f"SSR Play Initial View: {args.terrain} L{clamped_level}",
                )
            import viser

            server = viser.ViserServer(host=args.host, port=args.port, label="SSR-mjlab Play")
            print(f"[play] Viser playback running at http://{args.host}:{args.port}")
            try:
                SsrViserViewer(
                    env,
                    policy,
                    viser_server=server,
                    show_collisions=args.show_collisions,
                    show_sites=args.show_sites,
                    start_paused=False,
                ).run()
            finally:
                server.stop()
            return

        obs = env.get_observations()
        total_reward = 0.0
        for step in range(args.steps):
            act = policy(obs)
            obs, rewards, dones, _ = env.step(act)
            total_reward += float(rewards["locomotion"].item())
            if dones.any():
                print(f"[play] Episode terminated/finished at step {step}")
                policy.reset(dones)

        if args.depth_png is not None:
            save_depth_and_height_snapshot(
                env,
                args.depth_png,
                title=f"SSR Play Final View: {args.terrain} L{clamped_level} (step {args.steps})",
            )

        pos = env.scene["robot"].data.root_link_pos_w[0].tolist()
        print(
            f"[play] camera={camera_preset} terrain={col_name} (col={col_idx}) "
            f"level={clamped_level} final_pos={[round(x, 3) for x in pos]} "
            f"total_r_l={total_reward:.3f}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
