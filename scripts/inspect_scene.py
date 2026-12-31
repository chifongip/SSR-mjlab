"""Visual inspection tool for the 31-DoF (21 policy DoF) AgiBot X2 Ultra robot, terrains, and depth camera."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import torch

from ssr_mjlab import REPO_ROOT
from ssr_mjlab.robots.x2_ultra import (
    CAMERA_PRESETS,
    CANONICAL_JOINT_NAMES,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    PHYSICS_DT,
    build_x2_ultra_spec,
)
from ssr_mjlab.tasks import (
    SsrEnv,
    SsrNativeViewer,
    SsrViserViewer,
    ZeroActionPolicy,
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


def _export_camera_check_png(out_png: Path, *, camera_preset: str = DEFAULT_CAMERA_PRESET) -> None:
    prep_path = REPO_ROOT / "scripts" / "prepare_x2_assets.py"
    spec = importlib.util.spec_from_file_location("prepare_x2_assets", prep_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {prep_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.render_camera_mount_check(out_png, camera_preset=camera_preset)


def _summarize_robot_model(model: mujoco.MjModel) -> None:
    total_mass = float(model.body_mass.sum())
    group_counts = {
        g: int((model.geom_group == g).sum()) for g in range(6) if (model.geom_group == g).any()
    }
    print(f"[inspect_scene] Robot DoFs (nu): {model.nu}, nq={model.nq}, nv={model.nv}")
    print(f"[inspect_scene] Total mass: {total_mass:.6f} kg")
    print(f"[inspect_scene] Geom counts by group: {group_counts}")
    print(f"[inspect_scene] Canonical joints ({len(CANONICAL_JOINT_NAMES)}): {list(CANONICAL_JOINT_NAMES)}")
    print(
        "[inspect_scene] Viewer geom groups: G0/G2=visual meshes, "
        "G3=collision capsules (incl. 7 sole capsules), G4=SSR terrain"
    )


def _run_robot_mode(args: argparse.Namespace) -> None:
    spec = build_x2_ultra_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    data.qpos[0:3] = DEFAULT_ROOT_POS
    data.qpos[3:7] = DEFAULT_ROOT_QUAT_WXYZ
    for name, val in zip(CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS, strict=True):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    _summarize_robot_model(model)
    if args.camera_png is not None:
        _export_camera_check_png(args.camera_png, camera_preset=args.camera)

    if args.viewer == "none":
        return

    if args.viewer == "native":
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.opt.geomgroup[3] = int(args.show_collisions)
            if args.show_sites:
                viewer.opt.frame = int(mujoco.mjtFrame.mjFRAME_SITE)
            viewer.cam.lookat[:] = [0.0, 0.0, 0.75]
            viewer.cam.distance = 2.4
            viewer.cam.elevation = -15.0
            viewer.cam.azimuth = 135.0
            while viewer.is_running():
                if args.live:
                    mujoco.mj_step(model, data)
                else:
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(PHYSICS_DT)
        return

    import viser
    from mjlab.viewer.viser.scene import ViserMujocoScene

    server = viser.ViserServer(host=args.host, port=args.port, label="SSR-mjlab Robot Inspector")
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.geom_groups_visible[3] = args.show_collisions
    if args.show_sites:
        scene.frame_mode = "site"
        scene.site_groups_visible[0] = True
    scene.create_scene_gui(camera_distance=2.4, camera_azimuth=135.0, camera_elevation=15.0)
    scene.create_overlay_gui()
    scene.create_groups_gui()
    scene._sync_visibilities()
    scene.update_from_mjdata(data)
    print(f"[inspect_scene] Viser robot inspector running at http://{args.host}:{args.port}")
    try:
        while True:
            if args.live:
                mujoco.mj_step(model, data)
                scene.update_from_mjdata(data)
            time.sleep(PHYSICS_DT if args.live else 0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def _run_scene_mode(args: argparse.Namespace) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tcfg = SsrTerrainCfg(
        num_levels=args.num_levels,
        seed=args.seed,
    )
    env_cfg = make_ssr_env_cfg(
        num_envs=1,
        terrain_cfg=tcfg,
        camera_preset=args.camera,
        enable_depth=True,
        enable_dr=False,
        use_amp=False,
        spatial_broadphase=False,
        seed=args.seed,
    )
    env = SsrEnv(env_cfg, device=device)
    try:
        col_idx, level_idx = pin_env_to_tile(env, args.terrain, args.level, jitter=0.0)
        col_name = TERRAIN_COLUMNS[col_idx]
        _summarize_robot_model(env.sim.mj_model)
        tile_origin = env._generated_terrain.tile_origins[level_idx, col_idx].tolist()
        pos = env.scene["robot"].data.root_link_pos_w[0].tolist()
        n_occ = (
            int((env.depth_camera.last_occlusion_mask[0] > 0).sum().item())
            if env.depth_camera is not None
            else 0
        )
        print(
            f"[inspect_scene] Pinned terrain={col_name} (col={col_idx}) "
            f"level={level_idx} tile_origin={[round(x, 3) for x in tile_origin]}"
        )
        print(
            f"[inspect_scene] Robot root_pos={[round(x, 3) for x in pos]} "
            f"depth_self_occluded_px={n_occ}"
        )

        if args.camera_png is not None:
            _export_camera_check_png(args.camera_png, camera_preset=args.camera)
        if args.depth_png is not None:
            save_depth_and_height_snapshot(
                env,
                args.depth_png,
                title=f"SSR Scene Inspection ({args.camera}): terrain={col_name}, level={level_idx}",
            )
            print(f"[inspect_scene] Saved depth/heightmap snapshot to {args.depth_png}")
        if args.atlas_png is not None:
            render_terrain_atlas_overview(env, args.atlas_png)
            print(f"[inspect_scene] Saved terrain atlas overview to {args.atlas_png}")

        if args.viewer == "none":
            return

        policy = ZeroActionPolicy(1, device)
        if args.viewer == "native":
            SsrNativeViewer(
                env,
                policy,
                show_collisions=args.show_collisions,
                show_sites=args.show_sites,
                start_paused=not args.live,
            ).run()
        else:
            import viser

            server = viser.ViserServer(
                host=args.host, port=args.port, label="SSR-mjlab Scene Inspector"
            )
            print(f"[inspect_scene] Viser scene inspector running at http://{args.host}:{args.port}")
            try:
                SsrViserViewer(
                    env,
                    policy,
                    viser_server=server,
                    show_collisions=args.show_collisions,
                    show_sites=args.show_sites,
                    start_paused=not args.live,
                ).run()
            finally:
                server.stop()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect the 31-DoF (21 policy DoF) AgiBot X2 Ultra robot model, SSR terrains, and depth views."
    )
    parser.add_argument("--mode", choices=("robot", "scene"), default="scene")
    parser.add_argument("--viewer", choices=("native", "viser", "none"), default="native")
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=DEFAULT_CAMERA_PRESET,
        help="Depth camera preset ('waist' default, or 'head').",
    )
    terrain_choices = (*TERRAIN_COLUMNS, *TERRAIN_NAME_ALIASES.keys())
    parser.add_argument("--terrain", choices=terrain_choices, default="stairs_up")
    parser.add_argument("--level", type=int, default=10)
    parser.add_argument("--num-levels", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-collisions", action="store_true")
    parser.add_argument("--show-sites", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--depth-png", type=Path, default=None)
    parser.add_argument("--atlas-png", type=Path, default=None)
    parser.add_argument("--camera-png", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "robot":
        _run_robot_mode(args)
    else:
        _run_scene_mode(args)


if __name__ == "__main__":
    main()
