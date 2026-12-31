"""MuJoCo sim2sim simulator loop, passive viewer, follow-camera recorder, and ROS 2 depth stream."""

from __future__ import annotations

from collections import deque
import logging
import os
from pathlib import Path
from threading import Event, Lock, Thread
import time
from typing import Any

import mujoco
import numpy as np

from ssr_mjlab.robots.x2_ultra.config import (
    ALL_EFFORT_LIMITS_NM,
    DEFAULT_CAMERA_PRESET,
    DEFAULT_ROOT_POS,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    NUM_ACTIONS,
    NUM_TOTAL_JOINTS,
    get_camera_mount,
)
from ssr_mjlab.sim2sim.bridge import AimdkRos2Bridge, ElasticBand
from ssr_mjlab.sim2sim.depth import (
    CROP_SIZE,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    MujocoDepthCamera,
    RENDER_HEIGHT,
    RENDER_WIDTH,
    normalize_depth_meters,
)
from ssr_mjlab.sim2sim.rate_limiter import RateLimiter
from ssr_mjlab.sim2sim.scene import (
    add_camera_frustum_to_scene,
    build_sim2sim_model,
    composite_overlay,
    configure_render_options,
    depth_to_overlay_rgb,
    reset_robot_to_standing,
)

logger = logging.getLogger(__name__)


class SsrSim2SimSimulator:
    """Runs 200 Hz MuJoCo physics with AimDK ROS 2 bridge, elastic band, viewer, and depth cam."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        video_path: str | Path = "runs/sim2sim/simulation.mp4",
        spawn_pos: tuple[float, float, float] | list[float] | None = None,
        headless: bool = False,
        ros_context=None,
    ) -> None:
        self.config = config
        self.video_path = str(video_path)
        self.headless = bool(headless)
        self._ros_context = ros_context

        self.sim_dt = float(self.config.get("SIMULATE_DT", 0.005))
        self.viewer_dt = float(self.config.get("VIEWER_DT", 0.02))
        self.torques = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float64)
        self.effort_limit = np.asarray(ALL_EFFORT_LIMITS_NM, dtype=np.float64)
        self._fixed_q_default = np.asarray(FIXED_DEFAULT_JOINT_POS, dtype=np.float64)
        self._fixed_kp_default = np.asarray(FIXED_JOINT_KP, dtype=np.float64)
        self._fixed_kd_default = np.asarray(FIXED_JOINT_KD, dtype=np.float64)
        self.rate = RateLimiter(1.0 / self.sim_dt)
        self._stop_event = Event()
        self._data_lock = Lock()
        self._depth_lock = Lock()

        cam_cfg = self.config.get("CAMERA", {})
        raw_preset = cam_cfg.get("preset")
        raw_name = cam_cfg.get("name")
        if raw_preset is not None:
            cam_mount = get_camera_mount(str(raw_preset))
            self.camera_preset = str(cam_mount["preset"])
        elif str(raw_name) == "head_depth_camera":
            cam_mount = get_camera_mount("head")
            self.camera_preset = "head"
        else:
            cam_mount = get_camera_mount(DEFAULT_CAMERA_PRESET)
            self.camera_preset = str(cam_mount["preset"])
        default_cam_name = str(cam_mount["site_name"])
        self.camera_name = str(raw_name if raw_name is not None else default_cam_name)
        self.camera_frame_id = str(cam_cfg.get("frame_id", self.camera_name))
        self.camera_crop_size = int(cam_cfg.get("crop_size", CROP_SIZE))
        self.camera_near_clip = float(cam_cfg.get("near_clip", DEPTH_MIN_M))
        self.camera_far_clip = float(cam_cfg.get("far_clip", DEPTH_MAX_M))
        self.camera_fps = float(cam_cfg.get("frame_rate", 50.0))
        self.depth_delay = int(cam_cfg.get("depth_delay", 0))
        self._latest_depth_norm = np.ones(
            (self.camera_crop_size, self.camera_crop_size), dtype=np.float32
        )
        self._depth_seq = 0
        self._cached_overlay_key: tuple[int, tuple[float, float, float]] | None = None
        self._cached_overlay_rgb: np.ndarray | None = None

        self._gl_prime_renderer: mujoco.Renderer | None = None
        self.viewer = None

        self._init_scene(spawn_pos=spawn_pos)
        self._init_bridge()

        self._cam_mj_data = mujoco.MjData(self.mj_model)
        self._rec_mj_data = mujoco.MjData(self.mj_model)
        self._depth_camera = MujocoDepthCamera(
            self.mj_model,
            self.camera_name,
            render_width=int(cam_cfg.get("render_width", RENDER_WIDTH)),
            render_height=int(cam_cfg.get("render_height", RENDER_HEIGHT)),
            crop_size=self.camera_crop_size,
            near_clip=self.camera_near_clip,
            far_clip=self.camera_far_clip,
        )

        self.sim_thread = Thread(target=self.simulation_thread, name="ssr_sim_physics")
        self.viewer_thread: Thread | None = (
            Thread(target=self.viewer_sync_thread, name="ssr_sim_viewer", daemon=True)
            if not self.headless
            else None
        )
        self.cam_thread = Thread(target=self.camera_thread, name="ssr_sim_depth", daemon=True)
        self.record_thread: Thread | None = None
        if not self.headless and self.config.get("USE_RENDERER", False):
            self.record_thread = Thread(
                target=self.record_video,
                args=(self.video_path,),
                name="ssr_sim_record",
                daemon=True,
            )

    def _prime_offscreen_gl(self) -> None:
        """Create an EGL offscreen context before launching the GLFW passive viewer."""
        if self.headless or os.environ.get("MUJOCO_GL", "").lower() != "egl":
            return
        try:
            self._gl_prime_renderer = mujoco.Renderer(self.mj_model, height=64, width=64)
            self._gl_prime_renderer.update_scene(self.mj_data)
            self._gl_prime_renderer.render()
            logger.info("Primed EGL offscreen context before viewer launch.")
        except Exception as exc:
            logger.warning("Failed to prime EGL context: %s", exc)

    def _init_scene(
        self, *, spawn_pos: tuple[float, float, float] | list[float] | None
    ) -> None:
        scene_name = self.config.get("SCENE", "course")
        seed = int(self.config.get("TERRAIN_SEED", 42))
        logger.info(
            "Building sim2sim scene '%s' (seed=%d, camera=%s) ...",
            scene_name,
            seed,
            self.camera_preset,
        )
        self.info = build_sim2sim_model(
            scene_name, seed=seed, camera_preset=self.camera_preset
        )
        self.mj_model = self.info.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_model.opt.timestep = self.sim_dt

        start_pos = DEFAULT_ROOT_POS if spawn_pos is None else tuple(float(v) for v in spawn_pos)
        reset_robot_to_standing(self.info, self.mj_data, start_pos)
        self._prime_offscreen_gl()

        self.elastic_band = ElasticBand()
        z_offset = float(self.elastic_band.point[2]) - float(DEFAULT_ROOT_POS[2])
        self.elastic_band.point = np.array(
            [start_pos[0], start_pos[1], start_pos[2] + z_offset], dtype=np.float64
        )
        band_body_name = str(self.config.get("BAND_ATTACHED_LINK", "torso_link"))
        self.band_attached_link = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY, band_body_name
        )
        if self.band_attached_link < 0:
            self.band_attached_link = self.info.torso_body_id
        if self.config.get("ENABLE_ELASTIC_BAND", True) and self.elastic_band.enable:
            self.mj_data.xfrc_applied[self.band_attached_link, :3] = self.elastic_band.advance(
                self.mj_data.qpos[:3], self.mj_data.qvel[:3]
            )

        self._viewer_mj_data = mujoco.MjData(self.mj_model)
        self._viewer_mj_data.qpos[:] = self.mj_data.qpos
        self._viewer_mj_data.qvel[:] = self.mj_data.qvel
        self._viewer_mj_data.xfrc_applied[:] = self.mj_data.xfrc_applied
        mujoco.mj_forward(self.mj_model, self._viewer_mj_data)

        if self.headless:
            return

        from mujoco import viewer as mj_viewer

        key_cb = (
            self.elastic_band.key_callback
            if self.config.get("ENABLE_ELASTIC_BAND", True)
            else None
        )
        # Pass private _viewer_mj_data so passive viewer rendering/locking never stalls 200 Hz physics.
        self.viewer = mj_viewer.launch_passive(
            self.mj_model,
            self._viewer_mj_data,
            key_callback=key_cb,
            show_left_ui=False,
            show_right_ui=False,
        )
        configure_render_options(
            self.viewer.opt, show_camera_viz=bool(self.config.get("SHOW_CAMERA_VIZ", True))
        )
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
        if self.config.get("SHOW_DEPTH_OVERLAY", True):
            # Force mjr_overlay before mjr_drawPixels so 2D GL state stays clean with UI hidden.
            self.viewer.set_texts(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    " ",
                    "",
                )
            )

    def _init_bridge(self) -> None:
        ros_cfg = self.config.get("ROS", {})
        domain_id = ros_cfg.get("domain_id")
        self.bridge = AimdkRos2Bridge(
            self.info,
            ros_cfg=ros_cfg,
            domain_id=int(domain_id) if domain_id is not None else None,
            context=self._ros_context,
        )
        if self.config.get("USE_JOYSTICK", True):
            self.bridge.setup_joystick(
                device_id=int(self.config.get("JOYSTICK_DEVICE", 0)),
                js_type=str(self.config.get("JOYSTICK_TYPE", "xbox")),
            )

    def compute_torques(self) -> None:
        has_cmd, q_des, dq_des, tau_ff, kp, kd = self.bridge.get_latest_command()
        if has_cmd:
            q_cur = self.mj_data.qpos[self.info.qpos_adr]
            dq_cur = self.mj_data.qvel[self.info.dof_adr]
            self.torques[:NUM_ACTIONS] = (
                tau_ff + kp * (q_des - q_cur) + kd * (dq_des - dq_cur)
            )
            has_fixed, fq_des, fdq_des, ftau_ff, fkp, fkd = (
                self.bridge.get_latest_fixed_command()
            )
            eff_fq = np.where(has_fixed, fq_des, self._fixed_q_default)
            eff_fdq = np.where(has_fixed, fdq_des, 0.0)
            eff_ftau = np.where(has_fixed, ftau_ff, 0.0)
            eff_fkp = np.where(has_fixed, fkp, self._fixed_kp_default)
            eff_fkd = np.where(has_fixed, fkd, self._fixed_kd_default)
            fq_cur = self.mj_data.qpos[self.info.fixed_qpos_adr]
            fdq_cur = self.mj_data.qvel[self.info.fixed_dof_adr]
            self.torques[NUM_ACTIONS:] = (
                eff_ftau + eff_fkp * (eff_fq - fq_cur) + eff_fkd * (eff_fdq - fdq_cur)
            )
        else:
            self.torques.fill(0.0)
        self.torques = np.clip(self.torques, -self.effort_limit, self.effort_limit)

    def sim_step(self) -> None:
        with self._data_lock:
            qpos = self.mj_data.qpos.copy()
            qvel = self.mj_data.qvel.copy()
            qacc = self.mj_data.qacc.copy()
            act_force = self.mj_data.actuator_force.copy()
            sim_time_s = float(self.mj_data.time)

        self.bridge.publish_low_state(qpos, qvel, qacc, act_force, sim_time_s)
        if self.bridge.joystick is not None:
            self.bridge.publish_joystick(sim_time_s=sim_time_s)

        with self._data_lock:
            if self.config.get("ENABLE_ELASTIC_BAND", True) and self.elastic_band.enable:
                self.mj_data.xfrc_applied[self.band_attached_link, :3] = (
                    self.elastic_band.advance(self.mj_data.qpos[:3], self.mj_data.qvel[:3])
                )
            elif self.config.get("ENABLE_ELASTIC_BAND", True):
                self.mj_data.xfrc_applied[self.band_attached_link, :3] = 0.0

            self.compute_torques()
            self.mj_data.ctrl[:NUM_TOTAL_JOINTS] = self.torques
            mujoco.mj_step(self.mj_model, self.mj_data)

    def _snapshot_kinematics(self, dst_data: mujoco.MjData) -> float:
        """Copy live ``qpos`` into a private ``MjData`` and update forward kinematics lock-free."""
        with self._data_lock:
            dst_data.qpos[:] = self.mj_data.qpos
            sim_time_s = float(self.mj_data.time)
        mujoco.mj_kinematics(self.mj_model, dst_data)
        mujoco.mj_camlight(self.mj_model, dst_data)
        return sim_time_s

    def _update_camera_viz(self) -> None:
        if self.viewer is None or not self.config.get("SHOW_CAMERA_VIZ", True):
            return
        user_scn = getattr(self.viewer, "user_scn", None)
        if user_scn is None:
            return
        with self.viewer.lock():
            user_scn.ngeom = 0
            add_camera_frustum_to_scene(
                user_scn, self.mj_model, self._viewer_mj_data, self.camera_name, aspect=1.0
            )

    def _update_depth_overlay(self) -> None:
        if self.viewer is None or not self.config.get("SHOW_DEPTH_OVERLAY", True):
            return
        vp = self.viewer.viewport
        if vp.width <= 0 or vp.height <= 0:
            return
        cmd_vel = self.bridge.get_latest_cmd_vel()
        with self._depth_lock:
            depth_seq = self._depth_seq
            key = (depth_seq, cmd_vel)
            if self._cached_overlay_key != key or self._cached_overlay_rgb is None:
                depth_norm = self._latest_depth_norm.copy()
                need_render = True
            else:
                depth_norm = None
                need_render = False
        if need_render and depth_norm is not None:
            self._cached_overlay_rgb = depth_to_overlay_rgb(
                depth_norm, scale=4, velocities=cmd_vel
            )
            self._cached_overlay_key = key
        rgb = self._cached_overlay_rgb
        if rgb is None:
            return
        h, w = rgb.shape[:2]
        margin = 12
        if vp.width < w + margin or vp.height < h + margin:
            return
        rect = mujoco.MjrRect(
            left=vp.left + vp.width - w - margin,
            bottom=vp.bottom + vp.height - h - margin,
            width=w,
            height=h,
        )
        self.viewer.set_images((rect, rgb))

    def _is_running(self) -> bool:
        if self._stop_event.is_set():
            return False
        if self.viewer is not None and not self.viewer.is_running():
            return False
        return True

    def simulation_thread(self) -> None:
        sim_cnt = 0
        start_time = time.time()
        while self._is_running():
            self.sim_step()
            sim_cnt += 1
            if sim_cnt % 1000 == 0:
                end_time = time.time()
                logger.info("Physics FPS: %.2f", 1000.0 / max(end_time - start_time, 1e-6))
                start_time = end_time
            self.rate.sleep()

    def viewer_sync_thread(self) -> None:
        """Dedicated viewer sync loop decoupled from 200 Hz physics."""
        if self.viewer is None:
            return
        rate = RateLimiter(1.0 / self.viewer_dt)
        while self._is_running():
            with self._data_lock:
                self._viewer_mj_data.qpos[:] = self.mj_data.qpos
                self._viewer_mj_data.qvel[:] = self.mj_data.qvel
                self._viewer_mj_data.xfrc_applied[:] = self.mj_data.xfrc_applied
            mujoco.mj_kinematics(self.mj_model, self._viewer_mj_data)
            mujoco.mj_camlight(self.mj_model, self._viewer_mj_data)
            self._update_camera_viz()
            self._update_depth_overlay()
            self.viewer.sync()
            rate.sleep()

    def camera_thread(self) -> None:
        rate = RateLimiter(self.camera_fps)
        delay_buf: deque[np.ndarray] = deque(maxlen=max(1, self.depth_delay + 1))
        frame_count = 0
        frame_times: deque[float] = deque()
        try:
            while self._is_running():
                sim_time_s = self._snapshot_kinematics(self._cam_mj_data)
                depth_m = self._depth_camera.render_meters(self._cam_mj_data)
                if self.depth_delay > 0:
                    delay_buf.append(depth_m.copy())
                    depth_out = (
                        delay_buf[-(self.depth_delay + 1)]
                        if len(delay_buf) > self.depth_delay
                        else delay_buf[0]
                    )
                else:
                    depth_out = depth_m

                self.bridge.publish_depth_meters(
                    depth_out, sim_time_s=sim_time_s, frame_id=self.camera_frame_id
                )
                norm = normalize_depth_meters(
                    depth_out,
                    near_clip=self.camera_near_clip,
                    far_clip=self.camera_far_clip,
                )
                with self._depth_lock:
                    self._latest_depth_norm = norm
                    self._depth_seq += 1

                now = time.time()
                frame_times.append(now)
                while frame_times and frame_times[0] < now - 1.0:
                    frame_times.popleft()
                frame_count += 1
                if frame_count % 250 == 0:
                    logger.info(
                        "[Depth Camera] FPS: %.1f, Frames: %d",
                        float(len(frame_times)),
                        frame_count,
                    )
                rate.sleep()
        except Exception as exc:
            if self._is_running():
                logger.error("[Depth Camera] Render thread error: %s", exc)
        finally:
            self._depth_camera.release()

    def record_video(self, filename: str = "runs/sim2sim/simulation.mp4") -> None:
        """Follow camera on torso_link at VIEWER_DT; lazily opens video when ``R`` is active."""
        import imageio

        fps = max(1, round(1.0 / self.viewer_dt))
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        show_camera_viz = bool(self.config.get("SHOW_CAMERA_VIZ", True))
        show_depth_overlay = bool(self.config.get("SHOW_DEPTH_OVERLAY", True))
        scene_opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(scene_opt)
        configure_render_options(scene_opt, show_camera_viz=show_camera_viz)
        root_id = self.info.torso_body_id
        renderer: mujoco.Renderer | None = None
        video = None
        logger.info("Video recording thread started (press R in MuJoCo window to record).")
        try:
            while self._is_running():
                if getattr(self.elastic_band, "video_recording", 0):
                    if renderer is None:
                        renderer = mujoco.Renderer(self.mj_model, height=720, width=1280)
                    if video is None:
                        Path(filename).parent.mkdir(parents=True, exist_ok=True)
                        video = imageio.get_writer(filename, fps=fps)
                    self._snapshot_kinematics(self._rec_mj_data)
                    cam.lookat[:] = self._rec_mj_data.xpos[root_id].copy()
                    cam.distance = 3.2
                    cam.azimuth = 90.0
                    cam.elevation = -20.0
                    renderer.update_scene(
                        self._rec_mj_data, camera=cam, scene_option=scene_opt
                    )
                    if show_camera_viz:
                        add_camera_frustum_to_scene(
                            renderer.scene,
                            self.mj_model,
                            self._rec_mj_data,
                            self.camera_name,
                            aspect=1.0,
                        )
                    frame_rgb = renderer.render()
                    if show_depth_overlay:
                        with self._depth_lock:
                            depth_norm = self._latest_depth_norm.copy()
                        frame_rgb = composite_overlay(
                            frame_rgb, depth_norm, self.bridge.get_latest_cmd_vel()
                        )
                    video.append_data(frame_rgb)
                time.sleep(self.viewer_dt)
        finally:
            if video is not None:
                video.close()
                logger.info("Video saved to %s", filename)
            if renderer is not None:
                renderer.close()

    def start(self) -> None:
        self.sim_thread.start()
        if self.viewer_thread is not None:
            self.viewer_thread.start()
        self.cam_thread.start()
        if self.record_thread is not None:
            self.record_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
        if self.sim_thread.ident is not None:
            self.sim_thread.join(timeout=2.0)
        if self.viewer_thread is not None and self.viewer_thread.ident is not None:
            self.viewer_thread.join(timeout=2.0)
        if self.cam_thread.ident is not None:
            self.cam_thread.join(timeout=2.0)
        else:
            self._depth_camera.release()
        if self.record_thread is not None and self.record_thread.ident is not None:
            self.record_thread.join(timeout=2.0)
        if self._gl_prime_renderer is not None:
            self._gl_prime_renderer.close()
            self._gl_prime_renderer = None
        self.bridge.close()
