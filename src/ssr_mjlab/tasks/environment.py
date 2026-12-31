"""SSR MJLab RL environment integrating terrain curriculum, Warp depth, and multi-group rewards."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_from_matrix

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer

from ssr_mjlab.robots.x2_ultra.config import (
    ALL_DEFAULT_JOINT_POS,
    DEFAULT_JOINT_POS,
    FOOT_BODY_NAMES,
    FOOT_SOLE_SITE_NAMES,
    HAND_PALM_SITE_NAMES,
    JOINT_POS_LOWER,
    JOINT_POS_UPPER,
    NUM_ACTIONS,
)
from ssr_mjlab.sensors.depth_camera import SsrDepthCamera
from ssr_mjlab.tasks.commands import SsrCommandManager
from ssr_mjlab.tasks.curriculum import SsrCurriculum
from ssr_mjlab.tasks.env_cfg import SsrEnvCfg
from ssr_mjlab.tasks.observations import (
    RollingFrameHistory,
    compute_amp_frame,
    compute_privileged_state,
    compute_proprio_pair,
    make_privileged_core_fn,
)
from ssr_mjlab.tasks.rewards import SsrRewardComputer
from ssr_mjlab.tasks.terminations import compute_terminations
from ssr_mjlab.terrains.broadphase import TerrainBroadphase
from ssr_mjlab.terrains.generators import GeneratedTerrain, generate_ssr_terrain
from ssr_mjlab.terrains.heights import TerrainHeightField


class SsrEnv(ManagerBasedRlEnv):
    """Full SSR training and evaluation environment backed by MJLab + Warp."""

    cfg: SsrEnvCfg

    def __init__(self, cfg: SsrEnvCfg, device: str, **kwargs):
        cfg = copy.copy(cfg)
        cfg.scene = copy.copy(cfg.scene)
        holder: dict[str, GeneratedTerrain] = {}

        orig_spec_fn = cfg.scene.spec_fn

        def _spec_fn(spec):
            if orig_spec_fn is not None:
                orig_spec_fn(spec)
            holder["gen"] = generate_ssr_terrain(spec, cfg.terrain_cfg)

        cfg.scene.spec_fn = _spec_fn
        self._generated_holder = holder
        super().__init__(cfg, device=device, **kwargs)

    def load_managers(self) -> None:
        self._generated_terrain: GeneratedTerrain = self._generated_holder["gen"]
        self.heightfield = TerrainHeightField(self._generated_terrain, device=self.device)
        self.ssr_curriculum = SsrCurriculum(
            self.num_envs,
            self.heightfield,
            device=self.device,
            initial_max_level=self.cfg.initial_max_terrain_level,
            terrain_proportions=self.cfg.terrain_cfg.terrain_proportions,
        )
        self.ssr_commands = SsrCommandManager(
            self.num_envs,
            device=self.device,
            zero_cmd_prob=float(self.cfg.zero_cmd_prob),
        )
        self.ssr_rewards = SsrRewardComputer(
            self.num_envs,
            device=self.device,
            step_dt=self.step_dt,
            use_amp=self.cfg.use_amp,
            compile_kernels=self.cfg.compile_env_kernels,
        )
        self.proprio_history = RollingFrameHistory(
            self.num_envs, self.cfg.proprio_history_len, 72, device=self.device
        )
        self.amp_history = RollingFrameHistory(
            self.num_envs, self.cfg.amp_history_len, 63, device=self.device
        )

        super().load_managers()

        robot = self.scene["robot"]
        # Canonical right-first site indices
        fs_ids, fs_names = robot.find_sites(FOOT_SOLE_SITE_NAMES, preserve_order=True)
        if tuple(fs_names) != FOOT_SOLE_SITE_NAMES:
            raise ValueError(f"Expected foot sole sites {FOOT_SOLE_SITE_NAMES}, got {fs_names}")
        self.foot_site_ids = torch.tensor(fs_ids, dtype=torch.long, device=self.device)

        hs_ids, hs_names = robot.find_sites(HAND_PALM_SITE_NAMES, preserve_order=True)
        if tuple(hs_names) != HAND_PALM_SITE_NAMES:
            raise ValueError(f"Expected hand sites {HAND_PALM_SITE_NAMES}, got {hs_names}")
        self.hand_site_ids = torch.tensor(hs_ids, dtype=torch.long, device=self.device)

        # Direct global sim.data indices bypass mjlab EntityData.site_pos_w's quat_from_matrix overhead
        self._root_world_body_id = int(robot.indexing.root_body_id)
        self._foot_world_site_ids = robot.indexing.site_ids[self.foot_site_ids].to(
            device=self.device, dtype=torch.long
        )
        self._hand_world_site_ids = robot.indexing.site_ids[self.hand_site_ids].to(
            device=self.device, dtype=torch.long
        )
        self._foot_world_body_ids = self.sim.model.site_bodyid[
            self._foot_world_site_ids
        ].to(device=self.device, dtype=torch.long)
        self._priv_core_fn = make_privileged_core_fn(
            compile_kernel=bool(
                self.cfg.compile_env_kernels and torch.device(self.device).type == "cuda"
            )
        )
        self._pushed_env_ids: torch.Tensor | None = None

        # Canonical right-first order into foot_contacts sensor output
        foot_sensor = self.scene["foot_contacts"]
        p_names = list(foot_sensor.primary_names)
        self._foot_sensor_order = torch.tensor(
            [p_names.index(FOOT_BODY_NAMES[0]), p_names.index(FOOT_BODY_NAMES[1])],
            dtype=torch.long,
            device=self.device,
        )

        self.foot_contact_forces_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.foot_contacts_binary = torch.zeros(
            self.num_envs, 2, dtype=torch.bool, device=self.device
        )

        self.depth_camera: SsrDepthCamera | None = (
            SsrDepthCamera(self, self.cfg.depth_cfg) if self.cfg.enable_depth else None
        )
        self.terrain_broadphase = (
            TerrainBroadphase.install(self.sim) if self.cfg.spatial_broadphase else None
        )

        # AMP style reward callback can be attached by trainer when use_amp=True
        self.amp_style_fn = None

        self._default_joint_pos = torch.tensor(
            DEFAULT_JOINT_POS, dtype=torch.float32, device=self.device
        )
        self._all_default_joint_pos = torch.tensor(
            ALL_DEFAULT_JOINT_POS, dtype=torch.float32, device=self.device
        )
        self._policy_pos_lower = torch.tensor(
            JOINT_POS_LOWER, dtype=torch.float32, device=self.device
        )
        self._policy_pos_upper = torch.tensor(
            JOINT_POS_UPPER, dtype=torch.float32, device=self.device
        )
        self._last_obs: dict[str, torch.Tensor] | None = None
        self._cvel_dirty: bool = False

    def _update_foot_contacts(self) -> None:
        foot_sensor = self.scene["foot_contacts"]
        # Negate to get ground reaction force on feet in world frame
        forces = -foot_sensor.data.force[:, self._foot_sensor_order, :]
        self.foot_contact_forces_w.copy_(forces)
        # Aggregate peak vertical reaction across physics substeps to filter 1-substep solver dips
        force_hist = foot_sensor.data.force_history
        if force_hist is not None:
            # mjlab ContactSensor force_history layout is [B, N, H, 3]
            fz_peak = (-force_hist[:, self._foot_sensor_order, :, 2]).amax(dim=2)
        else:
            fz_peak = forces[:, :, 2]
        self.foot_contacts_binary.copy_(
            fz_peak > self.cfg.foot_contact_force_threshold_n
        )

    def _render_depth(self) -> torch.Tensor:
        if self.depth_camera is not None:
            norm_depth, _ = self.depth_camera.render()
            return norm_depth
        return torch.zeros(
            self.num_envs,
            1,
            self.cfg.depth_cfg.height,
            self.cfg.depth_cfg.width,
            device=self.device,
        )

    def _assemble_obs(
        self,
        proprio: torch.Tensor,
        privileged: torch.Tensor,
        amp_frame: torch.Tensor,
        p_hist: torch.Tensor,
        a_hist: torch.Tensor,
        depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        obs = {
            "proprio": proprio,
            "proprio_history": p_hist.clone(),
            "depth": depth.clone(),
            "privileged": privileged,
            "amp_obs": a_hist.reshape(self.num_envs, -1).clone(),
            "amp_frame": amp_frame,
            "terrain_type": self.ssr_curriculum.terrain_types.clone(),
        }
        self._last_obs = obs
        return obs

    def _collect_obs(self, *, push_history: bool) -> dict[str, torch.Tensor]:
        self._update_foot_contacts()
        proprio, proprio_clean = compute_proprio_pair(self)
        privileged = compute_privileged_state(self, proprio_clean)
        amp_frame = compute_amp_frame(self, proprio_clean, privileged)
        depth = self._render_depth()

        if push_history:
            p_hist = self.proprio_history.push(proprio)
            a_hist = self.amp_history.push(amp_frame)
        else:
            p_hist = self.proprio_history.buffer
            a_hist = self.amp_history.buffer

        return self._assemble_obs(proprio, privileged, amp_frame, p_hist, a_hist, depth)

    def _forward_kinematics(self) -> None:
        """Refresh kinematics + com_pos + com_vel without running collision detection or solver."""
        if self.terrain_broadphase is not None:
            self.terrain_broadphase.forward_kinematics()
            return
        with wp.ScopedDevice(self.sim.wp_device):
            mjwarp.kinematics(self.sim.wp_model, self.sim.wp_data)
            mjwarp.com_pos(self.sim.wp_model, self.sim.wp_data)
            mjwarp.com_vel(self.sim.wp_model, self.sim.wp_data)
        self.sim._notify_data_changed()

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.sim.data.xpos[:, self._root_world_body_id]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.sim.data.xquat[:, self._root_world_body_id]

    @property
    def foot_sole_pos_w(self) -> torch.Tensor:
        return self.sim.data.site_xpos[:, self._foot_world_site_ids, :]

    @property
    def hand_palm_pos_w(self) -> torch.Tensor:
        return self.sim.data.site_xpos[:, self._hand_world_site_ids, :]

    @property
    def foot_sole_xmat_w(self) -> torch.Tensor:
        return self.sim.data.site_xmat[:, self._foot_world_site_ids, :]

    @property
    def foot_sole_yaw(self) -> torch.Tensor:
        xmat = self.foot_sole_xmat_w
        return torch.atan2(xmat[..., 1, 0], xmat[..., 0, 0])

    @property
    def foot_sole_vel_w(self) -> torch.Tensor:
        cvel = self.sim.data.cvel[:, self._foot_world_body_ids, :]
        subtree_com = self.sim.data.subtree_com[:, self._root_world_body_id].unsqueeze(1)
        offset = subtree_com - self.foot_sole_pos_w
        return cvel[..., 3:6] - torch.cross(cvel[..., 0:3], offset, dim=-1)

    def _place_envs_on_tiles(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        robot = self.scene["robot"]
        jctrl = self.action_manager.get_term("joint_control")
        eff_fwd = torch.where(
            self.ssr_curriculum.omnidirectional_mask,
            self.ssr_commands.omni_cmd[:, 0],
            self.ssr_commands.world_fwd_speed,
        )
        spawns = self.ssr_curriculum.get_spawn_origins(
            env_ids,
            world_fwd_speed=eff_fwd,
            end_pad_length=self.cfg.terrain_cfg.end_pad_length,
        )

        root_state = torch.zeros(len(env_ids), 13, device=self.device)
        root_state[:, 0] = spawns[:, 0]
        root_state[:, 1] = spawns[:, 1]
        root_state[:, 2] = spawns[:, 2] + 0.68
        tilt_r = float(self.cfg.reset_tilt_range_rad)
        if self.cfg.enable_domain_randomization and tilt_r > 0.0:
            roll = torch.empty(len(env_ids), device=self.device).uniform_(-tilt_r, tilt_r)
            pitch = torch.empty(len(env_ids), device=self.device).uniform_(-tilt_r, tilt_r)
            yaw = torch.zeros(len(env_ids), device=self.device)
            root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        else:
            root_state[:, 3] = 1.0  # identity quaternion (w=1)
        robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        jpos_all = self._all_default_joint_pos.unsqueeze(0).expand(len(env_ids), -1).clone()
        pos_noise = float(self.cfg.reset_joint_pos_noise_rad)
        if self.cfg.enable_domain_randomization and pos_noise > 0.0:
            n_pol = jctrl.action_dim
            noise = torch.empty(len(env_ids), n_pol, device=self.device).uniform_(
                -pos_noise, pos_noise
            )
            jpos_all[:, :n_pol] = (jpos_all[:, :n_pol] + noise).clamp(
                self._policy_pos_lower, self._policy_pos_upper
            )
        jvel_all = torch.zeros_like(jpos_all)
        robot.write_joint_state_to_sim(
            jpos_all, jvel_all, joint_ids=jctrl._all_joint_ids, env_ids=env_ids
        )

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        self.extras.setdefault("log", {})
        super()._reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        self.ssr_curriculum.exited_terrain[env_ids] = False
        self.ssr_commands.resample(
            env_ids,
            self.ssr_curriculum.terrain_types,
            self.ssr_curriculum.omnidirectional_mask,
        )
        self._place_envs_on_tiles(env_ids)
        if self.depth_camera is not None:
            self.depth_camera.reset(env_ids)
        self.ssr_rewards.reset(env_ids)

    def reset(self, *, env_ids: torch.Tensor | None = None, **kwargs):
        self.extras["log"] = {}
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        ids = all_ids if env_ids is None else env_ids.to(self.device)
        full_reset = len(ids) == self.num_envs
        self._reset_idx(ids)
        self.scene.write_data_to_sim(env_ids=ids)
        if self.terrain_broadphase is not None:
            if full_reset:
                self.terrain_broadphase.forward_full()
            else:
                self.terrain_broadphase.forward_after_reset()
        else:
            self.sim.forward()
        self._cvel_dirty = False

        self.ssr_curriculum.update_live_tile_metadata(
            self.scene["robot"].data.root_link_pos_w[:, :2]
        )
        self.ssr_commands.update(
            0.0,
            self.scene["robot"].data.root_link_quat_w,
            self.ssr_curriculum.terrain_types,
            self.ssr_curriculum.omnidirectional_mask,
        )
        self._update_foot_contacts()
        proprio, proprio_clean = compute_proprio_pair(self)
        privileged = compute_privileged_state(self, proprio_clean)
        amp_frame = compute_amp_frame(self, proprio_clean, privileged)
        self.proprio_history.reset(ids, proprio)
        self.amp_history.reset(ids, amp_frame)
        depth = self._render_depth()

        obs = self._assemble_obs(
            proprio,
            privileged,
            amp_frame,
            self.proprio_history.buffer,
            self.amp_history.buffer,
            depth,
        )
        return obs, {}

    def get_observations(self) -> dict[str, torch.Tensor]:
        if self._last_obs is None:
            return self._collect_obs(push_history=False)
        return self._last_obs

    def update_visualizers(self, visualizer: DebugVisualizer) -> None:
        super().update_visualizers(visualizer)
        self.ssr_commands.debug_vis(visualizer, self.scene["robot"])

    def step(
        self,
        action: torch.Tensor,
        *,
        imagined_mu_b: torch.Tensor | None = None,
        imagined_sigma: torch.Tensor | None = None,
    ):
        self.extras["log"] = {}
        robot = self.scene["robot"]
        # Capture pre-step (step t) root pose to align imagined foothold projections with storage targets
        pre_step_root_pos_w = self.root_pos_w.clone()
        pre_step_root_quat_w = self.root_quat_w.clone()

        self.action_manager.process_action(action.to(self.device))
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        if self.cfg.use_kinematics_post_step:
            self._forward_kinematics()
        else:
            self.sim.forward()

        jctrl = self.action_manager.get_term("joint_control")
        self.ssr_curriculum.update_live_tile_metadata(self.root_pos_w[:, :2])
        self.ssr_curriculum.accumulate_expected_distance(
            self.ssr_commands.world_fwd_speed, self.step_dt
        )
        self.ssr_commands.update(
            self.step_dt,
            self.root_quat_w,
            self.ssr_curriculum.terrain_types,
            self.ssr_curriculum.omnidirectional_mask,
            slope_sign_lock=self.ssr_curriculum.spawn_dir,
        )
        self._update_foot_contacts()

        # Terminations & timeouts (Appendix A.7)
        terminated, time_outs, term_reasons = compute_terminations(
            self,
            force_threshold_n=self.cfg.contact_force_threshold_n,
            max_roll_rad=self.cfg.max_roll_rad,
            max_pitch_rad=self.cfg.max_pitch_rad,
            gap_drop_threshold_m=self.cfg.gap_drop_threshold_m,
        )
        dones = terminated | time_outs
        boot_time_outs = time_outs & (~terminated)
        self.reset_terminated = terminated
        self.reset_time_outs = time_outs
        self.reset_buf = dones
        self.extras["time_outs"] = boot_time_outs.clone()
        self.extras["terminations"] = term_reasons

        # Three reward groups: locomotion r^l, foothold r^f, AMP style r^s
        r_l, reward_terms = self.ssr_rewards.compute_locomotion(self)
        r_f = self.ssr_rewards.compute_foothold(
            self,
            imagined_mu_b=imagined_mu_b,
            imagined_sigma=imagined_sigma,
            imagined_root_pos_w=pre_step_root_pos_w,
            imagined_root_quat_w=pre_step_root_quat_w,
        )
        # Compute pre-reset observations ONCE BEFORE resets or interval velocity pushes
        proprio_pre, proprio_clean_pre = compute_proprio_pair(self)
        priv_pre = compute_privileged_state(self, proprio_clean_pre)
        amp_frame_pre = compute_amp_frame(self, proprio_clean_pre, priv_pre)
        p_hist = self.proprio_history.push(proprio_pre)
        a_hist = self.amp_history.push(amp_frame_pre)
        amp_obs_pre = a_hist.reshape(self.num_envs, -1).clone()
        t_types_pre = self.ssr_curriculum.terrain_types.clone()

        if self.cfg.use_amp and self.amp_style_fn is not None:
            r_s = self.amp_style_fn(amp_obs_pre, self.ssr_curriculum.terrain_types)
        else:
            r_s = torch.zeros(self.num_envs, device=self.device)

        rewards = {
            "locomotion": r_l * self.step_dt,
            "foothold": r_f * self.step_dt,
            "style": r_s * self.step_dt,
        }
        self.reward_buf = rewards["locomotion"]
        term_keys = list(reward_terms.keys())
        term_means = torch.stack([reward_terms[k] for k in term_keys]).mean(dim=-1).tolist()
        self.extras["reward_terms"] = dict(zip(term_keys, term_means))
        self.extras["pre_reset_root_pos_w"] = self.root_pos_w.clone()
        self.extras["pre_reset_root_quat_w"] = self.root_quat_w.clone()
        self.extras["pre_reset_foot_sole_pos_w"] = self.foot_sole_pos_w.clone()
        self.extras["pre_reset_foot_site_quat_w"] = quat_from_matrix(self.foot_sole_xmat_w)
        self.extras["pre_reset_foot_contact"] = self.foot_contacts_binary.clone()
        self.extras["pre_reset_foot_contact_forces_w"] = self.foot_contact_forces_w.clone()
        self.extras["foothold_stance_rho"] = self.ssr_rewards.last_rho_stance.clone()
        if imagined_sigma is not None:
            self.extras["foothold_imagined_sigma_mean"] = float(imagined_sigma.mean().item())
        self.extras["pre_reset_dof_vel"] = robot.data.joint_vel[:, jctrl.joint_ids].clone()
        self.extras["pre_reset_torques"] = jctrl.torques.clone()
        self.extras["final_obs"] = {
            "proprio": proprio_clean_pre,
            "privileged": priv_pre,
            "amp_obs": amp_obs_pre,
            "amp_frame": amp_frame_pre,
            "terrain_type": t_types_pre,
        }

        # Apply interval randomization (e.g. random pushes) and process resets AFTER pre-reset metrics
        self._cvel_dirty = False
        self._pushed_env_ids = None
        for mode in ("step", "interval"):
            if mode in self.event_manager.available_modes:
                self.event_manager.apply(mode=mode, dt=self.step_dt)

        reset_ids = dones.nonzero(as_tuple=True)[0]
        self.extras["reset_ids"] = reset_ids
        if len(reset_ids) > 0:
            self.ssr_curriculum.update_on_reset(
                reset_ids,
                self.root_pos_w[:, 0],
                self.ssr_commands.world_fwd_speed,
                self.episode_length_buf.to(torch.float32) * self.step_dt,
                tile_length=self.cfg.terrain_cfg.tile_length,
            )
            self._reset_idx(reset_ids)
            self.scene.write_data_to_sim(env_ids=reset_ids)

        if len(reset_ids) > 0 or self._cvel_dirty:
            was_cvel_dirty = self._cvel_dirty
            pushed_ids = self._pushed_env_ids
            # Reset spawn is 1.33 cm above ground (zero contacts) and push only changes qvel[:2]:
            # kinematics + com_pos + com_vel refreshes all derived poses/velocities with zero solver cost.
            self._forward_kinematics()
            self._cvel_dirty = False
            self._pushed_env_ids = None

            if len(reset_ids) > 0:
                self.foot_contacts_binary[reset_ids] = False
                self.foot_contact_forces_w[reset_ids] = 0.0

            if was_cvel_dirty and pushed_ids is None:
                # Fallback for manual _cvel_dirty flag override (e.g. unit tests)
                if len(reset_ids) > 0:
                    self.ssr_curriculum.update_live_tile_metadata(self.root_pos_w[:, :2])
                    self.ssr_commands.update(
                        0.0,
                        self.root_quat_w,
                        self.ssr_curriculum.terrain_types,
                        self.ssr_curriculum.omnidirectional_mask,
                    )
                proprio_post, proprio_clean_post = compute_proprio_pair(self)
                priv_post = compute_privileged_state(self, proprio_clean_post)
                amp_frame_post = compute_amp_frame(self, proprio_clean_post, priv_post)
                self.proprio_history.buffer[:, -1] = proprio_post
                self.amp_history.buffer[:, -1] = amp_frame_post
                proprio_out, priv_out, amp_frame_out = proprio_post, priv_post, amp_frame_post
                if len(reset_ids) > 0:
                    self.proprio_history.reset(reset_ids, proprio_post)
                    self.amp_history.reset(reset_ids, amp_frame_post)
            else:
                if len(reset_ids) > 0:
                    self.ssr_curriculum.update_live_tile_metadata(
                        self.root_pos_w[reset_ids, :2], env_ids=reset_ids
                    )
                    self.ssr_commands.update_subset(
                        reset_ids,
                        self.root_quat_w[reset_ids],
                        self.ssr_curriculum.omnidirectional_mask[reset_ids],
                    )
                if pushed_ids is not None and len(pushed_ids) > 0:
                    dirty_ids = (
                        pushed_ids
                        if len(reset_ids) == 0
                        else torch.unique(torch.cat([reset_ids, pushed_ids]))
                    )
                else:
                    dirty_ids = reset_ids
                proprio_sub, proprio_clean_sub = compute_proprio_pair(self, env_ids=dirty_ids)
                priv_sub = compute_privileged_state(self, proprio_clean_sub, env_ids=dirty_ids)
                amp_sub = compute_amp_frame(self, proprio_clean_sub, priv_sub, env_ids=dirty_ids)

                proprio_out = proprio_pre.clone()
                priv_out = priv_pre.clone()
                amp_frame_out = amp_frame_pre.clone()
                proprio_out[dirty_ids] = proprio_sub
                priv_out[dirty_ids] = priv_sub
                amp_frame_out[dirty_ids] = amp_sub

                if pushed_ids is not None and len(pushed_ids) > 0:
                    self.proprio_history.buffer[pushed_ids, -1] = proprio_out[pushed_ids]
                    self.amp_history.buffer[pushed_ids, -1] = amp_frame_out[pushed_ids]
                if len(reset_ids) > 0:
                    self.proprio_history.reset(reset_ids, proprio_out)
                    self.amp_history.reset(reset_ids, amp_frame_out)
            p_hist = self.proprio_history.buffer
            a_hist = self.amp_history.buffer
        else:
            proprio_out, priv_out, amp_frame_out = proprio_pre, priv_pre, amp_frame_pre

        depth = self._render_depth()
        obs = self._assemble_obs(
            proprio_out, priv_out, amp_frame_out, p_hist, a_hist, depth
        )
        return obs, rewards, dones, self.extras
