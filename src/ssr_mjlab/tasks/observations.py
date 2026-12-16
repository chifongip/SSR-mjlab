"""SSR Table 8 observations, privileged state (375), AMP state (63), and history buffers."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from ssr_mjlab.robots.x2_ultra.config import (
    NUM_ACTIONS,
    OBS_CLIP,
    OBS_HEIGHT_CLIP,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_CMD,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    OBS_SCALE_HEIGHT,
    OBS_SCALE_PREV_ACTION,
)
from ssr_mjlab.tasks.rewards import TARGET_BASE_HEIGHT


_CMD_SCALE_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_PROPRIO_NOISE_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _cmd_scale_tensor(ref: torch.Tensor) -> torch.Tensor:
    key = (ref.device, ref.dtype)
    cached = _CMD_SCALE_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(OBS_SCALE_CMD, device=ref.device, dtype=ref.dtype)
        _CMD_SCALE_CACHE[key] = cached
    return cached


def _proprio_noise_scale_tensor(ref: torch.Tensor) -> torch.Tensor:
    """Scaled uniform half-range noise per 72-dim proprioception entry (legged_gym convention)."""
    key = (ref.device, ref.dtype)
    cached = _PROPRIO_NOISE_CACHE.get(key)
    if cached is None:
        vec = torch.zeros(72, device=ref.device, dtype=ref.dtype)
        vec[0:3] = 0.2 * OBS_SCALE_ANG_VEL  # +/-0.2 rad/s -> +/-0.05
        vec[3:6] = 0.03  # projected gravity +/-0.03
        # cmd [6:9] = 0.0
        vec[9:30] = 0.01 * OBS_SCALE_DOF_POS  # +/-0.01 rad
        vec[30:51] = 1.5 * OBS_SCALE_DOF_VEL  # +/-1.5 rad/s -> +/-0.075
        # prev_act [51:72] = 0.0
        _PROPRIO_NOISE_CACHE[key] = vec
        cached = vec
    return cached


def _world_points_in_base_frame(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    points_w: torch.Tensor,  # [N, K, 3]
) -> torch.Tensor:
    diff = points_w - root_pos_w.unsqueeze(1)
    q = root_quat_w.unsqueeze(1).expand(-1, points_w.shape[1], -1)
    return quat_apply_inverse(q, diff).reshape(root_pos_w.shape[0], -1)


def _world_vels_in_base_frame(
    root_quat_w: torch.Tensor,
    vels_w: torch.Tensor,  # [N, K, 3]
) -> torch.Tensor:
    q = root_quat_w.unsqueeze(1).expand(-1, vels_w.shape[1], -1)
    return quat_apply_inverse(q, vels_w).reshape(root_quat_w.shape[0], -1)


def compute_proprio_pair(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (noisy_or_clean_proprio, clean_proprio) of shape [N, 72]."""
    robot = env.scene["robot"]
    joint_ctrl = env.action_manager.get_term("joint_control")
    jids = joint_ctrl.joint_ids

    omega_b = robot.data.root_link_ang_vel_b * OBS_SCALE_ANG_VEL  # [N, 3]
    g_b = robot.data.projected_gravity_b  # [N, 3]
    cmd = env.ssr_commands.commands * _cmd_scale_tensor(omega_b)  # [N, 3]
    q = (robot.data.joint_pos[:, jids] - joint_ctrl.standing_pos) * OBS_SCALE_DOF_POS  # [N, 21]
    dq = robot.data.joint_vel[:, jids] * OBS_SCALE_DOF_VEL  # [N, 21]
    prev_act = joint_ctrl.clipped_actions * OBS_SCALE_PREV_ACTION  # [N, 21]
    clean = torch.cat([omega_b, g_b, cmd, q, dq, prev_act], dim=-1).clamp(
        -OBS_CLIP, OBS_CLIP
    )
    if getattr(env.cfg, "enable_proprio_noise", False):
        noise_scale = _proprio_noise_scale_tensor(clean)
        noisy = (
            clean + torch.empty_like(clean).uniform_(-1.0, 1.0) * noise_scale
        ).clamp(-OBS_CLIP, OBS_CLIP)
        return noisy, clean
    return clean, clean


def compute_proprio(env, *, add_noise: bool | None = None) -> torch.Tensor:
    """Compute scaled, centered current proprioception o^p_t of shape [N, 72]."""
    noisy, clean = compute_proprio_pair(env)
    use_noise = (
        bool(getattr(env.cfg, "enable_proprio_noise", False))
        if add_noise is None
        else bool(add_noise)
    )
    if use_noise and not getattr(env.cfg, "enable_proprio_noise", False):
        noise_scale = _proprio_noise_scale_tensor(clean)
        return (
            clean + torch.empty_like(clean).uniform_(-1.0, 1.0) * noise_scale
        ).clamp(-OBS_CLIP, OBS_CLIP)
    return noisy if use_noise else clean


def compute_privileged_state(env, proprio: torch.Tensor) -> torch.Tensor:
    """Compute exact 375-dim privileged state s_t (Table 8, canonical right-first order)."""
    robot = env.scene["robot"]
    root_pos_w = robot.data.root_link_pos_w
    root_quat_w = robot.data.root_link_quat_w
    v_b = robot.data.root_link_lin_vel_b  # [N, 3]

    # Canonical right-first foot and hand sites
    foot_pos_w = robot.data.site_pos_w[:, env.foot_site_ids, :]  # [N, 2, 3]
    foot_quat_w = robot.data.site_quat_w[:, env.foot_site_ids, :]  # [N, 2, 4]
    foot_vel_w = robot.data.site_lin_vel_w[:, env.foot_site_ids, :]  # [N, 2, 3]
    hand_pos_w = robot.data.site_pos_w[:, env.hand_site_ids, :]  # [N, 2, 3]

    v_f_b = _world_vels_in_base_frame(root_quat_w, foot_vel_w)  # [N, 6]
    p_h_b = _world_points_in_base_frame(root_pos_w, root_quat_w, hand_pos_w)  # [N, 6]
    p_f_b = _world_points_in_base_frame(root_pos_w, root_quat_w, foot_pos_w)  # [N, 6]
    c = env.foot_contacts_binary.to(torch.float32)  # [N, 2]

    h_b = (
        (env.heightfield.sample_base_heightmap(root_pos_w, root_quat_w) - TARGET_BASE_HEIGHT)
        .clamp(-OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP)
        * OBS_SCALE_HEIGHT
    ).reshape(env.num_envs, -1)  # [N, 180]
    h_f = (
        env.heightfield.sample_foot_heightmaps(foot_pos_w, foot_quat_w)
        .clamp(-OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP)
        * OBS_SCALE_HEIGHT
    ).reshape(env.num_envs, -1)  # [N, 100]

    return torch.cat([proprio, v_b, v_f_b, c, p_h_b, p_f_b, h_b, h_f], dim=-1).clamp(
        -OBS_CLIP, OBS_CLIP
    )


def compute_amp_frame(env, proprio: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
    """Extract 63-dim unscaled physical AMP observation s^amp_t = [g_t, v_t, omega_t, q, dq, p^h, p^f]."""
    del proprio  # AMP uses raw physical quantities matching human motion-capture datasets
    robot = env.scene["robot"]
    jids = env.action_manager.get_term("joint_control").joint_ids
    g_b = robot.data.projected_gravity_b  # [N, 3]
    omega_b = robot.data.root_link_ang_vel_b  # [N, 3]
    q = robot.data.joint_pos[:, jids]  # [N, 21]
    dq = robot.data.joint_vel[:, jids]  # [N, 21]
    v_b = privileged[:, 72:75]
    p_h_b = privileged[:, 83:89]
    p_f_b = privileged[:, 89:95]
    return torch.cat([g_b, v_b, omega_b, q, dq, p_h_b, p_f_b], dim=-1)


class RollingFrameHistory:
    """Fixed-length rolling history buffer [N, length, dim] filled on reset."""

    def __init__(self, num_envs: int, length: int, dim: int, device: torch.device | str):
        self.length = length
        self.dim = dim
        self.buffer = torch.zeros(num_envs, length, dim, device=device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor, initial_frame: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.buffer[env_ids] = initial_frame[env_ids].unsqueeze(1).expand(-1, self.length, -1)

    def push(self, frame: torch.Tensor) -> torch.Tensor:
        if self.length > 1:
            self.buffer[:, :-1] = self.buffer[:, 1:].clone()
        self.buffer[:, -1] = frame
        return self.buffer
