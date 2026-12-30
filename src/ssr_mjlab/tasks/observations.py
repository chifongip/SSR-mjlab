"""SSR Table 8 observations, privileged state (375), AMP state (63), and history buffers."""

from __future__ import annotations

import torch

from ssr_mjlab.robots.x2_ultra.config import (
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
_GRAVITY_VEC_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _gravity_vec_tensor(ref: torch.Tensor) -> torch.Tensor:
    key = (ref.device, ref.dtype)
    cached = _GRAVITY_VEC_CACHE.get(key)
    if cached is None:
        cached = torch.tensor((0.0, 0.0, -1.0), device=ref.device, dtype=ref.dtype)
        _GRAVITY_VEC_CACHE[key] = cached
    return cached


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch (torch.compile-friendly) inverse quaternion rotation (wxyz)."""
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - q[..., 0:1] * t + torch.cross(xyz, t, dim=-1)


def _quat_yaw_pure(q: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch yaw angle extraction from wxyz quaternion."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _sample_grid_xy(
    grid: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
    wx: torch.Tensor,
    wy: torch.Tensor,
) -> torch.Tensor:
    ix = torch.floor((wx - origin_x) / resolution).long().clamp(0, grid.shape[0] - 1)
    iy = torch.floor((wy - origin_y) / resolution).long().clamp(0, grid.shape[1] - 1)
    return grid[ix, iy]


def _privileged_core(
    proprio: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_subtree_com_w: torch.Tensor,
    root_cvel_w: torch.Tensor,
    foot_pos_w: torch.Tensor,
    foot_yaw: torch.Tensor,
    foot_cvel_w: torch.Tensor,
    hand_pos_w: torch.Tensor,
    contacts_f: torch.Tensor,
    hf_grid: torch.Tensor,
    base_scan_offsets: torch.Tensor,
    foot_patch_offsets: torch.Tensor,
    origin_x: float,
    origin_y: float,
    resolution: float,
) -> torch.Tensor:
    n = proprio.shape[0]
    root_lin_vel_w = root_cvel_w[:, 3:6] - torch.cross(
        root_cvel_w[:, 0:3], root_subtree_com_w - root_pos_w, dim=-1
    )
    v_b = _quat_rotate_inv(root_quat_w, root_lin_vel_w)

    foot_lin_vel_w = foot_cvel_w[..., 3:6] - torch.cross(
        foot_cvel_w[..., 0:3], root_subtree_com_w.unsqueeze(1) - foot_pos_w, dim=-1
    )
    q2 = root_quat_w.unsqueeze(1).expand(-1, 2, -1)
    v_f_b = _quat_rotate_inv(q2, foot_lin_vel_w).reshape(n, 6)
    p_h_b = _quat_rotate_inv(q2, hand_pos_w - root_pos_w.unsqueeze(1)).reshape(n, 6)
    p_f_b = _quat_rotate_inv(q2, foot_pos_w - root_pos_w.unsqueeze(1)).reshape(n, 6)

    # Base heightmap H^b_t [N, 180]
    root_yaw = _quat_yaw_pure(root_quat_w)
    cos_r = torch.cos(root_yaw)[:, None]
    sin_r = torch.sin(root_yaw)[:, None]
    bdx = base_scan_offsets[None, :, 0]
    bdy = base_scan_offsets[None, :, 1]
    bwx = root_pos_w[:, 0:1] + cos_r * bdx - sin_r * bdy
    bwy = root_pos_w[:, 1:2] + sin_r * bdx + cos_r * bdy
    z_base_ter = _sample_grid_xy(hf_grid, origin_x, origin_y, resolution, bwx, bwy)
    h_b = (
        (root_pos_w[:, 2:3] - z_base_ter - TARGET_BASE_HEIGHT).clamp(
            -OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP
        )
        * OBS_SCALE_HEIGHT
    )

    # Foot heightmaps H^f_t [N, 100]
    cos_f = torch.cos(foot_yaw)[..., None]
    sin_f = torch.sin(foot_yaw)[..., None]
    fdx = foot_patch_offsets[None, None, :, 0]
    fdy = foot_patch_offsets[None, None, :, 1]
    fwx = foot_pos_w[..., 0:1] + cos_f * fdx - sin_f * fdy
    fwy = foot_pos_w[..., 1:2] + sin_f * fdx + cos_f * fdy
    z_foot_ter = _sample_grid_xy(hf_grid, origin_x, origin_y, resolution, fwx, fwy)
    h_f = (
        (foot_pos_w[..., 2:3] - z_foot_ter).clamp(-OBS_HEIGHT_CLIP, OBS_HEIGHT_CLIP)
        * OBS_SCALE_HEIGHT
    ).reshape(n, 100)

    return torch.cat([proprio, v_b, v_f_b, contacts_f, p_h_b, p_f_b, h_b, h_f], dim=-1).clamp(
        -OBS_CLIP, OBS_CLIP
    )


def make_privileged_core_fn(*, compile_kernel: bool):
    """Build eager or torch.compiled full-batch privileged-state kernel."""
    if compile_kernel:
        return torch.compile(_privileged_core, dynamic=False)
    return _privileged_core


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


def compute_proprio_pair(
    env, *, env_ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (noisy_or_clean_proprio, clean_proprio) of shape [K, 72]."""
    robot = env.scene["robot"]
    joint_ctrl = env.action_manager.get_term("joint_control")
    jids = joint_ctrl.joint_ids

    if env_ids is None:
        root_quat_w = env.root_quat_w if hasattr(env, "root_quat_w") else robot.data.root_link_quat_w
        if hasattr(env, "_root_world_body_id"):
            ang_vel_w = env.sim.data.cvel[:, env._root_world_body_id, 0:3]
            omega_b = _quat_rotate_inv(root_quat_w, ang_vel_w) * OBS_SCALE_ANG_VEL
            g_b = _quat_rotate_inv(root_quat_w, _gravity_vec_tensor(omega_b).expand_as(omega_b))
        else:
            omega_b = robot.data.root_link_ang_vel_b * OBS_SCALE_ANG_VEL
            g_b = robot.data.projected_gravity_b
        cmd = env.ssr_commands.commands * _cmd_scale_tensor(omega_b)
        q = (robot.data.joint_pos[:, jids] - joint_ctrl.standing_pos) * OBS_SCALE_DOF_POS
        dq = robot.data.joint_vel[:, jids] * OBS_SCALE_DOF_VEL
        prev_act = joint_ctrl.clipped_actions * OBS_SCALE_PREV_ACTION
    else:
        root_quat_w = env.root_quat_w[env_ids]
        ang_vel_w = env.sim.data.cvel[env_ids, env._root_world_body_id, 0:3]
        omega_b = _quat_rotate_inv(root_quat_w, ang_vel_w) * OBS_SCALE_ANG_VEL
        g_b = _quat_rotate_inv(root_quat_w, _gravity_vec_tensor(omega_b).expand_as(omega_b))
        cmd = env.ssr_commands.commands[env_ids] * _cmd_scale_tensor(omega_b)
        q = (robot.data.joint_pos[env_ids][:, jids] - joint_ctrl.standing_pos) * OBS_SCALE_DOF_POS
        dq = robot.data.joint_vel[env_ids][:, jids] * OBS_SCALE_DOF_VEL
        prev_act = joint_ctrl.clipped_actions[env_ids] * OBS_SCALE_PREV_ACTION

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


def compute_privileged_state(
    env, proprio: torch.Tensor, *, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute exact 375-dim privileged state s_t (Table 8, canonical right-first order)."""
    hf = env.heightfield
    if env_ids is None:
        root_pos_w = env.root_pos_w
        root_quat_w = env.root_quat_w
        root_subtree_com_w = env.sim.data.subtree_com[:, env._root_world_body_id]
        root_cvel_w = env.sim.data.cvel[:, env._root_world_body_id]
        foot_pos_w = env.foot_sole_pos_w
        foot_yaw = env.foot_sole_yaw
        foot_cvel_w = env.sim.data.cvel[:, env._foot_world_body_ids, :]
        hand_pos_w = env.hand_palm_pos_w
        contacts_f = env.foot_contacts_binary.to(torch.float32)
        fn = getattr(env, "_priv_core_fn", _privileged_core)
    else:
        root_pos_w = env.root_pos_w[env_ids]
        root_quat_w = env.root_quat_w[env_ids]
        root_subtree_com_w = env.sim.data.subtree_com[env_ids, env._root_world_body_id]
        root_cvel_w = env.sim.data.cvel[env_ids, env._root_world_body_id]
        foot_pos_w = env.foot_sole_pos_w[env_ids]
        foot_yaw = env.foot_sole_yaw[env_ids]
        foot_cvel_w = env.sim.data.cvel[env_ids][:, env._foot_world_body_ids, :]
        hand_pos_w = env.hand_palm_pos_w[env_ids]
        contacts_f = env.foot_contacts_binary[env_ids].to(torch.float32)
        fn = _privileged_core

    return fn(
        proprio,
        root_pos_w,
        root_quat_w,
        root_subtree_com_w,
        root_cvel_w,
        foot_pos_w,
        foot_yaw,
        foot_cvel_w,
        hand_pos_w,
        contacts_f,
        hf.grid,
        hf.base_scan_offsets,
        hf.foot_patch_offsets,
        hf.origin_x,
        hf.origin_y,
        hf.resolution,
    )


def compute_amp_frame(
    env,
    proprio: torch.Tensor,
    privileged: torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract 63-dim unscaled physical AMP observation s^amp_t = [g_t, v_t, omega_t, q, dq, p^h, p^f]."""
    del proprio  # AMP uses raw physical quantities matching human motion-capture datasets
    robot = env.scene["robot"]
    jids = env.action_manager.get_term("joint_control").joint_ids
    if env_ids is None:
        root_quat_w = env.root_quat_w
        ang_vel_w = env.sim.data.cvel[:, env._root_world_body_id, 0:3]
        omega_b = _quat_rotate_inv(root_quat_w, ang_vel_w)
        g_b = _quat_rotate_inv(root_quat_w, _gravity_vec_tensor(omega_b).expand_as(omega_b))
        q = robot.data.joint_pos[:, jids]
        dq = robot.data.joint_vel[:, jids]
    else:
        root_quat_w = env.root_quat_w[env_ids]
        ang_vel_w = env.sim.data.cvel[env_ids, env._root_world_body_id, 0:3]
        omega_b = _quat_rotate_inv(root_quat_w, ang_vel_w)
        g_b = _quat_rotate_inv(root_quat_w, _gravity_vec_tensor(omega_b).expand_as(omega_b))
        q = robot.data.joint_pos[env_ids][:, jids]
        dq = robot.data.joint_vel[env_ids][:, jids]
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
