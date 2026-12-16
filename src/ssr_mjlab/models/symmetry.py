"""C2 sagittal mirror operators and symmetry-structured tensor transforms (Appendix B.1, Tables 12 & 13)."""

from __future__ import annotations

import torch

from ssr_mjlab.terrains.config import BASE_SCAN_SHAPE, FOOT_PATCH_SHAPE

# Polar / axial sign vectors (Table 12 & Appendix B.1)
_S_LEG = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
_S_ARM = (1.0, -1.0, -1.0, 1.0)
_S_Y = (1.0, -1.0, 1.0)  # linear velocity, projected gravity, position vectors
_S_W = (-1.0, 1.0, -1.0)  # angular velocity
_S_U = (1.0, -1.0, -1.0)  # velocity command [vx, vy, wz]

_SIGN_TENSOR_CACHE: dict[tuple[tuple[float, ...], torch.device, torch.dtype], torch.Tensor] = {}


def _sign_tensor(ref: torch.Tensor, values: tuple[float, ...]) -> torch.Tensor:
    """Return a cached constant sign tensor matching `ref`'s device and dtype."""
    key = (values, ref.device, ref.dtype)
    cached = _SIGN_TENSOR_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(values, device=ref.device, dtype=ref.dtype)
        _SIGN_TENSOR_CACHE[key] = cached
    return cached


def mirror_channels(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Apply primitive channel-group swap M_c([X_L, X_R]) = [X_R, X_L] along `dim`."""
    d = x.shape[dim]
    if d % 2 != 0:
        raise ValueError(f"mirror_channels expects even feature dim along axis {dim}, got {d}")
    half = d // 2
    left, right = torch.split(x, half, dim=dim)
    return torch.cat([right, left], dim=dim)


def symmetric_concat(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Concatenate paired-channel tensors preserving M_c(u (+) v) = (M_c u) (+) (M_c v)."""
    if u.shape[-1] % 2 != 0 or v.shape[-1] % 2 != 0:
        raise ValueError(
            f"symmetric_concat expects even last dims, got {u.shape[-1]} and {v.shape[-1]}"
        )
    hu = u.shape[-1] // 2
    hv = v.shape[-1] // 2
    return torch.cat([u[..., :hu], v[..., :hv], u[..., hu:], v[..., hv:]], dim=-1)


def mirror_joint_block(x: torch.Tensor) -> torch.Tensor:
    """Apply F(x) to canonical 21-DoF joint vector [leg_R(6), leg_L(6), waist(1), arm_R(4), arm_L(4)]."""
    s_leg = _sign_tensor(x, _S_LEG)
    s_arm = _sign_tensor(x, _S_ARM)
    leg_r = x[..., 0:6]
    leg_l = x[..., 6:12]
    waist = x[..., 12:13]
    arm_r = x[..., 13:17]
    arm_l = x[..., 17:21]
    return torch.cat(
        [
            leg_l * s_leg,
            leg_r * s_leg,
            -waist,
            arm_l * s_arm,
            arm_r * s_arm,
        ],
        dim=-1,
    )


def mirror_action(a: torch.Tensor) -> torch.Tensor:
    """M_a(a_t) = F(a_t)."""
    return mirror_joint_block(a)


def mirror_velocity(v: torch.Tensor) -> torch.Tensor:
    """M_v(v) = v * [1, -1, 1]."""
    return v * _sign_tensor(v, _S_Y)


def mirror_proprio(o_p: torch.Tensor) -> torch.Tensor:
    """M_p(o^p_t) for single-frame [..., 72] or history [..., h, 72] proprioception."""
    s_w = _sign_tensor(o_p, _S_W)
    s_y = _sign_tensor(o_p, _S_Y)
    s_u = _sign_tensor(o_p, _S_U)
    omega = o_p[..., 0:3] * s_w
    g = o_p[..., 3:6] * s_y
    u = o_p[..., 6:9] * s_u
    q = mirror_joint_block(o_p[..., 9:30])
    dq = mirror_joint_block(o_p[..., 30:51])
    a_prev = mirror_joint_block(o_p[..., 51:72])
    return torch.cat([omega, g, u, q, dq, a_prev], dim=-1)


def reorganize_proprio_history(o_p_hist: torch.Tensor) -> torch.Tensor:
    """Fixed operator T(o^p_{t-h+1:t}) -> [o_bar_L, o_bar_R] of shape [B, 84*h] (Table 13).

    Guarantees T(M_p(o_p_hist)) == M_c(T(o_p_hist)) identically for any history length h.
    """
    b, h, d = o_p_hist.shape
    if d != 72:
        raise ValueError(f"Expected 72-dim proprioception, got {d}")

    s_w = _sign_tensor(o_p_hist, _S_W)
    s_y = _sign_tensor(o_p_hist, _S_Y)
    s_u = _sign_tensor(o_p_hist, _S_U)
    s_leg = _sign_tensor(o_p_hist, _S_LEG)
    s_arm = _sign_tensor(o_p_hist, _S_ARM)

    omega = o_p_hist[..., 0:3]
    g = o_p_hist[..., 3:6]
    u = o_p_hist[..., 6:9]

    def _split_joint(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        left = torch.cat([x[..., 6:12], x[..., 17:21], x[..., 12:13]], dim=-1)  # 11
        right = torch.cat(
            [x[..., 0:6] * s_leg, x[..., 13:17] * s_arm, -x[..., 12:13]], dim=-1
        )  # 11
        return left, right

    q_l, q_r = _split_joint(o_p_hist[..., 9:30])
    dq_l, dq_r = _split_joint(o_p_hist[..., 30:51])
    a_l, a_r = _split_joint(o_p_hist[..., 51:72])

    left_frames = torch.cat([omega, g, u, q_l, dq_l, a_l], dim=-1)  # [B, h, 42]
    right_frames = torch.cat(
        [omega * s_w, g * s_y, u * s_u, q_r, dq_r, a_r], dim=-1
    )  # [B, h, 42]

    return torch.cat(
        [left_frames.flatten(start_dim=1), right_frames.flatten(start_dim=1)], dim=-1
    )


def mirror_image_2d(img: torch.Tensor) -> torch.Tensor:
    """Horizontal reflection M_2D along width dimension."""
    return torch.flip(img, dims=[-1])


def mirror_latent(z: torch.Tensor) -> torch.Tensor:
    """Mirror 48-dim encoder latent z_t = [z^f(16), z^b(16), z^p(16)] per head using M_c."""
    if z.shape[-1] != 48:
        raise ValueError(f"Expected 48-dim encoder latent, got {z.shape[-1]}")
    zf = mirror_channels(z[..., 0:16])
    zb = mirror_channels(z[..., 16:32])
    zp = mirror_channels(z[..., 32:48])
    return torch.cat([zf, zb, zp], dim=-1)


def mirror_actor_obs(o_a: torch.Tensor) -> torch.Tensor:
    """M_o on actor observation o^a_t = [o^p_t(72), v_hat_t(3), z_hat_t(48)] (Table 12)."""
    o_p = mirror_proprio(o_a[..., 0:72])
    v_hat = mirror_velocity(o_a[..., 72:75])
    z_hat = mirror_latent(o_a[..., 75:123])
    return torch.cat([o_p, v_hat, z_hat], dim=-1)


def _mirror_lr_3d_pair(x: torch.Tensor) -> torch.Tensor:
    """Swap [right(3), left(3)] and flip lateral y sign."""
    s_y = _sign_tensor(x, _S_Y)
    r = x[..., 0:3]
    l = x[..., 3:6]
    return torch.cat([l * s_y, r * s_y], dim=-1)


def mirror_privileged_state(s: torch.Tensor) -> torch.Tensor:
    """M_s on privileged state s_t of shape [..., 375] (Table 12)."""
    if s.shape[-1] != 375:
        raise ValueError(f"Expected 375-dim privileged state, got {s.shape[-1]}")
    o_p = mirror_proprio(s[..., 0:72])
    v = mirror_velocity(s[..., 72:75])
    v_f = _mirror_lr_3d_pair(s[..., 75:81])
    c = torch.cat([s[..., 82:83], s[..., 81:82]], dim=-1)  # swap right/left contacts
    p_h = _mirror_lr_3d_pair(s[..., 83:89])
    p_f = _mirror_lr_3d_pair(s[..., 89:95])

    lead = s.shape[:-1]
    hb = s[..., 95:275].reshape(*lead, *BASE_SCAN_SHAPE)
    hb_m = mirror_image_2d(hb).reshape(*lead, -1)

    hf = s[..., 275:375].reshape(*lead, 2, *FOOT_PATCH_SHAPE)
    # Swap right (0) <-> left (1) foot heightmaps AND flip each along Y
    hf_m = torch.stack(
        [mirror_image_2d(hf[..., 1, :, :]), mirror_image_2d(hf[..., 0, :, :])], dim=-3
    ).reshape(*lead, -1)
    return torch.cat([o_p, v, v_f, c, p_h, p_f, hb_m, hf_m], dim=-1)


def mirror_amp_frame(f: torch.Tensor) -> torch.Tensor:
    """Mirror 63-dim single AMP frame [g(3), v(3), omega(3), q(21), dq(21), p^h(6), p^f(6)]."""
    s_y = _sign_tensor(f, _S_Y)
    s_w = _sign_tensor(f, _S_W)
    return torch.cat(
        [
            f[..., 0:3] * s_y,
            f[..., 3:6] * s_y,
            f[..., 6:9] * s_w,
            mirror_joint_block(f[..., 9:30]),
            mirror_joint_block(f[..., 30:51]),
            _mirror_lr_3d_pair(f[..., 51:57]),
            _mirror_lr_3d_pair(f[..., 57:63]),
        ],
        dim=-1,
    )


def mirror_amp_history(psi: torch.Tensor) -> torch.Tensor:
    """Mirror 5-frame 315-dim AMP state history."""
    lead = psi.shape[:-1]
    frames = psi.reshape(*lead, 5, 63)
    return mirror_amp_frame(frames).reshape(*lead, 315)


def mirror_foothold_targets(targets: torch.Tensor) -> torch.Tensor:
    """Mirror base-frame 2D foothold targets [..., 2 (R, L), 2 (x, y)]: swap R<->L and flip y."""
    s_xy = _sign_tensor(targets, (1.0, -1.0))
    r = targets[..., 0, :] * s_xy
    l = targets[..., 1, :] * s_xy
    return torch.stack([l, r], dim=-2)


def mirror_foothold_valid(valid: torch.Tensor) -> torch.Tensor:
    """Swap [right, left] validity flags for C2 sagittal reflection."""
    return torch.stack([valid[..., 1], valid[..., 0]], dim=-1)
