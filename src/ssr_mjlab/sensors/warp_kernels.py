"""NVIDIA Warp kernels implementing SSR Algorithm 1 (depth rendering with self-occlusion)."""

from __future__ import annotations

import warp as wp

NO_HIT_RAY_VAL = wp.constant(1000.0)


@wp.kernel(enable_backward=False)
def ssr_depth_self_occlusion_kernel(
    terrain_id: wp.uint64,
    link_mesh_ids: wp.array(dtype=wp.uint64),
    link_poss: wp.array(dtype=wp.vec3, ndim=2),
    link_quats: wp.array(dtype=wp.quat, ndim=2),  # xyzw in Warp
    link_radii: wp.array(dtype=float),
    cam_poss: wp.array(dtype=wp.vec3),
    cam_quats: wp.array(dtype=wp.quat),  # xyzw in Warp
    tan_x: wp.array(dtype=float),
    tan_y: wp.array(dtype=float),
    d_min: float,
    d_max: float,
    depth_out: wp.array(dtype=wp.float32, ndim=3),  # [N_env, H, W] meters (clamped)
    occ_mask_out: wp.array(dtype=wp.uint8, ndim=3),  # [N_env, H, W] 1 iff self-occluded
):
    """Exact SSR Algorithm 1: transform rays into static terrain & local link BVHs."""
    env_id, h, w = wp.tid()
    H = depth_out.shape[1]
    W = depth_out.shape[2]

    # Optical forward is +X, image left-to-right maps +Y -> -Y, top-to-bottom maps +Z -> -Z.
    tx = (1.0 - 2.0 * (float(w) + 0.5) / float(W)) * tan_x[env_id]
    tz = (1.0 - 2.0 * (float(h) + 0.5) / float(H)) * tan_y[env_id]

    ro = cam_poss[env_id]
    local_dir = wp.vec3(1.0, tx, tz)
    rd = wp.normalize(wp.quat_rotate(cam_quats[env_id], local_dir))

    # Stage 1: Ray-cast against static merged terrain mesh BVH
    t_ter = float(NO_HIT_RAY_VAL)
    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    n = wp.vec3()
    f = int(0)
    max_ter_t = float(NO_HIT_RAY_VAL)
    if wp.mesh_query_ray(terrain_id, ro, rd, max_ter_t, t, u, v, sign, n, f):
        if t >= 0.0:
            t_ter = t

    # Stage 2: Ray-cast against each robot link in its local frame (Algorithm 1 Lines 7-13)
    t_occ = float(NO_HIT_RAY_VAL)
    n_links = link_radii.shape[0]
    for j in range(n_links):
        offset = ro - link_poss[env_id, j]
        r = link_radii[j]
        # Bounding-sphere line rejection before quaternion inverse rotation + BVH query
        if wp.length_sq(wp.cross(offset, rd)) > r * r:
            continue
        if wp.length(offset) > r + t_ter:
            continue
        q_link = link_quats[env_id, j]
        ro_l = wp.quat_rotate_inv(q_link, offset)
        rd_l = wp.quat_rotate_inv(q_link, rd)

        t_l = float(0.0)
        if wp.mesh_query_ray(
            link_mesh_ids[j], ro_l, rd_l, max_ter_t, t_l, u, v, sign, n, f
        ):
            if t_l >= 0.0 and t_l < t_occ:
                t_occ = t_l
                if t_occ <= d_min:
                    break

    # Algorithm 1 Lines 14-15: convert ray hit distance to camera z-depth and clamp
    c = 1.0 / wp.sqrt(1.0 + tx * tx + tz * tz)
    is_occ = wp.uint8(0)
    best_t = t_ter
    if t_occ < t_ter:
        best_t = t_occ
        is_occ = wp.uint8(1)

    z_depth = wp.clamp(c * best_t, d_min, d_max)
    depth_out[env_id, h, w] = z_depth
    occ_mask_out[env_id, h, w] = is_occ
