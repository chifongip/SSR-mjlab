"""NVIDIA Warp kernels implementing SSR Algorithm 1 (depth rendering with self-occlusion)."""

from __future__ import annotations

import warp as wp

NO_HIT_RAY_VAL = wp.constant(1000.0)


@wp.kernel(enable_backward=False)
def prepare_and_cull_depth_links_kernel(
    body_xpos: wp.array2d(dtype=wp.vec3),
    body_xquat_wxyz: wp.array2d(dtype=wp.vec4),  # MuJoCo [w, x, y, z]
    mount_body_id: int,
    link_body_ids: wp.array(dtype=wp.int32),
    link_centers: wp.array(dtype=wp.vec3),
    link_radii: wp.array(dtype=float),
    local_pos: wp.array(dtype=wp.vec3),
    local_quat_wxyz: wp.array(dtype=wp.vec4),  # [w, x, y, z]
    tan_x: wp.array(dtype=float),
    tan_y: wp.array(dtype=float),
    cam_pos_out: wp.array(dtype=wp.vec3),
    cam_quat_xyzw_out: wp.array(dtype=wp.quat),
    link_pos_out: wp.array2d(dtype=wp.vec3),
    link_quat_xyzw_out: wp.array2d(dtype=wp.quat),
    sphere_pos_out: wp.array2d(dtype=wp.vec3),
    active_links_out: wp.array2d(dtype=wp.int32),
    active_counts_out: wp.array(dtype=wp.int32),
):
    """Compute world camera/link poses and conservatively cull links outside the 5-plane frustum."""
    env_id = wp.tid()
    m_pos = body_xpos[env_id, mount_body_id]
    mq_raw = body_xquat_wxyz[env_id, mount_body_id]
    q_mount = wp.quat(mq_raw[1], mq_raw[2], mq_raw[3], mq_raw[0])
    lq_raw = local_quat_wxyz[env_id]
    q_local = wp.quat(lq_raw[1], lq_raw[2], lq_raw[3], lq_raw[0])

    c_pos = m_pos + wp.quat_rotate(q_mount, local_pos[env_id])
    q_cam = q_mount * q_local
    cam_pos_out[env_id] = c_pos
    cam_quat_xyzw_out[env_id] = q_cam

    tx = tan_x[env_id]
    ty = tan_y[env_id]
    sec_x = wp.sqrt(1.0 + tx * tx)
    sec_y = wp.sqrt(1.0 + ty * ty)

    n_links = link_body_ids.shape[0]
    cnt = wp.int32(0)
    for j in range(n_links):
        bid = link_body_ids[j]
        l_pos = body_xpos[env_id, bid]
        bq_raw = body_xquat_wxyz[env_id, bid]
        q_link = wp.quat(bq_raw[1], bq_raw[2], bq_raw[3], bq_raw[0])
        s_pos = l_pos + wp.quat_rotate(q_link, link_centers[j])

        link_pos_out[env_id, j] = l_pos
        link_quat_xyzw_out[env_id, j] = q_link
        sphere_pos_out[env_id, j] = s_pos

        # Conservative 5-plane frustum-sphere test (near + 4 side planes; omits far plane so occ_mask is d_max-invariant)
        p_cam = wp.quat_rotate_inv(q_cam, s_pos - c_pos)
        r = link_radii[j]
        px = p_cam[0]
        if px + r >= 0.0:
            px_pos = wp.max(px, 0.0)
            if (
                wp.abs(p_cam[1]) <= px_pos * tx + r * sec_x
                and wp.abs(p_cam[2]) <= px_pos * ty + r * sec_y
            ):
                active_links_out[env_id, cnt] = wp.int32(j)
                cnt += wp.int32(1)
    active_counts_out[env_id] = cnt


@wp.kernel(enable_backward=False)
def ssr_depth_self_occlusion_kernel(
    terrain_id: wp.uint64,
    link_mesh_ids: wp.array(dtype=wp.uint64),
    link_poss: wp.array(dtype=wp.vec3, ndim=2),
    link_quats: wp.array(dtype=wp.quat, ndim=2),  # xyzw in Warp
    link_sphere_poss: wp.array(dtype=wp.vec3, ndim=2),
    link_radii: wp.array(dtype=float),
    active_links: wp.array(dtype=wp.int32, ndim=2),
    active_counts: wp.array(dtype=wp.int32),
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

    # Stage 2: Ray-cast against frustum-active robot links in their local frames (Algorithm 1 Lines 7-13)
    t_occ = float(NO_HIT_RAY_VAL)
    n_act = active_counts[env_id]
    for k in range(n_act):
        j = active_links[env_id, k]
        s_off = ro - link_sphere_poss[env_id, j]
        r = link_radii[j]
        # Tight centroid bounding-sphere line & segment rejection before quaternion inverse rotation + BVH query
        if wp.length_sq(wp.cross(s_off, rd)) > r * r:
            continue
        if wp.length(s_off) > r + t_ter:
            continue
        q_link = link_quats[env_id, j]
        ro_l = wp.quat_rotate_inv(q_link, ro - link_poss[env_id, j])
        rd_l = wp.quat_rotate_inv(q_link, rd)

        t_l = float(0.0)
        if wp.mesh_query_ray(
            link_mesh_ids[j], ro_l, rd_l, t_ter, t_l, u, v, sign, n, f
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
