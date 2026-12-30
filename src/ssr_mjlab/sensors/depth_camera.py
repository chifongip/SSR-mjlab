"""Waist-mounted depth camera with Warp self-occlusion, Table 10 DR, and normalization."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import trimesh
import warp as wp
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from scipy.spatial.transform import Rotation

from ssr_mjlab.robots.x2_ultra.config import WAIST_CAMERA_MOUNT
from ssr_mjlab.robots.x2_ultra.model import get_occluder_mesh_manifest
from ssr_mjlab.sensors.warp_kernels import (
    prepare_and_cull_depth_links_kernel,
    ssr_depth_self_occlusion_kernel,
)
from ssr_mjlab.terrains.generators import build_terrain_trimesh


@dataclass
class SsrDepthCameraCfg:
    """Configuration matching SSR Algorithm 1 and Appendix D D435i setup."""

    parent_body: str = str(WAIST_CAMERA_MOUNT["parent_body"])
    pos: tuple[float, float, float] = tuple(WAIST_CAMERA_MOUNT["pos"])  # type: ignore[arg-type]
    pitch_down_deg: float = float(WAIST_CAMERA_MOUNT["pitch_down_deg"])  # type: ignore[arg-type]
    nominal_hfov_deg: float = float(WAIST_CAMERA_MOUNT["nominal_hfov_deg"])  # type: ignore[arg-type]
    nominal_vfov_deg: float = float(WAIST_CAMERA_MOUNT["nominal_vfov_deg"])  # type: ignore[arg-type]
    width: int = int(WAIST_CAMERA_MOUNT["width"])  # type: ignore[arg-type]
    height: int = int(WAIST_CAMERA_MOUNT["height"])  # type: ignore[arg-type]
    depth_min_m: float = float(WAIST_CAMERA_MOUNT["depth_min_m"])  # type: ignore[arg-type]
    depth_max_m: float = float(WAIST_CAMERA_MOUNT["depth_max_m"])  # type: ignore[arg-type]
    enable_randomization: bool = True
    pos_noise_m: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["pos_noise_m"])  # type: ignore[arg-type]
    rot_noise_deg: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["rot_noise_deg"])  # type: ignore[arg-type]
    hfov_noise_deg: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["hfov_noise_deg"])  # type: ignore[arg-type]
    vfov_noise_deg: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["vfov_noise_deg"])  # type: ignore[arg-type]
    self_occluded_noise_std_m: float = float(
        WAIST_CAMERA_MOUNT["self_occluded_noise_std_m"]  # type: ignore[arg-type]
    )


class SsrDepthCamera:
    """GPU-parallel Warp depth renderer implementing SSR Algorithm 1."""

    def __init__(self, env, cfg: SsrDepthCameraCfg | None = None):
        self.env = env
        self.cfg = cfg or SsrDepthCameraCfg()
        self.device = torch.device(env.device)
        self.sim = env.sim
        self.robot = env.scene["robot"]
        self.num_envs = env.num_envs

        wp_dev = wp.get_device(str(self.device))
        self.wp_device = wp_dev

        # Parent mount body (waist_yaw_link): preserve entity-local id and cache global sim.data id
        mount_ids, _ = self.robot.find_bodies([self.cfg.parent_body], preserve_order=True)
        self._mount_body_id = int(mount_ids[0])
        self._world_mount_body_id = int(self.robot.indexing.body_ids[self._mount_body_id].item())

        # Static terrain SAH BVH mesh
        terrain_tm = build_terrain_trimesh(self.sim.mj_model)
        with wp.ScopedDevice(wp_dev):
            self._terrain_wp = wp.Mesh(
                points=wp.array(np.asarray(terrain_tm.vertices, dtype=np.float32), dtype=wp.vec3),
                indices=wp.array(
                    np.asarray(terrain_tm.faces, dtype=np.int32).reshape(-1), dtype=wp.int32
                ),
                bvh_constructor="sah",
            )

        # Robot link occluder meshes (each moving body gets 1 merged local-frame SAH wp.Mesh + tight centroid sphere)
        manifest = get_occluder_mesh_manifest()
        link_body_ids: list[int] = []
        link_wp_meshes: list[wp.Mesh] = []
        link_centers: list[np.ndarray] = []
        link_radii: list[float] = []
        for bname, entries in manifest.items():
            # Keep ALL links accurately so true occlusions are always evaluated whenever inside the frustum.
            bids, _ = self.robot.find_bodies([bname], preserve_order=True)
            if len(bids) == 0:
                continue
            bid = int(bids[0])
            submeshes: list[trimesh.Trimesh] = []
            for entry in entries:
                m = trimesh.load(entry["decimated_path"], force="mesh")
                verts = np.asarray(m.vertices, dtype=np.float64) * np.asarray(
                    entry["scale"], dtype=np.float64
                )
                qw, qx, qy, qz = entry["quat_wxyz"]
                lrot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                verts = verts @ lrot.T + np.asarray(entry["pos"], dtype=np.float64)
                submeshes.append(
                    trimesh.Trimesh(vertices=verts, faces=m.faces, process=False)
                )
            merged = (
                submeshes[0] if len(submeshes) == 1 else trimesh.util.concatenate(submeshes)
            )
            verts_f32 = np.asarray(merged.vertices, dtype=np.float32)
            center = 0.5 * (verts_f32.min(axis=0) + verts_f32.max(axis=0))
            radius = float(np.linalg.norm(verts_f32 - center, axis=1).max()) + 1e-3
            with wp.ScopedDevice(wp_dev):
                wm = wp.Mesh(
                    points=wp.array(verts_f32, dtype=wp.vec3),
                    indices=wp.array(
                        np.asarray(merged.faces, dtype=np.int32).reshape(-1), dtype=wp.int32
                    ),
                    bvh_constructor="sah",
                )
            link_body_ids.append(bid)
            link_wp_meshes.append(wm)
            link_centers.append(center)
            link_radii.append(radius)

        self._link_body_ids = torch.tensor(link_body_ids, dtype=torch.long, device=self.device)
        self._link_wp_meshes = link_wp_meshes  # keep references alive for Warp lifetime
        n = self.num_envs
        n_links = len(link_body_ids)
        world_link_ids_np = (
            self.robot.indexing.body_ids[self._link_body_ids]
            .detach()
            .cpu()
            .numpy()
            .astype(np.int32)
        )
        centers_np = np.asarray(link_centers, dtype=np.float32).reshape(-1, 3)
        with wp.ScopedDevice(wp_dev):
            self._link_mesh_ids_wp = wp.array(
                [m.id for m in link_wp_meshes], dtype=wp.uint64
            )
            self._world_link_body_ids_wp = wp.array(world_link_ids_np, dtype=wp.int32)
            self._link_centers_wp = wp.array(centers_np, dtype=wp.vec3)
            self._link_radii_wp = wp.array(link_radii, dtype=wp.float32)

            # Preallocated Warp scratch buffers populated by prepare_and_cull_depth_links_kernel
            self._cam_pos_wp = wp.empty(n, dtype=wp.vec3)
            self._cam_quat_wp = wp.empty(n, dtype=wp.quat)
            self._link_pos_wp = wp.empty((n, n_links), dtype=wp.vec3)
            self._link_quat_wp = wp.empty((n, n_links), dtype=wp.quat)
            self._sphere_pos_wp = wp.empty((n, n_links), dtype=wp.vec3)
            self._active_links_wp = wp.empty((n, n_links), dtype=wp.int32)
            self._active_counts_wp = wp.empty(n, dtype=wp.int32)

        # Preallocate GPU I/O tensors (shared zero-copy with Warp)
        h, w = self.cfg.height, self.cfg.width
        self._cfg_pos_t = torch.tensor(
            self.cfg.pos, dtype=torch.float32, device=self.device
        )
        self._local_pos = torch.zeros(n, 3, dtype=torch.float32, device=self.device)
        self._local_quat_wxyz = torch.zeros(n, 4, dtype=torch.float32, device=self.device)
        self._tan_x = torch.zeros(n, dtype=torch.float32, device=self.device)
        self._tan_y = torch.zeros(n, dtype=torch.float32, device=self.device)

        self._depth_m = torch.zeros(n, h, w, dtype=torch.float32, device=self.device)
        self._occ_mask = torch.zeros(n, h, w, dtype=torch.uint8, device=self.device)
        self._norm_depth = torch.zeros(n, 1, h, w, dtype=torch.float32, device=self.device)

        self.reset(torch.arange(n, device=self.device))

    @property
    def last_depth_m(self) -> torch.Tensor:
        return self._depth_m

    @property
    def last_occlusion_mask(self) -> torch.Tensor:
        return self._occ_mask

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        base_pos = self._cfg_pos_t.unsqueeze(0).expand(k, 3)
        pitch_rad = math.radians(self.cfg.pitch_down_deg)
        roll = torch.zeros(k, device=self.device)
        pitch = torch.full((k,), pitch_rad, device=self.device)
        yaw = torch.zeros(k, device=self.device)
        hfov = torch.full((k,), self.cfg.nominal_hfov_deg, device=self.device)
        vfov = torch.full((k,), self.cfg.nominal_vfov_deg, device=self.device)

        if self.cfg.enable_randomization:
            plo, phi = self.cfg.pos_noise_m
            base_pos = base_pos + torch.empty(k, 3, device=self.device).uniform_(plo, phi)
            rlo, rhi = (math.radians(v) for v in self.cfg.rot_noise_deg)
            roll = roll + torch.empty(k, device=self.device).uniform_(rlo, rhi)
            pitch = pitch + torch.empty(k, device=self.device).uniform_(rlo, rhi)
            yaw = yaw + torch.empty(k, device=self.device).uniform_(rlo, rhi)
            hfov = hfov + torch.empty(k, device=self.device).uniform_(*self.cfg.hfov_noise_deg)
            vfov = vfov + torch.empty(k, device=self.device).uniform_(*self.cfg.vfov_noise_deg)

        self._local_pos[env_ids] = base_pos
        self._local_quat_wxyz[env_ids] = quat_from_euler_xyz(roll, pitch, yaw)
        self._tan_x[env_ids] = torch.tan(0.5 * torch.deg2rad(hfov))
        self._tan_y[env_ids] = torch.tan(0.5 * torch.deg2rad(vfov))

    def render(
        self, *, add_self_occlusion_noise: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute Algorithm 1 on GPU and return (norm_depth [N,1,H,W], occ_mask [N,1,H,W])."""
        with wp.ScopedDevice(self.wp_device):
            stream = (
                wp.stream_from_torch(torch.cuda.current_stream(self.device))
                if self.device.type == "cuda"
                else None
            )
            wp.launch(
                prepare_and_cull_depth_links_kernel,
                dim=self.num_envs,
                inputs=[
                    wp.from_torch(self.sim.data.xpos, dtype=wp.vec3),
                    wp.from_torch(self.sim.data.xquat, dtype=wp.vec4),
                    self._world_mount_body_id,
                    self._world_link_body_ids_wp,
                    self._link_centers_wp,
                    self._link_radii_wp,
                    wp.from_torch(self._local_pos, dtype=wp.vec3),
                    wp.from_torch(self._local_quat_wxyz, dtype=wp.vec4),
                    wp.from_torch(self._tan_x, dtype=wp.float32),
                    wp.from_torch(self._tan_y, dtype=wp.float32),
                ],
                outputs=[
                    self._cam_pos_wp,
                    self._cam_quat_wp,
                    self._link_pos_wp,
                    self._link_quat_wp,
                    self._sphere_pos_wp,
                    self._active_links_wp,
                    self._active_counts_wp,
                ],
                device=self.wp_device,
                stream=stream,
            )
            wp.launch(
                ssr_depth_self_occlusion_kernel,
                dim=(self.num_envs, self.cfg.height, self.cfg.width),
                inputs=[
                    self._terrain_wp.id,
                    self._link_mesh_ids_wp,
                    self._link_pos_wp,
                    self._link_quat_wp,
                    self._sphere_pos_wp,
                    self._link_radii_wp,
                    self._active_links_wp,
                    self._active_counts_wp,
                    self._cam_pos_wp,
                    self._cam_quat_wp,
                    wp.from_torch(self._tan_x, dtype=wp.float32),
                    wp.from_torch(self._tan_y, dtype=wp.float32),
                    float(self.cfg.depth_min_m),
                    float(self.cfg.depth_max_m),
                ],
                outputs=[
                    wp.from_torch(self._depth_m),
                    wp.from_torch(self._occ_mask),
                ],
                device=self.wp_device,
                stream=stream,
            )

        use_noise = (
            self.cfg.enable_randomization
            if add_self_occlusion_noise is None
            else add_self_occlusion_noise
        )
        if use_noise and self.cfg.self_occluded_noise_std_m > 0.0:
            occ_f = (self._occ_mask > 0).to(self._depth_m.dtype)
            self._depth_m.addcmul_(
                torch.randn_like(self._depth_m),
                occ_f,
                value=self.cfg.self_occluded_noise_std_m,
            )
            self._depth_m.clamp_(self.cfg.depth_min_m, self.cfg.depth_max_m)

        denom = max(self.cfg.depth_max_m - self.cfg.depth_min_m, 1e-6)
        self._norm_depth[:, 0] = (self._depth_m - self.cfg.depth_min_m) / denom
        return self._norm_depth, self._occ_mask.unsqueeze(1)
