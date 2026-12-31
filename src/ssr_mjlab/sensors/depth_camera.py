"""Depth camera with Warp self-occlusion, Table 10 / per-axis DR, delay queue, and normalization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias

import numpy as np
import torch
import trimesh
import warp as wp
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from scipy.spatial.transform import Rotation

from ssr_mjlab.robots.x2_ultra.config import (
    DEFAULT_CAMERA_PRESET,
    WAIST_CAMERA_MOUNT,
    get_camera_mount,
)
from ssr_mjlab.robots.x2_ultra.model import get_occluder_mesh_manifest
from ssr_mjlab.sensors.warp_kernels import (
    prepare_and_cull_depth_links_kernel,
    ssr_depth_self_occlusion_kernel,
)
from ssr_mjlab.terrains.generators import build_terrain_trimesh

AxisNoiseSpec: TypeAlias = (
    tuple[float, float]
    | tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
)


def _normalize_axis_bounds(
    spec: AxisNoiseSpec, name: str
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Normalize either isotropic ``(lo, hi)`` or per-axis ``((x0, x1), (y0, y1), (z0, z1))``."""
    if (
        len(spec) == 2
        and isinstance(spec[0], (int, float))
        and isinstance(spec[1], (int, float))
    ):
        pair = (float(spec[0]), float(spec[1]))
        if pair[0] > pair[1]:
            raise ValueError(f"{name} lower bound {pair[0]} exceeds upper bound {pair[1]}")
        return (pair, pair, pair)
    if len(spec) == 3 and all(
        isinstance(axis, (tuple, list)) and len(axis) == 2 for axis in spec
    ):
        out = tuple((float(axis[0]), float(axis[1])) for axis in spec)  # type: ignore[index]
        for idx, (lo, hi) in enumerate(out):
            if lo > hi:
                raise ValueError(f"{name}[{idx}] lower bound {lo} exceeds upper bound {hi}")
        return out  # type: ignore[return-value]
    raise ValueError(
        f"Invalid {name}={spec!r}; expected (lo, hi) or 3 per-axis (lo, hi) pairs"
    )


@dataclass
class SsrDepthCameraCfg:
    """Configuration matching SSR Algorithm 1 and waist D435i / head Gemini 335 mounts."""

    preset: str = DEFAULT_CAMERA_PRESET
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
    pos_noise_m: AxisNoiseSpec = tuple(WAIST_CAMERA_MOUNT["pos_noise_m"])  # type: ignore[arg-type]
    rot_noise_deg: AxisNoiseSpec = tuple(WAIST_CAMERA_MOUNT["rot_noise_deg"])  # type: ignore[arg-type]
    hfov_noise_deg: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["hfov_noise_deg"])  # type: ignore[arg-type]
    vfov_noise_deg: tuple[float, float] = tuple(WAIST_CAMERA_MOUNT["vfov_noise_deg"])  # type: ignore[arg-type]
    delay_steps_range: tuple[int, int] = tuple(WAIST_CAMERA_MOUNT["delay_steps_range"])  # type: ignore[arg-type]
    self_occluded_noise_std_m: float = float(
        WAIST_CAMERA_MOUNT["self_occluded_noise_std_m"]  # type: ignore[arg-type]
    )
    exclude_occluder_bodies: tuple[str, ...] = tuple(
        WAIST_CAMERA_MOUNT["exclude_occluder_bodies"]  # type: ignore[arg-type]
    )

    @classmethod
    def from_preset(
        cls,
        preset: str = DEFAULT_CAMERA_PRESET,
        *,
        enable_randomization: bool = True,
    ) -> SsrDepthCameraCfg:
        """Build camera config from a canonical camera mount preset ('waist' or 'head')."""
        mount = get_camera_mount(preset)
        return cls(
            preset=str(mount["preset"]),
            parent_body=str(mount["parent_body"]),
            pos=tuple(mount["pos"]),  # type: ignore[arg-type]
            pitch_down_deg=float(mount["pitch_down_deg"]),  # type: ignore[arg-type]
            nominal_hfov_deg=float(mount["nominal_hfov_deg"]),  # type: ignore[arg-type]
            nominal_vfov_deg=float(mount["nominal_vfov_deg"]),  # type: ignore[arg-type]
            width=int(mount["width"]),  # type: ignore[arg-type]
            height=int(mount["height"]),  # type: ignore[arg-type]
            depth_min_m=float(mount["depth_min_m"]),  # type: ignore[arg-type]
            depth_max_m=float(mount["depth_max_m"]),  # type: ignore[arg-type]
            enable_randomization=enable_randomization,
            pos_noise_m=mount["pos_noise_m"],  # type: ignore[arg-type]
            rot_noise_deg=mount["rot_noise_deg"],  # type: ignore[arg-type]
            hfov_noise_deg=tuple(mount["hfov_noise_deg"]),  # type: ignore[arg-type]
            vfov_noise_deg=tuple(mount["vfov_noise_deg"]),  # type: ignore[arg-type]
            delay_steps_range=tuple(mount["delay_steps_range"]),  # type: ignore[arg-type]
            self_occluded_noise_std_m=float(mount["self_occluded_noise_std_m"]),  # type: ignore[arg-type]
            exclude_occluder_bodies=tuple(mount["exclude_occluder_bodies"]),  # type: ignore[arg-type]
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

        self._pos_bounds = _normalize_axis_bounds(self.cfg.pos_noise_m, "pos_noise_m")
        self._rot_bounds_rad = tuple(
            (math.radians(lo), math.radians(hi))
            for lo, hi in _normalize_axis_bounds(self.cfg.rot_noise_deg, "rot_noise_deg")
        )
        d_lo, d_hi = int(self.cfg.delay_steps_range[0]), int(self.cfg.delay_steps_range[1])
        if d_lo < 0 or d_hi < d_lo:
            raise ValueError(f"Invalid delay_steps_range={self.cfg.delay_steps_range!r}")
        self._delay_lo = d_lo
        self._max_delay = d_hi

        wp_dev = wp.get_device(str(self.device))
        self.wp_device = wp_dev

        # Parent mount body (waist_yaw_link for waist preset, head_pitch_link for head preset):
        # preserve entity-local id and cache global sim.data id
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

        # Robot link occluder meshes (each non-excluded moving body gets 1 merged local-frame SAH wp.Mesh + tight centroid sphere)
        excluded_bodies = set(self.cfg.exclude_occluder_bodies)
        manifest = get_occluder_mesh_manifest()
        link_body_ids: list[int] = []
        link_wp_meshes: list[wp.Mesh] = []
        link_centers: list[np.ndarray] = []
        link_radii: list[float] = []
        for bname, entries in manifest.items():
            if bname in excluded_bodies:
                continue
            # Keep all non-excluded links accurately so true occlusions are always evaluated whenever inside the frustum.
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

        self._env_arange = torch.arange(n, device=self.device, dtype=torch.long)
        self._delay_steps = torch.full(
            (n,), self._delay_lo, dtype=torch.long, device=self.device
        )
        self._needs_queue_fill = torch.ones(n, dtype=torch.bool, device=self.device)
        if self._max_delay > 0:
            self._depth_queue: torch.Tensor | None = torch.zeros(
                n, self._max_delay + 1, 1, h, w, dtype=torch.float32, device=self.device
            )
            self._delayed_norm_depth = torch.zeros(
                n, 1, h, w, dtype=torch.float32, device=self.device
            )
        else:
            self._depth_queue = None
            self._delayed_norm_depth = self._norm_depth

        self.reset(self._env_arange)

    @property
    def last_depth_m(self) -> torch.Tensor:
        return self._depth_m

    @property
    def last_occlusion_mask(self) -> torch.Tensor:
        return self._occ_mask

    @property
    def last_instant_norm_depth(self) -> torch.Tensor:
        return self._norm_depth

    @property
    def delay_steps(self) -> torch.Tensor:
        return self._delay_steps

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        base_pos = self._cfg_pos_t.unsqueeze(0).expand(k, 3).clone()
        pitch_rad = math.radians(self.cfg.pitch_down_deg)
        roll = torch.zeros(k, device=self.device)
        pitch = torch.full((k,), pitch_rad, device=self.device)
        yaw = torch.zeros(k, device=self.device)
        hfov = torch.full((k,), self.cfg.nominal_hfov_deg, device=self.device)
        vfov = torch.full((k,), self.cfg.nominal_vfov_deg, device=self.device)

        if self.cfg.enable_randomization:
            for axis, (plo, phi) in enumerate(self._pos_bounds):
                if phi > plo:
                    base_pos[:, axis] += torch.empty(k, device=self.device).uniform_(plo, phi)
            (rlo, rhi), (p_lo, p_hi), (ylo, yhi) = self._rot_bounds_rad
            if rhi > rlo:
                roll = roll + torch.empty(k, device=self.device).uniform_(rlo, rhi)
            if p_hi > p_lo:
                pitch = pitch + torch.empty(k, device=self.device).uniform_(p_lo, p_hi)
            if yhi > ylo:
                yaw = yaw + torch.empty(k, device=self.device).uniform_(ylo, yhi)
            hfov = hfov + torch.empty(k, device=self.device).uniform_(*self.cfg.hfov_noise_deg)
            vfov = vfov + torch.empty(k, device=self.device).uniform_(*self.cfg.vfov_noise_deg)

        self._local_pos[env_ids] = base_pos
        self._local_quat_wxyz[env_ids] = quat_from_euler_xyz(roll, pitch, yaw)
        self._tan_x[env_ids] = torch.tan(0.5 * torch.deg2rad(hfov))
        self._tan_y[env_ids] = torch.tan(0.5 * torch.deg2rad(vfov))

        if self._max_delay > 0:
            if self.cfg.enable_randomization and self._max_delay > self._delay_lo:
                self._delay_steps[env_ids] = torch.randint(
                    self._delay_lo,
                    self._max_delay + 1,
                    (k,),
                    device=self.device,
                    dtype=torch.long,
                )
            else:
                self._delay_steps[env_ids] = self._delay_lo
            self._needs_queue_fill[env_ids] = True

    def render(
        self,
        *,
        add_self_occlusion_noise: bool | None = None,
        update_delay_queue: bool = True,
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

        if self._depth_queue is not None and update_delay_queue:
            self._depth_queue[:, 1:] = self._depth_queue[:, :-1].clone()
            self._depth_queue[:, 0] = self._norm_depth
            fill_ids = self._needs_queue_fill.nonzero(as_tuple=True)[0]
            if len(fill_ids) > 0:
                self._depth_queue[fill_ids] = self._norm_depth[fill_ids].unsqueeze(1)
                self._needs_queue_fill[fill_ids] = False
            self._delayed_norm_depth.copy_(
                self._depth_queue[self._env_arange, self._delay_steps]
            )
            return self._delayed_norm_depth, self._occ_mask.unsqueeze(1)

        return self._norm_depth, self._occ_mask.unsqueeze(1)
