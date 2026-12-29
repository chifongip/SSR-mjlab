"""Offscreen MuJoCo depth camera, metric normalization, and ROS 2 sensor_msgs/Image codecs."""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image as PILImage

from ssr_mjlab.robots.x2_ultra.config import WAIST_CAMERA_MOUNT
from ssr_mjlab.sim2sim.scene import (
    DEPTH_CAMERA_NAME,
    DEPTH_OCCLUDER_GEOM_GROUP,
    configure_render_options,
)

RENDER_WIDTH: int = 64
RENDER_HEIGHT: int = 36
CROP_SIZE: int = int(WAIST_CAMERA_MOUNT["width"])  # 36
CROP_X0: int = (RENDER_WIDTH - CROP_SIZE) // 2  # 14 -> [14:50]
DEPTH_MIN_M: float = float(WAIST_CAMERA_MOUNT["depth_min_m"])
DEPTH_MAX_M: float = float(WAIST_CAMERA_MOUNT["depth_max_m"])


def normalize_depth_meters(
    depth_m: np.ndarray,
    *,
    near_clip: float = DEPTH_MIN_M,
    far_clip: float = DEPTH_MAX_M,
) -> np.ndarray:
    """Clip metric depth (m) to ``[near_clip, far_clip]`` and normalize to ``[0, 1]`` float32."""
    d = np.asarray(depth_m, dtype=np.float32)
    d = np.where((~np.isfinite(d)) | (d <= 0.0), float(far_clip), d)
    d = np.clip(d, float(near_clip), float(far_clip))
    denom = max(float(far_clip) - float(near_clip), 1e-6)
    return ((d - float(near_clip)) / denom).astype(np.float32, copy=False)


def preprocess_depth_image(
    depth_raw: np.ndarray,
    *,
    encoding: str = "32FC1",
    target_size: int = CROP_SIZE,
    near_clip: float = DEPTH_MIN_M,
    far_clip: float = DEPTH_MAX_M,
) -> np.ndarray:
    """Convert raw depth (``32FC1`` m or ``16UC1`` mm) to normalized ``(target_size, target_size)``.

    Matches SSR Appendix D (RealSense D435i 640x360 -> proportional resize to height 36 -> center
    crop 36x36) while cleaning invalid pixels prior to downsampling so 0-depth holes do not bleed.
    """
    enc = encoding.upper()
    if enc == "16UC1":
        depth_m = np.asarray(depth_raw, dtype=np.float32) * 1e-3
    elif enc == "32FC1":
        depth_m = np.asarray(depth_raw, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported depth image encoding: {encoding!r} (expected 32FC1 or 16UC1)")

    if depth_m.ndim != 2:
        raise ValueError(f"Expected 2D depth image, got shape {depth_m.shape}")

    # Clean invalid / out-of-range readings before any spatial resampling.
    depth_m = np.where((~np.isfinite(depth_m)) | (depth_m <= 0.0), float(far_clip), depth_m)
    depth_m = np.clip(depth_m, float(near_clip), float(far_clip))

    h, w = depth_m.shape
    if (h, w) != (target_size, target_size):
        if h != target_size:
            scaled_w = max(target_size, int(round(w * (target_size / float(h)))))
            pil = PILImage.fromarray(depth_m, mode="F")
            pil = pil.resize((scaled_w, target_size), PILImage.Resampling.BILINEAR)
            depth_m = np.asarray(pil, dtype=np.float32)
            h, w = depth_m.shape
        if w > target_size:
            x0 = (w - target_size) // 2
            depth_m = depth_m[:, x0 : x0 + target_size]
        elif w < target_size:
            pil = PILImage.fromarray(depth_m, mode="F")
            pil = pil.resize((target_size, target_size), PILImage.Resampling.BILINEAR)
            depth_m = np.asarray(pil, dtype=np.float32)

    return normalize_depth_meters(depth_m, near_clip=near_clip, far_clip=far_clip)


def meters_to_ros_image(
    depth_m: np.ndarray,
    *,
    stamp=None,
    frame_id: str = DEPTH_CAMERA_NAME,
):
    """Pack a 2D float32 metric depth array (meters) into a ROS 2 ``sensor_msgs/msg/Image``."""
    from sensor_msgs.msg import Image

    arr = np.ascontiguousarray(depth_m, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {arr.shape}")
    msg = Image()
    if stamp is not None:
        msg.header.stamp = stamp
    msg.header.frame_id = str(frame_id)
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = int(arr.shape[1] * 4)
    msg.data = arr.tobytes()
    return msg


def ros_image_to_normalized_depth(
    msg,
    *,
    target_size: int = CROP_SIZE,
    near_clip: float = DEPTH_MIN_M,
    far_clip: float = DEPTH_MAX_M,
) -> np.ndarray:
    """Decode a ROS 2 ``sensor_msgs/msg/Image`` (``32FC1`` or ``16UC1``) to normalized ``[0, 1]``."""
    enc = str(msg.encoding).upper()
    endian = ">" if int(msg.is_bigendian) else "<"
    if enc == "32FC1":
        dtype = np.dtype(f"{endian}f4")
        itemsize = 4
    elif enc == "16UC1":
        dtype = np.dtype(f"{endian}u2")
        itemsize = 2
    else:
        raise ValueError(f"Unsupported ROS depth Image encoding: {msg.encoding!r}")

    h, w = int(msg.height), int(msg.width)
    step = int(msg.step) if int(msg.step) > 0 else w * itemsize
    raw_bytes = bytes(msg.data)
    if len(raw_bytes) < h * step:
        raise ValueError(
            f"ROS depth Image buffer too short: got {len(raw_bytes)} bytes for {h}x{w} (step={step})"
        )
    if step == w * itemsize:
        img = np.frombuffer(raw_bytes[: h * step], dtype=dtype).reshape(h, w)
    else:
        rows = np.frombuffer(raw_bytes[: h * step], dtype=np.uint8).reshape(h, step)
        img = np.ascontiguousarray(rows[:, : w * itemsize]).view(dtype).reshape(h, w)

    return preprocess_depth_image(
        img,
        encoding=enc,
        target_size=target_size,
        near_clip=near_clip,
        far_clip=far_clip,
    )


class MujocoDepthCamera:
    """Offscreen 64x36 -> 36x36 cropped metric depth renderer matching SSR Appendix D."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        camera_name: str = DEPTH_CAMERA_NAME,
        *,
        render_width: int = RENDER_WIDTH,
        render_height: int = RENDER_HEIGHT,
        crop_size: int = CROP_SIZE,
        near_clip: float = DEPTH_MIN_M,
        far_clip: float = DEPTH_MAX_M,
    ) -> None:
        self.mj_model = mj_model
        self.camera_name = str(camera_name)
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name) < 0:
            raise ValueError(f"Camera not found in MuJoCo model: {self.camera_name}")
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.crop_size = int(crop_size)
        if self.crop_size > self.render_width or self.crop_size > self.render_height:
            raise ValueError(
                f"crop_size ({self.crop_size}) exceeds render dimensions "
                f"({self.render_width}x{self.render_height})"
            )
        self._crop_x0 = (self.render_width - self.crop_size) // 2
        self._crop_y0 = (self.render_height - self.crop_size) // 2
        self.depth_min = float(near_clip)
        self.depth_max = float(far_clip)
        has_occluders = bool((mj_model.geom_group == DEPTH_OCCLUDER_GEOM_GROUP).any())
        self._opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self._opt)
        configure_render_options(
            self._opt,
            show_camera_viz=False,
            depth_mode=True,
            has_depth_occluders=has_occluders,
        )
        self._renderer: mujoco.Renderer | None = None

    def render_meters(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Render ``(crop_size, crop_size)`` float32 metric depth in meters (cleanly clipped)."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.mj_model, height=self.render_height, width=self.render_width
            )
            self._renderer.enable_depth_rendering()
        self._renderer.update_scene(mj_data, camera=self.camera_name, scene_option=self._opt)
        depth_full = self._renderer.render()
        depth_crop = np.asarray(
            depth_full[
                self._crop_y0 : self._crop_y0 + self.crop_size,
                self._crop_x0 : self._crop_x0 + self.crop_size,
            ],
            dtype=np.float32,
        )
        depth_m = np.where(
            (~np.isfinite(depth_crop)) | (depth_crop <= 0.0), self.depth_max, depth_crop
        )
        return np.clip(depth_m, self.depth_min, self.depth_max).astype(np.float32, copy=False)

    def render_normalized(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Return ``(crop_size, crop_size)`` float32 normalized depth in ``[0.0, 1.0]``."""
        return normalize_depth_meters(
            self.render_meters(mj_data),
            near_clip=self.depth_min,
            far_clip=self.depth_max,
        )

    def release(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
