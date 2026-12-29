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
    rotate_180: bool = False,
    masked_valid_pooling: bool = True,
) -> np.ndarray:
    """Convert raw depth (``32FC1`` m or ``16UC1`` mm) to normalized ``(target_size, target_size)``.

    Matches SSR Appendix D (640x360 -> square center crop -> 36x36) with optional 180-degree
    rotation (for upside-down head-mounted Gemini 335 streams) and Masked-Valid downsampling so
    invalid 0-depth edge holes do not bias obstacle borders toward ``far_clip``.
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

    if rotate_180:
        depth_m = depth_m[::-1, ::-1]

    near = float(near_clip)
    far = float(far_clip)
    h, w = depth_m.shape

    if masked_valid_pooling:
        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        depth_valid = np.where(valid, np.clip(depth_m, near, far), 0.0).astype(
            np.float32, copy=False
        )
        if (h, w) == (target_size, target_size):
            depth_out = np.where(valid, depth_valid, far).astype(np.float32, copy=False)
            return normalize_depth_meters(depth_out, near_clip=near, far_clip=far)

        # Center-crop horizontally to a square before pooling (e.g. 640x360 -> 360x360, 64x36 -> 36x36).
        if w > h:
            x0 = (w - h) // 2
            depth_valid = depth_valid[:, x0 : x0 + h]
            valid = valid[:, x0 : x0 + h]
        ch, cw = depth_valid.shape

        if (ch, cw) == (target_size, target_size):
            depth_out = np.where(valid, depth_valid, far).astype(np.float32, copy=False)
        elif ch % target_size == 0 and cw % target_size == 0:
            bh = ch // target_size
            bw = cw // target_size
            d_sum = depth_valid.reshape(target_size, bh, target_size, bw).sum(axis=(1, 3))
            v_cnt = valid.reshape(target_size, bh, target_size, bw).sum(axis=(1, 3)).astype(
                np.float32
            )
            depth_out = np.where(v_cnt > 0.0, d_sum / np.maximum(v_cnt, 1.0), far).astype(
                np.float32, copy=False
            )
        else:
            resampling = (
                PILImage.Resampling.BOX
                if (ch > target_size or cw > target_size)
                else PILImage.Resampling.BILINEAR
            )
            d_sum = np.asarray(
                PILImage.fromarray(np.ascontiguousarray(depth_valid), mode="F").resize(
                    (target_size, target_size), resampling
                ),
                dtype=np.float32,
            )
            v_wt = np.asarray(
                PILImage.fromarray(
                    np.ascontiguousarray(valid.astype(np.float32)), mode="F"
                ).resize((target_size, target_size), resampling),
                dtype=np.float32,
            )
            depth_out = np.where(v_wt > 1e-6, d_sum / np.maximum(v_wt, 1e-6), far).astype(
                np.float32, copy=False
            )
        return normalize_depth_meters(depth_out, near_clip=near, far_clip=far)

    # Legacy mode: fill invalid readings before bilinear spatial resampling.
    depth_m = np.where((~np.isfinite(depth_m)) | (depth_m <= 0.0), far, depth_m)
    depth_m = np.clip(depth_m, near, far)

    if (h, w) != (target_size, target_size):
        if h != target_size:
            scaled_w = max(target_size, int(round(w * (target_size / float(h)))))
            pil = PILImage.fromarray(np.ascontiguousarray(depth_m), mode="F")
            pil = pil.resize((scaled_w, target_size), PILImage.Resampling.BILINEAR)
            depth_m = np.asarray(pil, dtype=np.float32)
            h, w = depth_m.shape
        if w > target_size:
            x0 = (w - target_size) // 2
            depth_m = depth_m[:, x0 : x0 + target_size]
        elif w < target_size:
            pil = PILImage.fromarray(np.ascontiguousarray(depth_m), mode="F")
            pil = pil.resize((target_size, target_size), PILImage.Resampling.BILINEAR)
            depth_m = np.asarray(pil, dtype=np.float32)

    return normalize_depth_meters(depth_m, near_clip=near, far_clip=far)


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
    rotate_180: bool = False,
    masked_valid_pooling: bool = True,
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
        rotate_180=rotate_180,
        masked_valid_pooling=masked_valid_pooling,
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
