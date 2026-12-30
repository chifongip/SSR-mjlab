"""Appendix A.7 termination criteria for SSR traversal."""

from __future__ import annotations

import torch

from ssr_mjlab.terrains.config import TERRAIN_TYPE_TO_ID

_GAP_ID: int = TERRAIN_TYPE_TO_ID["gap"]


def compute_terminations(
    env,
    *,
    force_threshold_n: float = 1.0,
    max_roll_rad: float = 1.0,
    max_pitch_rad: float = 1.2,
    gap_drop_threshold_m: float = 0.15,
    boundary_margin_m: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute (terminated, time_outs, reason_masks) per SSR Appendix A.7."""
    robot = env.scene["robot"]
    root_pos = env.root_pos_w if hasattr(env, "root_pos_w") else robot.data.root_link_pos_w
    root_quat = env.root_quat_w if hasattr(env, "root_quat_w") else robot.data.root_link_quat_w

    # 1. Timeout (20 s max episode duration)
    time_outs = env.episode_length_buf >= env.max_episode_length

    # 2. Out of terrain world boundary
    x0, x1, y0, y1 = env.heightfield.world_bounds
    out_of_bounds = (
        (root_pos[:, 0] < x0 + boundary_margin_m)
        | (root_pos[:, 0] > x1 - boundary_margin_m)
        | (root_pos[:, 1] < y0 + boundary_margin_m)
        | (root_pos[:, 1] > y1 - boundary_margin_m)
    )

    # 3. Illegal contact on non-foot links (contact history over physics substeps)
    illegal_sensor = env.scene["illegal_contacts"]
    # force shape: [N, P, 3] or with history: force_history [N, P, H, 3]
    forces = illegal_sensor.data.force_history
    if forces is None:
        forces = illegal_sensor.data.force.unsqueeze(1)
    max_force = forces.norm(dim=-1).amax(dim=(1, 2))
    illegal_contact = max_force > force_threshold_n

    # 4. Severe orientation instability
    w, x, y, z = root_quat.unbind(dim=-1)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)
    sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)
    pitch = torch.asin(sinp)
    bad_orientation = (roll.abs() > max_roll_rad) | (pitch.abs() > max_pitch_rad)

    # 5. Gap terrain foot drop below ground reference plane
    foot_pos = env.foot_sole_pos_w if hasattr(env, "foot_sole_pos_w") else robot.data.site_pos_w[:, env.foot_site_ids, :]
    foot_z = foot_pos[:, :, 2]  # [N, 2]
    gap_ref = env.ssr_curriculum.gap_ref_z.unsqueeze(-1)
    on_gap = (env.ssr_curriculum.terrain_types == _GAP_ID).unsqueeze(-1)
    gap_foot_drop = (on_gap & (foot_z < gap_ref - gap_drop_threshold_m)).any(dim=-1)

    terminated = out_of_bounds | illegal_contact | bad_orientation | gap_foot_drop
    reasons = {
        "time_out": time_outs,
        "out_of_bounds": out_of_bounds,
        "illegal_contact": illegal_contact,
        "bad_orientation": bad_orientation,
        "gap_foot_drop": gap_foot_drop,
    }
    return terminated, time_outs, reasons
