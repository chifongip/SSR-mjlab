"""Table 10 domain randomization events for dynamics, actuators, pushes, and sensing."""

from __future__ import annotations

import torch
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields


@requires_model_fields("geom_friction")
def randomize_ground_friction_startup(env, _env_ids) -> None:
    """Table 10: Ground friction U(0.2, 1.25)."""
    robot = env.scene["robot"]
    samples = torch.empty(env.num_envs, 1, device=env.device).uniform_(0.2, 1.25)
    geom_ids = robot.indexing.geom_ids
    env.sim.model.geom_friction[:, geom_ids, 0] = samples


@requires_model_fields("body_mass", "body_inertia")
def randomize_body_mass_startup(env, _env_ids) -> None:
    """Table 10: Link mass U(0.9, 1.1) and base (pelvis) added mass U(-2.0, 12.5) kg."""
    robot = env.scene["robot"]
    body_ids = robot.indexing.body_ids
    default_mass = env.sim.get_default_field("body_mass")[body_ids]  # [B]
    link_scale = torch.empty(
        env.num_envs, len(body_ids), device=env.device
    ).uniform_(0.9, 1.1)
    mass = default_mass.unsqueeze(0) * link_scale

    pelvis_local, _ = robot.find_bodies(["pelvis"], preserve_order=True)
    pelvis_idx = int(pelvis_local[0])
    added = torch.empty(env.num_envs, device=env.device).uniform_(-2.0, 12.5)
    mass[:, pelvis_idx] = (mass[:, pelvis_idx] + added).clamp(min=0.5)

    env.sim.model.body_mass[:, body_ids] = mass
    ratio = (mass / default_mass.unsqueeze(0)).unsqueeze(-1)
    default_inertia = env.sim.get_default_field("body_inertia")[body_ids]
    env.sim.model.body_inertia[:, body_ids] = default_inertia.unsqueeze(0) * ratio


@requires_model_fields("body_ipos")
def randomize_body_com_startup(env, _env_ids) -> None:
    """Table 10: Link CoM offset U(-0.01, 0.01) m and base CoM offset U(-0.1, 0.1) m."""
    robot = env.scene["robot"]
    body_ids = robot.indexing.body_ids
    default_ipos = env.sim.get_default_field("body_ipos")[body_ids]
    offset = torch.empty(
        env.num_envs, len(body_ids), 3, device=env.device
    ).uniform_(-0.01, 0.01)

    pelvis_local, _ = robot.find_bodies(["pelvis"], preserve_order=True)
    pelvis_idx = int(pelvis_local[0])
    offset[:, pelvis_idx] = torch.empty(env.num_envs, 3, device=env.device).uniform_(
        -0.1, 0.1
    )
    env.sim.model.body_ipos[:, body_ids] = default_ipos.unsqueeze(0) + offset


def randomize_actuators_on_reset(env, env_ids: torch.Tensor) -> None:
    """Table 10: Motor strength U(0.8, 1.2), PD gains U(0.9, 1.1), delay U(0, 2) across all 31 joints."""
    if len(env_ids) == 0:
        return
    jctrl = env.action_manager.get_term("joint_control")
    k = len(env_ids)
    n_joints = jctrl.action_dim
    jctrl.motor_strength[env_ids] = torch.empty(k, n_joints, device=env.device).uniform_(
        0.8, 1.2
    )
    kp_scale = torch.empty(k, n_joints, device=env.device).uniform_(0.9, 1.1)
    kd_scale = torch.empty(k, n_joints, device=env.device).uniform_(0.9, 1.1)
    jctrl.kp[env_ids] = jctrl.default_kp.unsqueeze(0) * kp_scale
    jctrl.kd[env_ids] = jctrl.default_kd.unsqueeze(0) * kd_scale

    n_fixed = jctrl.fixed_dim
    jctrl.fixed_motor_strength[env_ids] = torch.empty(
        k, n_fixed, device=env.device
    ).uniform_(0.8, 1.2)
    f_kp_scale = torch.empty(k, n_fixed, device=env.device).uniform_(0.9, 1.1)
    f_kd_scale = torch.empty(k, n_fixed, device=env.device).uniform_(0.9, 1.1)
    jctrl.fixed_kp[env_ids] = jctrl.fixed_default_kp.unsqueeze(0) * f_kp_scale
    jctrl.fixed_kd[env_ids] = jctrl.fixed_default_kd.unsqueeze(0) * f_kd_scale

    jctrl.resample_delay(env_ids)


def push_robots_interval(env, env_ids: torch.Tensor) -> None:
    """Table 10: Random horizontal push velocity U(-0.4, 0.4) m/s every 12 s."""
    if len(env_ids) == 0:
        return
    robot = env.scene["robot"]
    vel = robot.data.root_link_vel_w[env_ids].clone()
    vel[:, :2] += torch.empty(len(env_ids), 2, device=env.device).uniform_(-0.4, 0.4)
    robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
    env._cvel_dirty = True
    prev = getattr(env, "_pushed_env_ids", None)
    env._pushed_env_ids = env_ids if prev is None else torch.cat([prev, env_ids])


def configure_ssr_randomization(events: dict[str, EventTermCfg]) -> None:
    """Register all Table 10 dynamics randomization events on an EnvCfg."""
    events["ssr_friction_startup"] = EventTermCfg(
        mode="startup", func=randomize_ground_friction_startup
    )
    events["ssr_mass_startup"] = EventTermCfg(
        mode="startup", func=randomize_body_mass_startup
    )
    events["ssr_com_startup"] = EventTermCfg(
        mode="startup", func=randomize_body_com_startup
    )
    events["ssr_actuators_reset"] = EventTermCfg(
        mode="reset", func=randomize_actuators_on_reset
    )
    events["ssr_push_robots"] = EventTermCfg(
        mode="interval", interval_range_s=(12.0, 12.0), func=push_robots_interval
    )
