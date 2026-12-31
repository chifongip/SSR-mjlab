"""Configuration dataclass and presets for the SSR MJLab environment."""

from __future__ import annotations

from dataclasses import dataclass, field

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from ssr_mjlab.robots.x2_ultra.config import (
    CONTROL_DECIMATION,
    DEFAULT_CAMERA_PRESET,
    PHYSICS_DT,
    get_camera_mount,
)
from ssr_mjlab.robots.x2_ultra.joint_control import SsrJointControlCfg
from ssr_mjlab.robots.x2_ultra.model import get_termination_contact_bodies, make_x2_ultra_cfg
from ssr_mjlab.sensors.depth_camera import SsrDepthCameraCfg
from ssr_mjlab.tasks.randomization import configure_ssr_randomization
from ssr_mjlab.terrains.config import SsrTerrainCfg


@dataclass(kw_only=True)
class SsrEnvCfg(ManagerBasedRlEnvCfg):
    """Environment configuration for SSR training and evaluation."""

    terrain_cfg: SsrTerrainCfg = field(default_factory=SsrTerrainCfg)
    camera_preset: str = DEFAULT_CAMERA_PRESET
    depth_cfg: SsrDepthCameraCfg = field(default_factory=SsrDepthCameraCfg)
    enable_depth: bool = True
    enable_domain_randomization: bool = True
    enable_proprio_noise: bool = True  # Enabled by default for sim2real Jacobian/damping robustness
    zero_cmd_prob: float = 0.15  # Standing command probability (up from 0.05 for sim2real standing stability)
    reset_tilt_range_rad: float = 0.15  # +/-0.15 rad (~8.6 deg) reset roll/pitch when enable_domain_randomization=True
    reset_joint_pos_noise_rad: float = 0.08  # +/-0.08 rad policy joint reset jitter when enable_domain_randomization=True
    spatial_broadphase: bool = True
    use_kinematics_post_step: bool = True  # Use lightweight kinematics+com_vel graph after decimation (6x->4x solves)
    compile_env_kernels: bool = False  # Enabled by default in scripts/train.py CLI (--no-compile to disable)
    use_amp: bool = False  # Disabled by default until an AMP dataset is attached
    proprio_history_len: int = 5
    amp_history_len: int = 5
    contact_force_threshold_n: float = 1.0
    foot_contact_force_threshold_n: float = 1.0
    max_roll_rad: float = 1.0
    max_pitch_rad: float = 1.2
    gap_drop_threshold_m: float = 0.15
    initial_max_terrain_level: int = 4


def make_ssr_env_cfg(
    *,
    num_envs: int = 4096,
    terrain_cfg: SsrTerrainCfg | None = None,
    camera_preset: str = DEFAULT_CAMERA_PRESET,
    enable_depth: bool = True,
    enable_dr: bool = True,
    enable_proprio_noise: bool | None = None,
    zero_cmd_prob: float = 0.15,
    reset_tilt_range_rad: float = 0.15,
    reset_joint_pos_noise_rad: float = 0.08,
    use_amp: bool = False,
    spatial_broadphase: bool = True,
    use_kinematics_post_step: bool = True,
    compile_env_kernels: bool = False,
    seed: int = 1,
    episode_length_s: float = 20.0,
) -> SsrEnvCfg:
    """Build a complete SsrEnvCfg for training, evaluation, or unit tests."""
    canonical_cam = str(get_camera_mount(camera_preset)["preset"])
    tcfg = terrain_cfg or SsrTerrainCfg()
    dcfg = SsrDepthCameraCfg.from_preset(canonical_cam, enable_randomization=enable_dr)
    resolved_proprio_noise = bool(
        enable_dr if enable_proprio_noise is None else enable_proprio_noise
    )

    cfg = SsrEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            terrain=None,
            entities={"robot": make_x2_ultra_cfg(contact_priority=1)},
            sensors=(
                ContactSensorCfg(
                    name="foot_contacts",
                    primary=ContactMatch(
                        mode="body",
                        pattern="^(right|left)_ankle_roll_link$",
                        entity="robot",
                    ),
                    secondary=None,
                    fields=("force",),
                    reduce="netforce",
                    history_length=CONTROL_DECIMATION,
                ),
                ContactSensorCfg(
                    name="illegal_contacts",
                    primary=ContactMatch(
                        mode="body",
                        pattern=tuple(f"^{b}$" for b in get_termination_contact_bodies()),
                        entity="robot",
                    ),
                    secondary=None,
                    fields=("force",),
                    reduce="netforce",
                    history_length=CONTROL_DECIMATION,
                ),
            ),
        ),
        actions={
            "joint_control": SsrJointControlCfg(
                entity_name="robot",
                randomize_delay=enable_dr,
            )
        },
        observations={
            "actor": ObservationGroupCfg(
                terms={
                    "placeholder": ObservationTermCfg(
                        func=lambda env: env.scene["robot"].data.joint_pos
                    )
                }
            )
        },
        terminations={"timeout": TerminationTermCfg(func=time_out, time_out=True)},
        seed=seed,
        episode_length_s=episode_length_s,
        decimation=CONTROL_DECIMATION,
        sim=SimulationCfg(
            nconmax=64,
            njmax=400,
            mujoco=MujocoCfg(timestep=PHYSICS_DT),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="pelvis",
            distance=3.5,
            elevation=-20.0,
            azimuth=135.0,
            geom_group=(1, 1, 1, 0, 1, 0),
        ),
        terrain_cfg=tcfg,
        camera_preset=canonical_cam,
        depth_cfg=dcfg,
        enable_depth=enable_depth,
        enable_domain_randomization=enable_dr,
        enable_proprio_noise=resolved_proprio_noise,
        zero_cmd_prob=zero_cmd_prob,
        reset_tilt_range_rad=reset_tilt_range_rad,
        reset_joint_pos_noise_rad=reset_joint_pos_noise_rad,
        spatial_broadphase=spatial_broadphase,
        use_kinematics_post_step=use_kinematics_post_step,
        compile_env_kernels=compile_env_kernels,
        use_amp=use_amp,
    )
    if enable_dr:
        configure_ssr_randomization(cfg.events)
    return cfg
