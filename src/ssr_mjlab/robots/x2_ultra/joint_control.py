"""Policy-rate delayed actions (21 DoF) and physics-rate PD torque control (31 DoF) for X2 Ultra."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from ssr_mjlab.robots.x2_ultra.config import (
    ACTION_CLIP,
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    EFFORT_LIMITS_NM,
    FIXED_DEFAULT_JOINT_POS,
    FIXED_EFFORT_LIMITS_NM,
    FIXED_JOINT_KD,
    FIXED_JOINT_KP,
    FIXED_JOINT_NAMES,
    JOINT_KD,
    JOINT_KP,
    JOINT_SCALE,
    JOINT_VELOCITY_LIMITS,
)


@dataclass(kw_only=True)
class SsrJointControlCfg(ActionTermCfg):
    """Configuration for 21-DoF policy PD control + 10-DoF fixed-joint PD hold."""

    randomize_delay: bool = True
    delay_range: tuple[int, int] = (0, 2)  # Table 10: U(0, 2) control steps
    action_clip: float = ACTION_CLIP

    def build(self, env) -> SsrJointControl:
        return SsrJointControl(self, env)


class SsrJointControl(ActionTerm):
    """Computes Table 14 PD torques for 21 policy joints and active PD hold for 10 fixed joints."""

    cfg: SsrJointControlCfg

    def __init__(self, cfg: SsrJointControlCfg, env):
        super().__init__(cfg, env)
        ids, names = self._entity.find_joints(CANONICAL_JOINT_NAMES, preserve_order=True)
        if tuple(names) != CANONICAL_JOINT_NAMES:
            raise ValueError(
                f"Expected all 21 canonical joints, got {len(names)}: {names}"
            )
        fixed_ids, fixed_names = self._entity.find_joints(
            FIXED_JOINT_NAMES, preserve_order=True
        )
        if tuple(fixed_names) != FIXED_JOINT_NAMES:
            raise ValueError(
                f"Expected all 10 fixed joints, got {len(fixed_names)}: {fixed_names}"
            )

        self.joint_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        self.fixed_joint_ids = torch.tensor(
            fixed_ids, dtype=torch.long, device=self.device
        )
        self._all_joint_ids = torch.cat([self.joint_ids, self.fixed_joint_ids], dim=0)

        n_envs = self.num_envs
        n_joints = len(CANONICAL_JOINT_NAMES)
        n_fixed = len(FIXED_JOINT_NAMES)

        self._raw_actions = torch.zeros(n_envs, n_joints, device=self.device)
        self.clipped_actions = torch.zeros_like(self._raw_actions)
        self.delayed_actions = torch.zeros_like(self._raw_actions)
        self.prev_action = torch.zeros_like(self._raw_actions)
        self.prev_prev_action = torch.zeros_like(self._raw_actions)
        self._all_torques = torch.zeros(n_envs, n_joints + n_fixed, device=self.device)
        self.torques = self._all_torques[:, :n_joints]
        self.fixed_torques = self._all_torques[:, n_joints:]

        # 21 policy-controlled joints (Table 14)
        self.default_kp = torch.tensor(JOINT_KP, dtype=torch.float32, device=self.device)
        self.default_kd = torch.tensor(JOINT_KD, dtype=torch.float32, device=self.device)
        self.kp = self.default_kp.unsqueeze(0).expand(n_envs, -1).clone()
        self.kd = self.default_kd.unsqueeze(0).expand(n_envs, -1).clone()
        self.motor_strength = torch.ones(n_envs, n_joints, device=self.device)
        self.scale = torch.tensor(JOINT_SCALE, dtype=torch.float32, device=self.device)
        self.effort_limits = torch.tensor(
            EFFORT_LIMITS_NM, dtype=torch.float32, device=self.device
        )
        self.velocity_limits = torch.tensor(
            JOINT_VELOCITY_LIMITS, dtype=torch.float32, device=self.device
        )
        self.standing_pos = torch.tensor(
            DEFAULT_JOINT_POS, dtype=torch.float32, device=self.device
        )

        # 10 fixed joints actively PD-held at 0.0 (matching real AimDK deployment)
        self.fixed_default_kp = torch.tensor(
            FIXED_JOINT_KP, dtype=torch.float32, device=self.device
        )
        self.fixed_default_kd = torch.tensor(
            FIXED_JOINT_KD, dtype=torch.float32, device=self.device
        )
        self.fixed_kp = self.fixed_default_kp.unsqueeze(0).expand(n_envs, -1).clone()
        self.fixed_kd = self.fixed_default_kd.unsqueeze(0).expand(n_envs, -1).clone()
        self.fixed_motor_strength = torch.ones(n_envs, n_fixed, device=self.device)
        self.fixed_effort_limits = torch.tensor(
            FIXED_EFFORT_LIMITS_NM, dtype=torch.float32, device=self.device
        )
        self.fixed_standing_pos = torch.tensor(
            FIXED_DEFAULT_JOINT_POS, dtype=torch.float32, device=self.device
        )

        self._max_delay = cfg.delay_range[1]
        self._action_queue = torch.zeros(
            n_envs, self._max_delay + 1, n_joints, device=self.device
        )
        self.delay_steps = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self._env_arange = torch.arange(n_envs, device=self.device)
        self.resample_delay(self._env_arange)

    def resample_delay(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        lo, hi = self.cfg.delay_range
        if self.cfg.randomize_delay and hi > lo:
            self.delay_steps[env_ids] = torch.randint(
                lo, hi + 1, (len(env_ids),), device=self.device, dtype=torch.long
            )
        else:
            self.delay_steps[env_ids] = lo

    @property
    def action_dim(self) -> int:
        return len(CANONICAL_JOINT_NAMES)

    @property
    def fixed_dim(self) -> int:
        return len(FIXED_JOINT_NAMES)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        clip = self.cfg.action_clip
        clipped = actions.clamp(-clip, clip)
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.clipped_actions)
        self._raw_actions.copy_(actions)
        self.clipped_actions.copy_(clipped)
        if self.cfg.randomize_delay or self.cfg.delay_range[0] > 0:
            self._action_queue[:, 1:] = self._action_queue[:, :-1].clone()
            self._action_queue[:, 0] = self.clipped_actions
            self.delayed_actions.copy_(
                self._action_queue[self._env_arange, self.delay_steps]
            )
        else:
            self.delayed_actions.copy_(self.clipped_actions)

    def apply_actions(self) -> None:
        all_pos = self._entity.data.joint_pos[:, self._all_joint_ids]
        all_vel = self._entity.data.joint_vel[:, self._all_joint_ids]
        n_pol = self.action_dim

        joint_pos = all_pos[:, :n_pol]
        joint_vel = all_vel[:, :n_pol]
        target_pos = self.delayed_actions * self.scale + self.standing_pos
        torques = self.motor_strength * (
            self.kp * (target_pos - joint_pos) - self.kd * joint_vel
        )
        self.torques.copy_(torques.clamp(-self.effort_limits, self.effort_limits))

        fixed_pos = all_pos[:, n_pol:]
        fixed_vel = all_vel[:, n_pol:]
        fixed_torques = self.fixed_motor_strength * (
            self.fixed_kp * (self.fixed_standing_pos - fixed_pos)
            - self.fixed_kd * fixed_vel
        )
        self.fixed_torques.copy_(
            fixed_torques.clamp(-self.fixed_effort_limits, self.fixed_effort_limits)
        )

        self._entity.set_joint_effort_target(
            self._all_torques, joint_ids=self._all_joint_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        for buf in (
            self._raw_actions,
            self.clipped_actions,
            self.delayed_actions,
            self.prev_action,
            self.prev_prev_action,
            self._all_torques,
            self._action_queue,
        ):
            buf[env_ids] = 0.0
        if self.cfg.randomize_delay:
            ids = (
                self._env_arange[env_ids]
                if isinstance(env_ids, slice)
                else env_ids.to(self.device)
            )
            self.resample_delay(ids)
