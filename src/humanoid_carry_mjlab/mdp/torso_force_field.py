"""Sustained torso/pelvis wrench disturbances for Stage-1 push-recovery DR.

Privileged physics only -- not exposed in actor/critic observations. Approximates
continuous CoM-shift loads (downward-biased payload) independent of hand
forcefields. Stage 2 disables this term so the hand disturbance owns sustained
load.

SECOND FORCE PATH -- FRAME CONVENTION DIFFERS FROM ``force_field.py``
--------------------------------------------------------------------
This module is a *separate* external-force implementation from
``force_field.py``'s hand forcefield, and it deliberately uses a *different*
rotation convention: ``_update_command`` rotates BOTH force and torque by the
FULL base quaternion, so the wrench is torso-relative and tilts with
pitch/roll. ``force_field.py`` documents that convention as wrong for a
gravity-like payload load and therefore applies carry forces unrotated (world
frame) and push forces rotated by YAW ONLY.

That divergence is intentional and is left as-is: this term is **Stage-1
only** and is popped in Stage 2 (``env_cfg_stage2.py``:
``cfg.commands.pop("torso_disturbance", None)``), so it does not contaminate
the Stage-2 / Architecture-B chain. Changing it here would alter Stage-1
behaviour for no current benefit.

Do NOT reintroduce this term into the Stage-2 / Architecture-B chain without
first reconciling the frame convention against ``force_field.py``.

The ramp-hold-ramp schedule itself is shared (imported from
``force_field.ramp_hold_ramp_scale``) rather than duplicated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply

from humanoid_carry_mjlab.constants import FORCE_HOLD_S, FORCE_RAMP_S, FORCE_ZERO_S
from humanoid_carry_mjlab.mdp.force_field import ramp_hold_ramp_scale

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

TORSO_BODY = "torso_link"


def torso_dr_enabled() -> bool:
    """Kill-switch: ``CARRY_TORSO_DR=0`` disables Stage-1 torso disturbance."""
    return os.environ.get("CARRY_TORSO_DR", "1") not in ("0", "false", "False")


class TorsoForceFieldCommand(CommandTerm):
    """Applies a ramp-hold-ramp wrench on ``torso_link`` (base-frame sample)."""

    cfg: TorsoForceFieldCommandCfg

    def __init__(self, cfg: TorsoForceFieldCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        body_ids, _ = self.robot.find_bodies((TORSO_BODY,), preserve_order=True)
        self._torso_body_id = int(body_ids[0])

        self.phase_timer = torch.zeros(self.num_envs, device=self.device)
        self.ramp_duration = torch.ones(self.num_envs, device=self.device)
        self.hold_duration = torch.full((self.num_envs,), FORCE_HOLD_S, device=self.device)
        # Target wrench in base frame: force(3) + torque(3).
        self.target_wrench_b = torch.zeros(self.num_envs, 6, device=self.device)
        self.applied_wrench_b = torch.zeros(self.num_envs, 6, device=self.device)

        self.metrics["force_mag"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["torque_mag"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["schedule_scale"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Applied torso wrench in base frame: ``[Fx, Fy, Fz, τx, τy, τz]``."""
        return self.applied_wrench_b

    def _schedule_scale(self) -> torch.Tensor:
        return ramp_hold_ramp_scale(self.phase_timer, self.ramp_duration, self.hold_duration)

    def _curriculum_scale(self) -> float:
        """Linear intensity schedule in ``[start, 1]`` over env steps."""
        start = float(self.cfg.curriculum_start_scale)
        if start >= 1.0:
            return 1.0
        steps = float(getattr(self._env, "common_step_counter", 0))
        progress = min(1.0, steps / max(float(self.cfg.curriculum_env_steps), 1.0))
        return start + (1.0 - start) * progress

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.empty(n, device=self.device)
        fx = r.uniform_(-self.cfg.force_xy_n, self.cfg.force_xy_n)
        fy = torch.empty(n, device=self.device).uniform_(-self.cfg.force_xy_n, self.cfg.force_xy_n)
        # Intentional downward-only payload bias (carry-margin DR).
        fz = torch.empty(n, device=self.device).uniform_(self.cfg.force_z_n[0], self.cfg.force_z_n[1])
        tx = torch.empty(n, device=self.device).uniform_(-self.cfg.torque_xy_nm, self.cfg.torque_xy_nm)
        ty = torch.empty(n, device=self.device).uniform_(-self.cfg.torque_xy_nm, self.cfg.torque_xy_nm)
        tz = torch.empty(n, device=self.device).uniform_(-self.cfg.torque_z_nm, self.cfg.torque_z_nm)
        self.target_wrench_b[env_ids, 0] = fx
        self.target_wrench_b[env_ids, 1] = fy
        self.target_wrench_b[env_ids, 2] = fz
        self.target_wrench_b[env_ids, 3] = tx
        self.target_wrench_b[env_ids, 4] = ty
        self.target_wrench_b[env_ids, 5] = tz

        self.ramp_duration[env_ids] = torch.empty(n, device=self.device).uniform_(FORCE_RAMP_S[0], FORCE_RAMP_S[1])
        self.hold_duration[env_ids] = FORCE_HOLD_S
        self.phase_timer[env_ids] = 0.0

    def _update_command(self) -> None:
        self.phase_timer += self._env.step_dt
        scale = self._schedule_scale()

        loop_mask = self.phase_timer >= (2.0 * self.ramp_duration + self.hold_duration + FORCE_ZERO_S)
        if loop_mask.any():
            loop_ids = loop_mask.nonzero(as_tuple=False).flatten()
            self.phase_timer[loop_ids] = 0.0
            self._resample_command(loop_ids)
            scale = self._schedule_scale()

        curriculum = self._curriculum_scale()
        wrench_b = self.target_wrench_b * (scale * curriculum).unsqueeze(-1)
        self.applied_wrench_b = wrench_b

        base_quat = self.robot.data.root_link_quat_w
        force_w = quat_apply(base_quat, wrench_b[:, :3])
        torque_w = quat_apply(base_quat, wrench_b[:, 3:])
        self.robot.write_external_wrench_to_sim(
            force_w.unsqueeze(1),
            torque_w.unsqueeze(1),
            body_ids=[self._torso_body_id],
        )

        self.metrics["force_mag"] = torch.norm(wrench_b[:, :3], dim=-1)
        self.metrics["torque_mag"] = torch.norm(wrench_b[:, 3:], dim=-1)
        self.metrics["schedule_scale"] = scale * curriculum

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class TorsoForceFieldCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    # Horizontal force half-range (Newtons).
    force_xy_n: float = 15.0
    # Downward-only vertical force range (Newtons). Intentional carry bias.
    force_z_n: tuple[float, float] = (-40.0, -5.0)
    torque_xy_nm: float = 8.0
    torque_z_nm: float = 5.0
    curriculum_start_scale: float = 0.3
    curriculum_env_steps: float = 300_000.0

    def build(self, env: ManagerBasedRlEnv) -> TorsoForceFieldCommand:
        return TorsoForceFieldCommand(self, env)
