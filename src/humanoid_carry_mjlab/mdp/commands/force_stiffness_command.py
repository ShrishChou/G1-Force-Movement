"""Per-hand force and stiffness commands (Stage 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from humanoid_carry_mjlab.constants import FORCE_CMD_RANGE_N, STIFFNESS_RANGE

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class BimanualForceStiffnessCommand(CommandTerm):
    """Samples ``F_cmd`` and ``K_cmd`` independently for each hand.

    Command layout: ``[F_L(3), F_R(3), K_L, K_R]`` → shape (8,).
    """

    cfg: BimanualForceStiffnessCommandCfg

    def __init__(self, cfg: BimanualForceStiffnessCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.force_stiffness_cmd = torch.zeros(self.num_envs, 8, device=self.device)
        self.metrics["error_force_left"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_force_right"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["stiffness_left"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["stiffness_right"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.force_stiffness_cmd

    @property
    def force_left_cmd(self) -> torch.Tensor:
        return self.force_stiffness_cmd[:, :3]

    @property
    def force_right_cmd(self) -> torch.Tensor:
        return self.force_stiffness_cmd[:, 3:6]

    @property
    def stiffness_left_cmd(self) -> torch.Tensor:
        return self.force_stiffness_cmd[:, 6]

    @property
    def stiffness_right_cmd(self) -> torch.Tensor:
        return self.force_stiffness_cmd[:, 7]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        r = torch.empty(n, device=self.device)

        force_scale = self.cfg.force_range_n
        self.force_stiffness_cmd[env_ids, :3] = torch.empty(n, 3, device=self.device).uniform_(
            -force_scale, force_scale
        )
        self.force_stiffness_cmd[env_ids, 3:6] = torch.empty(n, 3, device=self.device).uniform_(
            -force_scale, force_scale
        )

        # 20% zero-force episodes (ForceControl) for compliant practice.
        zero_mask = torch.rand(n, device=self.device) < self.cfg.zero_force_prob
        zero_ids = env_ids[zero_mask]
        if len(zero_ids) > 0:
            self.force_stiffness_cmd[zero_ids, :6] = 0.0

        k_lo, k_hi = self.cfg.stiffness_range
        log_k = r.uniform_(math.log(k_lo), math.log(k_hi))
        k_left = torch.exp(log_k)
        log_k = r.uniform_(math.log(k_lo), math.log(k_hi))
        k_right = torch.exp(log_k)
        self.force_stiffness_cmd[env_ids, 6] = k_left
        self.force_stiffness_cmd[env_ids, 7] = k_right

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        disturbance = self._env.command_manager.get_term("hand_disturbance")
        if disturbance is None:
            return
        # Log ||F_cmd - F_ext|| so W&B shows how aligned the independent samples are.
        f_ext = disturbance.command  # (N, 6)
        err_l = torch.norm(self.force_stiffness_cmd[:, :3] - f_ext[:, :3], dim=-1)
        err_r = torch.norm(self.force_stiffness_cmd[:, 3:6] - f_ext[:, 3:6], dim=-1)
        self.metrics["error_force_left"] = err_l
        self.metrics["error_force_right"] = err_r
        self.metrics["stiffness_left"] = self.force_stiffness_cmd[:, 6]
        self.metrics["stiffness_right"] = self.force_stiffness_cmd[:, 7]


@dataclass(kw_only=True)
class BimanualForceStiffnessCommandCfg(CommandTermCfg):
    force_range_n: float = FORCE_CMD_RANGE_N
    stiffness_range: tuple[float, float] = STIFFNESS_RANGE
    zero_force_prob: float = 0.2

    def build(self, env: ManagerBasedRlEnv) -> BimanualForceStiffnessCommand:
        return BimanualForceStiffnessCommand(self, env)
