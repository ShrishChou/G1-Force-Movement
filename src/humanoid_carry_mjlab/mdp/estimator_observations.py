"""Privileged force targets for the estimator auxiliary loss (training only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def hand_force_estimator_target(
    env: ManagerBasedRlEnv,
    disturbance_command_name: str = "hand_disturbance",
) -> torch.Tensor:
    """Ground-truth external wrench on both hands: [F_L(3), F_R(3)]."""
    cmd = env.command_manager.get_command(disturbance_command_name)
    assert cmd is not None
    return cmd
