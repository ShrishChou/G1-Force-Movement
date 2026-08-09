"""Custom reset-mode event terms for this project."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def hold_joints_at_default(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Pin ``joint_pos_target`` to ``default_joint_pos`` for the given joints.

    Needed for any joint excluded from every action term (e.g. legs in the
    arms/torso isolation test): ``Entity.clear_state()`` (called from
    ``scene.reset()``, which runs *before* reset-mode events) zeros
    ``joint_pos_target`` for every joint, including ones no action term
    drives. Without this, the PD controller would target raw joint angle
    0.0 for those joints -- not their default stance -- for the rest of
    the episode. Runs once per reset; nothing else touches these indices
    afterward since no action term routes to them, so the target holds.
    """
    env_ids = resolve_env_ids(env, env_ids)
    asset: "Entity" = env.scene[asset_cfg.name]
    joint_ids = torch.as_tensor(asset_cfg.joint_ids, device=env.device, dtype=torch.long)
    default_pos = asset.data.default_joint_pos[env_ids][:, joint_ids]
    # set_joint_position_target()'s internal indexing assumes at most one of
    # (env_ids, joint_ids) is a non-trivial tensor -- both are here (a
    # subset of resetting envs x a subset of joints), so write directly
    # with an explicit outer-product index instead.
    asset.data.joint_pos_target[env_ids.unsqueeze(-1), joint_ids] = default_pos
