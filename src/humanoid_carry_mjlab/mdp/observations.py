"""Observation helpers for bimanual loco-manipulation."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def _resolve_site_ids(entity: Entity, site_names: tuple[str, ...]) -> list[int]:
    site_ids, _ = entity.find_sites(site_names, preserve_order=True)
    return [int(i) for i in site_ids]


def _site_pos_b(
    env: ManagerBasedRlEnv,
    site_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    site_ids = _resolve_site_ids(asset, (site_name,))
    pos_w = asset.data.site_pos_w[:, site_ids[0], :]
    rel_w = pos_w - asset.data.root_link_pos_w
    return quat_apply_inverse(asset.data.root_link_quat_w, rel_w)


def _site_pos_torso(
    env: ManagerBasedRlEnv,
    site_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Site position relative to `torso_link` (post-waist_yaw/roll/pitch),
    not `root_link_pos_w`/`root_link_quat_w` (pelvis, pre-waist). Unlike
    `_site_pos_b`, this is invariant to waist rotation as well as pelvis/leg
    rotation, since the torso frame itself absorbs all 3 waist joints --
    used to remove the torso-rotation-as-hand-tracking-shortcut incentive
    identified this session (see PLAN_LOG.md, 2026-07-17)."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    site_ids = _resolve_site_ids(asset, (site_name,))
    torso_ids, _ = asset.find_bodies(("torso_link",), preserve_order=True)
    torso_id = int(torso_ids[0])
    pos_w = asset.data.site_pos_w[:, site_ids[0], :]
    torso_pos_w = asset.data.body_link_pos_w[:, torso_id, :]
    torso_quat_w = asset.data.body_link_quat_w[:, torso_id, :]
    rel_w = pos_w - torso_pos_w
    return quat_apply_inverse(torso_quat_w, rel_w)


def _ref_pose(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(ref_pos_w, ref_quat_w) -- the pelvis-or-torso reference frame
    `_site_pos_b`/`_site_pos_torso` use, gated by the hand-pose command
    term's own `torso_relative` field (2026-07-22 frame-consistency fix,
    see PLAN_LOG.md) -- NOT an ambient env var, so this always agrees
    with `target_local`'s own frame choice by construction (both read
    the SAME command term)."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    if term.torso_relative:
        torso_ids, _ = asset.find_bodies(("torso_link",), preserve_order=True)
        torso_id = int(torso_ids[0])
        return asset.data.body_link_pos_w[:, torso_id, :], asset.data.body_link_quat_w[:, torso_id, :]
    return asset.data.root_link_pos_w, asset.data.root_link_quat_w


def hand_pose_command_left(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_pose",
) -> torch.Tensor:
    """Left-hand target in the ACTIVE frame (`term.target_local`, not the
    raw always-pelvis command) -- so the actor observes its target in the
    same frame its own tracking error is computed in."""
    term = env.command_manager.get_term(command_name)
    return term.target_local(0)


def hand_pose_command_right(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_pose",
) -> torch.Tensor:
    """Right-hand target in the ACTIVE frame -- see hand_pose_command_left."""
    term = env.command_manager.get_term(command_name)
    return term.target_local(1)


def _blind_force() -> bool:
    """Blind-force mode: the actor's force/stiffness command channels are zeroed.

    ``hand_wrench`` (``BimanualForceStiffnessCommand``) samples F_cmd and K_cmd
    uniformly at random, INDEPENDENTLY of the force actually applied by
    ``hand_disturbance`` -- measured Pearson r = 0.093 over 200 steps
    (``logs/curric/obs_contract_v1.json``). So in the carry regime these four
    terms are 40 full-scale actor input dims carrying no information about the
    real load. Zeroing them (rather than removing them) preserves the
    observation dimension, so existing checkpoints stay loadable unchanged.
    """
    return os.environ.get("CARRY_BLIND_FORCE", "0") == "1"


def hand_force_command_left(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_wrench",
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    out = cmd[:, :3]
    return torch.zeros_like(out) if _blind_force() else out


def hand_force_command_right(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_wrench",
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    out = cmd[:, 3:6]
    return torch.zeros_like(out) if _blind_force() else out


def hand_stiffness_command_left(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_wrench",
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    out = cmd[:, 6:7]
    return torch.zeros_like(out) if _blind_force() else out


def hand_stiffness_command_right(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_wrench",
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    out = cmd[:, 7:8]
    return torch.zeros_like(out) if _blind_force() else out


def left_hand_pos_b(
    env: ManagerBasedRlEnv,
    site_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    return _site_pos_b(env, site_name, asset_cfg)


def right_hand_pos_b(
    env: ManagerBasedRlEnv,
    site_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    return _site_pos_b(env, site_name, asset_cfg)


def _hand_error(
    env: ManagerBasedRlEnv,
    site_name: str,
    hand_index: int,
    command_name: str = "hand_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """THE single shared hand-tracking-error computation (2026-07-22
    frame-consistency fix, see PLAN_LOG.md) -- every consumer
    (`hand_tracking_error_left/right` below, `rewards.py`'s
    `track_hand_position`/`track_compliant_hand_position`,
    `force_field.py`'s `_observe_hand_tracking` deterministic curriculum
    metric, offline diagnostics) should call this instead of maintaining
    an independent frame computation, so they can never disagree about
    what "hand tracking error" means for a given run.

    Actual hand position and target are both expressed in the SAME
    active frame (pelvis or torso, per the command term's own
    `torso_relative` field) before subtracting -- valid because
    `target_local` (unlike the raw always-pelvis command) is already
    the frame-appropriate value: pelvis-local as originally sampled, or
    the torso-local equivalent computed once at resample time to
    reconstruct the identical world-space point (see
    `BimanualHandPoseCommand._convert_to_torso_frame`). Local-frame
    subtraction here and world-frame subtraction (actual_w - target_w)
    differ only by a rotation, so their NORMS are identical -- this is
    the cheaper, equivalent form, not an approximation.
    """
    term = env.command_manager.get_term(command_name)
    actual_local = (
        _site_pos_torso(env, site_name, asset_cfg) if term.torso_relative else _site_pos_b(env, site_name, asset_cfg)
    )
    target_local = term.target_local(hand_index)
    return actual_local - target_local


def hand_tracking_error_left(
    env: ManagerBasedRlEnv,
    site_name: str,
    command_name: str = "hand_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Current-minus-target left-hand position, in the ACTIVE frame
    (2026-07-21, dual-agent design; 2026-07-22 frame-consistency fix --
    feeds the shared actor observation, matching the same site/command
    computation the `Metrics/hand_pose/error_left_hand` logging metric
    and the reward both use, so all three stay consistent by
    construction, not by convention)."""
    return _hand_error(env, site_name, 0, command_name, asset_cfg)


def hand_tracking_error_right(
    env: ManagerBasedRlEnv,
    site_name: str,
    command_name: str = "hand_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Current-minus-target right-hand position, in the ACTIVE frame --
    see hand_tracking_error_left."""
    return _hand_error(env, site_name, 1, command_name, asset_cfg)


def left_hand_external_force_b(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_disturbance",
) -> torch.Tensor:
    """Privileged sim ground-truth — critic / estimator supervision only."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    return cmd[:, :3]


def right_hand_external_force_b(
    env: ManagerBasedRlEnv,
    command_name: str = "hand_disturbance",
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    return cmd[:, 3:6]


def padded_action_for_estimator(
    env: ManagerBasedRlEnv,
    action_name: str | tuple[str, ...],
    num_total_joints: int,
) -> torch.Tensor:
    """Reconstruct a full ``num_total_joints``-dim action vector for a
    frozen estimator trained against the standard, whole-body action
    layout, when the live action term(s) control only a subset of joints
    (e.g. the arms/torso isolation test, legs excluded or reflex-only).

    ``action_term.target_ids`` gives each controlled joint's index in the
    entity's own full joint ordering -- the same ordering the estimator
    was trained on (the original action term covered every joint in that
    order). Scattering each term's live raw action into a zero tensor at
    those indices reproduces exactly that layout, with untouched (e.g.
    rigidly-held leg) slots at 0.0 -- the correct value for "no commanded
    delta," matching those joints genuinely not moving under RL control.
    This is out-of-distribution-free by construction: the estimator only
    ever saw zero-or-near-zero values in low-variance dims during
    training too (whole-body policies rarely drive legs through large
    deltas at every step), so it isn't being asked to interpret a state
    it never saw the shape of.

    Accepts either a single action term name or a tuple of names (e.g.
    the leg-reflex redesign's separate "joint_pos" + "leg_reflex" terms)
    -- each term's ``raw_action`` (the policy's pre-scale/offset output,
    numerically the same regardless of whether that particular term is
    relative or absolute) is scattered into its own slots independently.
    """
    action_names = (action_name,) if isinstance(action_name, str) else action_name
    padded = None
    for name in action_names:
        term = env.action_manager.get_term(name)
        raw = term.raw_action
        if padded is None:
            padded = torch.zeros(raw.shape[0], num_total_joints, device=raw.device, dtype=raw.dtype)
        padded[:, term.target_ids] = raw
    return padded
