"""Reward terms for bimanual loco-manipulation stages."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

from humanoid_carry_mjlab.mdp.observations import _ref_pose, _resolve_site_ids, _site_pos_b

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")

# Multi-point constellation hand-tracking reward (2026-07-17, per plan
# `elegant-discovering-otter.md`): scores error across several points on
# the end-effector instead of one, so orientation drift (not just position
# drift) shows up as reward penalty. Target points stay fixed in the
# base/torso reference frame; actual points rotate with the hand's real
# current wrist orientation -- this asymmetry is what makes the reward
# orientation-sensitive (rotating both sides by the same orientation would
# cancel out and add nothing over the existing single-point reward). Gated
# by `CARRY_HAND_TRACKING_CONSTELLATION` (default off): off collapses to
# exactly one point at the origin, i.e. provably identical to the
# pre-existing single-point computation.
#
# Target orientation reference (2026-07-17, recalibration): originally
# assumed identity (wrist aligned with torso) -- measured directly on a
# pure-locomotion policy with ZERO hand-reaching training ever (so reward
# can't have biased it) and found this assumption was substantially wrong:
# the genuine kinematic/balance-driven wrist-relative-to-torso orientation
# sits at ~44.6deg (left) / ~48.9deg (right) from identity, not 0, and is
# tight (residual spread <1deg) -- see PLAN_LOG.md. Using measured
# quaternions instead of identity.
_NATURAL_TILT_QUAT = {
    "left": (0.9252040386199951, 0.09222249686717987, 0.36700156331062317, 0.028325483202934265),
    "right": (0.9102718234062195, -0.07847440242767334, 0.40324997901916504, -0.05134575814008713),
}

_CONSTELLATION_OFFSETS_OFF = ((0.0, 0.0, 0.0),)
_CONSTELLATION_OFFSETS_ON = ((0.0, 0.03, 0.0), (0.0, -0.03, 0.0), (0.0, 0.0, 0.03), (0.0, 0.0, -0.03))


def _constellation_offsets(device: torch.device) -> torch.Tensor:
    on = os.environ.get("CARRY_HAND_TRACKING_CONSTELLATION", "0") == "1"
    offsets = _CONSTELLATION_OFFSETS_ON if on else _CONSTELLATION_OFFSETS_OFF
    return torch.tensor(offsets, device=device)


def _constellation_error(
    env: ManagerBasedRlEnv,
    site_name: str,
    wrist_body_name: str,
    target_local: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    natural_tilt_quat: tuple[float, float, float, float],
    command_name: str = "hand_pose",
) -> torch.Tensor:
    """``target_local`` must already be expressed in the frame
    ``command_name``'s term is currently active in (pelvis or torso, per
    its own ``torso_relative`` field) -- callers get this for free by
    passing ``term.target_local(hand_index)`` rather than a raw command
    slice (2026-07-22 frame-consistency fix, see PLAN_LOG.md: the term's
    own resample-time conversion, not a naive frame relabeling, is what
    makes this valid).

    (2026-07-27: `quat_apply`/`quat_mul` used to be imported function-locally
    here; they are now module-level imports -- `torso_relative_orientation_l1`
    needs them too -- so the local import was redundant and was dropped.)"""
    asset: Entity = env.scene[asset_cfg.name]
    site_ids = _resolve_site_ids(asset, (site_name,))
    hand_pos_w = asset.data.site_pos_w[:, site_ids[0], :]
    wrist_ids, _ = asset.find_bodies((wrist_body_name,), preserve_order=True)
    wrist_quat_w = asset.data.body_link_quat_w[:, int(wrist_ids[0]), :]
    ref_pos_w, ref_quat_w = _ref_pose(env, command_name, asset_cfg)
    # x_cmd's own semantics (target hand CENTER position relative to torso)
    # are unchanged -- only the orientation assumed for the surrounding
    # constellation points gets the tilt correction, not the center itself.
    target_hand_pos_w = ref_pos_w + quat_apply(ref_quat_w, target_local)

    offsets = _constellation_offsets(hand_pos_w.device)  # (K, 3)
    k = offsets.shape[0]
    n_env = hand_pos_w.shape[0]
    offsets_b = offsets.unsqueeze(0).expand(n_env, -1, -1).reshape(-1, 3)  # (n_env*K, 3)
    tilt = torch.tensor(natural_tilt_quat, device=hand_pos_w.device).expand(n_env, 4)
    target_orientation_w = quat_mul(ref_quat_w, tilt)
    wrist_quat_rep = wrist_quat_w.repeat_interleave(k, dim=0)
    target_orientation_rep = target_orientation_w.repeat_interleave(k, dim=0)
    actual_pts = hand_pos_w.repeat_interleave(k, dim=0) + quat_apply(wrist_quat_rep, offsets_b)
    target_pts = target_hand_pos_w.repeat_interleave(k, dim=0) + quat_apply(target_orientation_rep, offsets_b)
    err = torch.sum(torch.square(actual_pts - target_pts), dim=-1).view(n_env, k)
    return err.mean(dim=-1)


def joint_vel_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize joint velocities to encourage a calm standing posture."""
    asset: Entity = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_vel), dim=1)


def joint_deviation_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize joint-angle deviation from zero for the given joint subset.

    Phase-5 directional prototype for the waist-rotation-as-hand-tracking-
    shortcut mechanism (see PLAN_LOG.md, 2026-07-17 5-hour runbook): scoped
    to `waist_yaw/roll/pitch_joint` via `asset_cfg.joint_names`, this
    directly discourages the lever identified without touching
    `track_hand_position`'s frame computation.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_pos), dim=1)


def body_orientation_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    projected_gravity = asset.data.projected_gravity_b
    return torch.sum(torch.square(projected_gravity[:, :2]), dim=1)


# ############################################################################
# TODO (2026-07-27) -- PLACEHOLDER, NOT A VALIDATED VALUE. UPDATE BEFORE TRAINING.
#
# `NOMINAL_TORSO_REL_TILT_RAD` is the nominal (natural) torso-to-pelvis tilt
# that `torso_relative_orientation_l1` scores deviations FROM. It is set to 0.0
# purely as a placeholder, which asserts "the natural carry posture holds the
# torso exactly parallel to the pelvis" -- an ASSUMPTION, not a measurement.
# The `_NATURAL_TILT_QUAT` constant above is the cautionary precedent: the
# analogous wrist-to-torso offset was also assumed to be identity and turned
# out to be ~45 deg when finally measured.
#
# Another agent is measuring the empirical nominal torso-to-pelvis tilt of the
# frozen-analytical-upper carry posture right now. REPLACE THE 0.0 BELOW WITH
# THAT MEASURED VALUE BEFORE ANY TRAINING RUN registers this term. Until then
# the term degenerates into a plain |relative tilt| penalty toward a perfectly
# parallel torso, which is exactly the unvalidated bias this parameterisation
# exists to avoid baking in.
# ############################################################################
NOMINAL_TORSO_REL_TILT_RAD = 0.0


def torso_relative_orientation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    nominal_rel_tilt_rad: float = NOMINAL_TORSO_REL_TILT_RAD,
) -> torch.Tensor:
    """L1 penalty on the torso's tilt RELATIVE TO THE PELVIS (2026-07-27).

    ``r = |theta_rel - theta_rel_nominal|``, returned POSITIVE (pair with a
    negative weight, matching this project's penalty convention).

    ``theta_rel`` is the angle between the pelvis "up" axis and the torso "up"
    axis, i.e. the tilt of the relative rotation
    ``q_rel = q_pelvis^-1 * q_torso``:

        theta_rel = atan2(|| (q_rel * e_z)_xy ||, (q_rel * e_z)_z)

    This is deliberately NOT the full relative rotation angle: waist YAW is a
    legitimate reaching/turning DoF (and already has its own dedicated
    `waist_yaw_deviation` penalty in Stage 2), and including it here would turn
    an orientation term into a second, undeclared yaw penalty. The z-axis
    reduction is exactly yaw-invariant.

    It is also NOT a torso-to-WORLD penalty. The previous
    ``body_orientation_l2`` term anchored on ``torso_link`` measured torso tilt
    against GRAVITY, which (i) fires on pure waist articulation even when the
    base is perfectly upright and (ii) reads ~0 when the waist counter-rotates
    a leaning pelvis back to vertical -- i.e. it rewarded exactly the postural
    trade the pelvis-upright objective is supposed to forbid. Anchoring the
    primary orientation penalty on the PELVIS and keeping only this RELATIVE
    torso term as a secondary regulariser separates the two concerns:
    "keep the base upright" and "don't articulate the waist away from its
    natural carry offset".

    ``asset_cfg`` selects the TORSO body (exactly one, e.g.
    ``SceneEntityCfg("robot", body_names=("torso_link",))``); the pelvis side is
    always the asset's root link (``root_link_quat_w``), which for the G1 IS the
    pelvis body.
    """
    asset: Entity = env.scene[asset_cfg.name]
    torso_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    if torso_quat_w.ndim == 3:
        if torso_quat_w.shape[1] != 1:
            raise ValueError(
                "torso_relative_orientation_l1 needs asset_cfg to select EXACTLY one body "
                f"(the torso); got {torso_quat_w.shape[1]}."
            )
        torso_quat_w = torso_quat_w.squeeze(1)
    pelvis_quat_w = asset.data.root_link_quat_w

    # Torso expressed in the pelvis frame.
    quat_rel = quat_mul(quat_conjugate(pelvis_quat_w), torso_quat_w)
    up = torch.zeros_like(pelvis_quat_w[:, :3])
    up[:, 2] = 1.0
    torso_up_in_pelvis = quat_apply(quat_rel, up)
    # atan2 rather than acos: numerically stable near 0 and correct past 90 deg.
    tilt = torch.atan2(torch.norm(torso_up_in_pelvis[:, :2], dim=-1), torso_up_in_pelvis[:, 2])
    return torch.abs(tilt - nominal_rel_tilt_rad)


def body_angular_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    return torch.sum(torch.square(ang_vel), dim=-1).squeeze(-1)


def track_hand_position(
    env: ManagerBasedRlEnv,
    command_name: str,
    site_name: str,
    hand_index: int,
    std: float,
    wrist_body_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Gaussian reward for one hand tracking its position command, in
    whichever frame the command term's own `torso_relative` field
    selects (2026-07-22 frame-consistency fix, see PLAN_LOG.md --
    `term.target_local` is the single shared accessor, not a raw command
    slice, so this always agrees with the actor's own observation of the
    same quantity)."""
    term = env.command_manager.get_term(command_name)
    target = term.target_local(hand_index)
    tilt = _NATURAL_TILT_QUAT["left" if hand_index == 0 else "right"]
    error = _constellation_error(env, site_name, wrist_body_name, target, asset_cfg, tilt, command_name)
    return torch.exp(-error / (std**2))


def _bimanual_hand_errors_sq(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_site_name: str,
    right_site_name: str,
    left_wrist_body_name: str,
    right_wrist_body_name: str,
    asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared helper for bimanual_hand_tracking_mean/worst: squared
    constellation error for each hand against its own target, in whatever
    frame the command term's torso_relative field selects (same
    frame-consistent accessor track_hand_position uses)."""
    term = env.command_manager.get_term(command_name)
    target_l = term.target_local(0)
    target_r = term.target_local(1)
    err_l = _constellation_error(
        env, left_site_name, left_wrist_body_name, target_l, asset_cfg, _NATURAL_TILT_QUAT["left"], command_name
    )
    err_r = _constellation_error(
        env, right_site_name, right_wrist_body_name, target_r, asset_cfg, _NATURAL_TILT_QUAT["right"], command_name
    )
    return err_l, err_r


def bimanual_hand_tracking_mean(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_site_name: str,
    right_site_name: str,
    left_wrist_body_name: str,
    right_wrist_body_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """r_hand-mean = exp(-(e_L^2 + e_R^2) / std^2) -- a SINGLE joint
    exponential over both hands' squared errors (2026-07-24 "combined
    objective" redesign), not two independent per-hand exponentials
    summed (the previous track_left_hand/track_right_hand shape). Paired
    with bimanual_hand_tracking_worst so tracking one hand well can never
    fully mask the other going untracked -- the joint exponent alone
    still lets a very good e_L offset a bad e_R in the SUM, which the
    worst-hand penalty exists specifically to prevent."""
    err_l, err_r = _bimanual_hand_errors_sq(
        env, command_name, left_site_name, right_site_name, left_wrist_body_name, right_wrist_body_name, asset_cfg
    )
    return torch.exp(-(err_l + err_r) / (std**2))


def bimanual_hand_tracking_worst(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_site_name: str,
    right_site_name: str,
    left_wrist_body_name: str,
    right_wrist_body_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """c_hand-max = max(e_L, e_R) -- returns the POSITIVE worst-hand
    distance (meters); pair with a NEGATIVE reward weight, matching this
    project's existing penalty convention (e.g. action_rate_l2_slice)."""
    err_l, err_r = _bimanual_hand_errors_sq(
        env, command_name, left_site_name, right_site_name, left_wrist_body_name, right_wrist_body_name, asset_cfg
    )
    e_l = torch.sqrt(err_l.clamp(min=1e-12))
    e_r = torch.sqrt(err_r.clamp(min=1e-12))
    return torch.maximum(e_l, e_r)


def _analytical_controller(env: ManagerBasedRlEnv):
    controller = getattr(env, "_analytical_upper_controller", None)
    if controller is None:
        raise RuntimeError("lower_hand_support_reward requires an env built through FrozenAnalyticalUpperEnvWrapper.")
    return controller


def lower_hand_support_reward(env: ManagerBasedRlEnv, std: float = 0.2) -> torch.Tensor:
    """Modest reward for the LOWER policy specifically (2026-07-24
    "combined objective" redesign): rewards keeping the frozen analytical
    arm controller's OWN joint-tracking error low, via base/torso
    positioning -- NOT by controlling the arms directly (the arms remain
    fully owned by the frozen controller; this only reads its
    already-computed tracking-error state, `last_arm_tracking_error`). A
    poorly-positioned base pushes the IK controller further from its
    comfortable working range for a fixed Cartesian target, raising this
    error -- this is the causal channel through which the lower policy
    can "move the base and torso in ways that keep both targets
    reachable" without ever seeing or touching the arm joints itself."""
    controller = _analytical_controller(env)
    err = torch.mean(torch.square(controller.last_arm_tracking_error), dim=-1)
    return torch.exp(-err / (std**2))


def track_compliant_hand_position(
    env: ManagerBasedRlEnv,
    pose_command_name: str,
    wrench_command_name: str,
    disturbance_command_name: str,
    site_name: str,
    hand_index: int,
    std: float,
    wrist_body_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Track UniFP-style compliant hand target per hand.

    ``x_target = x_cmd + clamp((F_ext - F_cmd) / K, ±0.12 m)``

    During force-field training ``F_react`` is folded into the simulated
    disturbance wrench, so we set ``F_react = 0``.
    """
    pose_term = env.command_manager.get_term(pose_command_name)
    wrench_cmd = env.command_manager.get_command(wrench_command_name)
    disturbance_cmd = env.command_manager.get_command(disturbance_command_name)
    assert wrench_cmd is not None and disturbance_cmd is not None

    start = 3 * hand_index
    # x_cmd via the shared frame-consistent accessor (2026-07-22 fix) --
    # NOT yet re-derived for the force-driven `delta` below: f_ext/f_cmd
    # are force vectors from a separate command whose own frame
    # convention this fix does not touch, so `delta`'s addition assumes
    # its existing (pelvis-era) convention still applies. Low risk
    # in practice -- this reward term measures ~0 in every run so far
    # (force scale too low to engage it, per this session's own
    # agent_reward_breakdown.py finding) -- but flagged, not silently
    # assumed correct, should this term ever become load-bearing.
    x_cmd = pose_term.target_local(hand_index)
    f_cmd = wrench_cmd[:, start : start + 3]
    if hand_index == 0:
        f_ext = disturbance_cmd[:, :3]
        k_cmd = wrench_cmd[:, 6:7]
    else:
        f_ext = disturbance_cmd[:, 3:6]
        k_cmd = wrench_cmd[:, 7:8]

    f_react = torch.zeros_like(f_ext)
    # Admittance equilibrium: yield to load, oppose commanded interaction force.
    # Clamp so targets stay near the reachable hand workspace (avoids near-zero
    # rewards when F_ext≈20 N and F_cmd≈±40 N independently). Tightened from
    # 0.12 -- that let the compliant target drift far enough from x_cmd,
    # combined with F_cmd's independent ±40N sampling almost never landing
    # near F_ext, that the policy learned to track a force-adjusted target
    # loosely rather than x_cmd precisely (validated: even with F_ext=F_cmd=0,
    # a trained Stage-2 policy showed ~0.20m residual and no response to a
    # changed x_cmd, vs Stage-1's ~0.05m and prompt tracking).
    delta = (f_ext - f_cmd - f_react) / torch.clamp(k_cmd, min=1.0)
    max_delta = 0.05
    delta = torch.clamp(delta, min=-max_delta, max=max_delta)

    # BLIND-MODE CORRECTION (Probe H, 2026-07-27). `delta` is derived from
    # `f_cmd`/`k_cmd`, i.e. the `hand_wrench` command. Under
    # CARRY_BLIND_FORCE=1 those channels are zeroed in the ACTOR OBSERVATION
    # (observations.py `_blind_force`), so the policy cannot see them -- but
    # this reward went on displacing the target by them anyway. Measured
    # consequence in the zero-force Stage-1 config: f_ext = 0 while f_cmd is
    # sampled uniformly to +-40 N/axis against k in [150, 700], so
    # |f_cmd|/k routinely exceeds max_delta and `delta` SATURATES, putting the
    # scored target ~0.0866 m (3 axes x 0.05) away from x_cmd in a direction
    # the actor has no way to observe, resampled every 2-5 s. With these two
    # terms weighted 0.2 each against 0.06 for the raw `track_*_hand` pair,
    # the DOMINANT hand reward was chasing an invisible random target, and it
    # capped at exp(-0.0075/0.0225) = 0.717 even under perfect x_cmd tracking.
    # A compliant target is only a coherent objective when the commanded force
    # is observable; in blind mode it collapses to x_cmd.
    from humanoid_carry_mjlab.mdp.observations import _blind_force

    if _blind_force():
        delta = torch.zeros_like(delta)
    x_target = x_cmd + delta

    tilt = _NATURAL_TILT_QUAT["left" if hand_index == 0 else "right"]
    error = _constellation_error(env, site_name, wrist_body_name, x_target, asset_cfg, tilt, pose_command_name)
    return torch.exp(-error / (std**2))


def track_hand_applied_force(
    env: ManagerBasedRlEnv,
    wrench_command_name: str,
    disturbance_command_name: str,
    hand_index: int,
    std: float,
    curriculum_gate: float = 0.3,
) -> torch.Tensor:
    """Reward matching commanded active force against simulated net wrench.

    ``F_cmd`` is sampled at full deployment range from the start (so early
    obs match late-training / deploy), but the Gaussian match reward is
    gated by the force curriculum: weight ramps from 0 → 1 once
    ``curriculum_scale`` exceeds ``curriculum_gate``. That avoids a long
    stretch of saturated-off near-zero gradients while ``F_ext`` is still
    tiny relative to independent ``F_cmd``.
    """
    wrench_cmd = env.command_manager.get_command(wrench_command_name)
    disturbance_cmd = env.command_manager.get_command(disturbance_command_name)
    assert wrench_cmd is not None and disturbance_cmd is not None

    start = 3 * hand_index
    f_cmd = wrench_cmd[:, start : start + 3]
    f_net = disturbance_cmd[:, :3] if hand_index == 0 else disturbance_cmd[:, 3:6]
    error = torch.sum(torch.square(f_net - f_cmd), dim=-1)
    reward = torch.exp(-error / (std**2))

    disturbance = env.command_manager.get_term(disturbance_command_name)
    if disturbance is not None and hasattr(disturbance, "_curriculum_scale"):
        scale = float(disturbance._curriculum_scale())
        gate = max(0.0, min(1.0, (scale - curriculum_gate) / max(1.0 - curriculum_gate, 1e-6)))
        reward = reward * gate
    return reward


def coupled_hand_separation(
    env: ManagerBasedRlEnv,
    target_separation: float,
    std: float,
    left_site_name: str,
    right_site_name: str,
    disturbance_command_name: str = "hand_disturbance",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Soft kinematic coupling: penalize hand spacing drift during carry loads."""
    disturbance_cmd = env.command_manager.get_command(disturbance_command_name)
    assert disturbance_cmd is not None
    carry_active = disturbance_cmd[:, 2].abs() + disturbance_cmd[:, 5].abs() > 1.0

    left = _site_pos_b(env, left_site_name, asset_cfg)
    right = _site_pos_b(env, right_site_name, asset_cfg)
    separation = torch.norm(right - left, dim=-1)
    error = torch.square(separation - target_separation)
    reward = torch.exp(-error / (std**2))
    return torch.where(carry_active, reward, torch.ones_like(reward))


def bimanual_relative_hand_error(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_site_name: str,
    right_site_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Relative (inter-hand) geometry error -- the replacement for
    ``coupled_hand_separation`` in Architecture B (2026-07-27).

    ``coupled_hand_separation`` scored |p_R - p_L| against a FIXED scalar
    ``target_separation``, and only when a carry load was present
    (``|Fz_L| + |Fz_R| > 1 N``); with no load it returned exactly 1.0 for
    every env, i.e. a constant with zero gradient -- measured identically
    1.0 in all 5 sampled states of the zero-force ArchB config.

    This term instead scores the full 3-D inter-hand VECTOR against the
    COMMANDED inter-hand vector, and is ungated:

        d_meas = p_R - p_L                (both hand sites, active frame)
        d_cmd  = x_cmd_R - x_cmd_L        (both commanded targets, same frame)
        r      = exp(-|d_meas - d_cmd|^2 / std^2)

    Both operands are already known at every step, so the signal is live at
    zero force. It is genuinely a *relative* (bimanual-coordination) signal
    and NOT a second copy of the absolute per-hand tracking reward: any rigid
    translation applied to both hands (or to both commands) cancels exactly in
    the difference, so this term can only be improved by fixing the hands'
    geometry relative to each other. See the positive/negative controls in
    ``logs/deploy/reward_scope_fix.json``.

    Frame: both sides are expressed in whatever frame the ``command_name``
    term's own ``torso_relative`` field selects, via the shared ``_ref_pose``
    accessor -- the same frame-consistency contract ``track_hand_position``
    uses. Since d_meas/d_cmd are differences of two points in one frame, the
    result is invariant to that frame's ORIGIN and depends only on its
    orientation.
    """
    asset: Entity = env.scene[asset_cfg.name]
    left_ids = _resolve_site_ids(asset, (left_site_name,))
    right_ids = _resolve_site_ids(asset, (right_site_name,))
    _, ref_quat_w = _ref_pose(env, command_name, asset_cfg)
    delta_w = asset.data.site_pos_w[:, right_ids[0], :] - asset.data.site_pos_w[:, left_ids[0], :]
    d_meas = quat_apply_inverse(ref_quat_w, delta_w)

    term = env.command_manager.get_term(command_name)
    d_cmd = term.target_local(1) - term.target_local(0)

    error = torch.sum(torch.square(d_meas - d_cmd), dim=-1)
    return torch.exp(-error / (std**2))


def track_compensated_base_velocity(
    env: ManagerBasedRlEnv,
    velocity_command_name: str,
    disturbance_command_name: str,
    damping: float,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """UniFP Eq. 4 base velocity compensation under external hand loads."""
    robot: Entity = env.scene[asset_cfg.name]
    twist = env.command_manager.get_command(velocity_command_name)
    disturbance_cmd = env.command_manager.get_command(disturbance_command_name)
    assert twist is not None and disturbance_cmd is not None

    f_left = disturbance_cmd[:, :3]
    f_right = disturbance_cmd[:, 3:6]
    f_base = f_left + f_right
    # Horizontal components only.
    v_cmd = twist[:, :2]
    v_target = v_cmd + f_base[:, :2] / max(damping, 1.0)
    v_actual = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)[:, :2]
    error = torch.sum(torch.square(v_actual - v_target), dim=-1)
    return torch.exp(-error / (std**2))


def action_rate_l2_slice(env: ManagerBasedRlEnv, action_slice: slice) -> torch.Tensor:
    """Dual-agent design (2026-07-21): per-body-group action-rate penalty.

    `mjlab.envs.mdp.rewards.action_rate_l2` sums over the FULL action
    tensor with no slicing parameter (unlike `joint_pos_limits`, which
    already accepts `asset_cfg.joint_ids` and needs no new function) --
    this is the slice-aware equivalent, restricted to `action_slice`
    (e.g. `LEG_WAIST_SLICE`/`ARM_SLICE` from `rl/residual_actor.py`) so
    each dual-agent reward stream only penalizes its own action rate, not
    the other agent's.
    """
    action = env.action_manager.action[:, action_slice]
    prev_action = env.action_manager.prev_action[:, action_slice]
    return torch.sum(torch.square(action - prev_action), dim=1)
