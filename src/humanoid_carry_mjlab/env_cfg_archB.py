"""Architecture B (Track C, 2026-07-24 user redirect) env cfg.

Retrains the LOWER-body policy (legs+waist) while a FROZEN, deterministic
analytical upper controller (``GlobalIKPostureController``, native
position-actuated arms) drives the arms every step -- see
``rl/analytical_upper_controller.py``/``rl/analytical_upper_env.py``.
Unlike the dual-agent architecture (two independently-trained actors),
there is only ONE trainable action space here (15-dim legs+waist); the
arm slice is filled in by the frozen controller outside the action
manager's own RL action entirely (via
``FrozenAnalyticalUpperEnvWrapper``), so this cfg registers no arm-sliced
action-space reward terms at all -- nothing would ever train against
them, and including them in the summed reward would add noise from arm
behavior the lower policy cannot influence.
"""

from __future__ import annotations

import math
import os
import re
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from humanoid_carry_mjlab import mdp as carry_mdp
from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, LEFT_WRIST_BODY, RIGHT_HAND_SITE, RIGHT_WRIST_BODY
from humanoid_carry_mjlab.env_cfg_stage2 import unitree_g1_force_reactive_flat_env_cfg
from humanoid_carry_mjlab.rl.residual_actor import LEG_WAIST_JOINT_NAMES, LEG_WAIST_SLICE

# Hand-related reward terms registered by _add_force_rewards (env_cfg_stage2.py)
# -- all of these reward an OUTCOME (hand position/force tracking) the lower
# policy only influences INDIRECTLY (via base/torso pose), now that a frozen,
# non-learning controller (not a co-trained agent) drives the arms. Scaled
# down together, not individually re-derived, per instruction: "Include a
# modest hand-error preservation reward... Do not make hand error dominate
# the lower reward." track_base_velocity_comp is NOT in this list -- it is a
# vx/vy/yaw tracking term (the lower policy's own direct objective), not a
# hand-position term, despite living in the same _add_force_rewards function.
_HAND_RELATED_REWARD_TERMS = (
    "track_left_hand",
    "track_right_hand",
    "track_left_hand_compliant",
    "track_right_hand_compliant",
    "track_left_hand_force",
    "track_right_hand_force",
    # `coupled_hand_separation` was in this list until 2026-07-27; it is now
    # unregistered in favour of `relative_hand_geometry` (see
    # `_add_analytical_upper_rewards`), which takes its place here.
    "relative_hand_geometry",
)


# Lean actor contract (2026-07-26). Terms listed here collapse to a SINGLE
# step; the transient-critical terms get strided history instead
# (_ARCHB_STRIDED_TERMS, below).
#
# The empirical audit behind these numbers (875 dims -> 584):
#   command      5->1: only 7.4% of samples changed at lag 4, mean |delta|
#                      0.0028 against a ~2.6 command range. The 12 dropped
#                      dims were a near-exact copy of the current 3.
#   phase        5->1: the history is an exact deterministic rotation of the
#                      current (sin, cos) pair -- zero new information.
#   hand_pose_cmd 5->1: 0.0% change on consecutive steps (resampled on a
#                      multi-second timer, constant in between).
#   hand_force_cmd / hand_stiffness_cmd 5->1: identically zero in blind mode
#                      (CARRY_BLIND_FORCE). Kept as TERMS so the announced-
#                      force mode stays expressible without a shape change;
#                      only the wasted history is dropped.
#
# Everything else carries the fast transient that force inference has to
# read, and gets STRIDED history instead -- see _ARCHB_STRIDED_TERMS.
_ARCHB_SHORT_HISTORY_TERMS = (
    "command",
    "phase",
    "hand_pose_cmd_left",
    "hand_pose_cmd_right",
    "hand_force_cmd_left",
    "hand_force_cmd_right",
    "hand_stiffness_cmd_left",
    "hand_stiffness_cmd_right",
)


# Strided history (2026-07-26). Probe C (logs/deploy/probe_C.json) measured arm
# joint settling at a mean of 30.8 control steps (0.62 s), worst joint 125.75
# steps (2.52 s), fastest 7.4 -- so NONE of the 14 arm joints settles inside the
# 5-step (100 ms) uniform history above: the actor was seeing ~8% of a shoulder
# step response. A uniform 32-step history would cover the transient but push
# the actor back over 3000 dims, undoing the lean contract. These nine
# transient-critical terms therefore switch to 7 LOGARITHMICALLY spaced slots
# [t, t-1, t-2, t-4, t-8, t-16, t-32] -- same order of slot count as the 5 they
# replace, spanning 0.64 s instead of 0.10 s. Mechanism, slot order (newest
# first) and reset semantics: mdp/strided_history.py.
_ARCHB_STRIDED_TERMS = (
    "joint_pos",
    "joint_vel",
    "base_ang_vel",
    "projected_gravity",
    "hand_tracking_error_left",
    "hand_tracking_error_right",
    "analytical_arm_joint_target",
    "arm_joint_torque",
    "previous_lower_action",
)


def _add_analytical_upper_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    """Extend the lower policy's actor observation group with visibility
    into the frozen analytical upper controller, per the user's spec:
    Cartesian hand targets (existing hand_pose_command_left/right terms,
    added by _add_force_observations -- already present, not re-added
    here), Cartesian hand errors (hand_tracking_error_left/right),
    analytical arm joint target + signed arm joint torque (new,
    Architecture-B-specific), and the lower policy's OWN previous action
    (not the full whole-body composed action). Explicitly does NOT add
    true external force -- that stays critic-only
    (left/right_hand_external_force_b, unchanged, in _add_force_observations).

    2026-07-26 lean-contract revision (an empirical redundancy audit
    proved 299 of the previous 875 actor dims were exactly zero or exactly
    reconstructable from other dims of the same vector). All of it is
    scoped HERE, in the Architecture B builder -- Stage-1 and the
    monolithic Stage-2 defaults are untouched so their historical numbers
    stay reproducible.
    """
    history = int(os.environ.get("CARRY_ARCHB_HISTORY", "5"))
    actor = cfg.observations["actor"]
    # Per-term history requires the GROUP length to be None: mjlab's
    # ObservationManager._prepare_terms overwrites term_cfg.history_length
    # with group_cfg.history_length whenever the latter is not None
    # (observation_manager.py:438-440). With it None, each term's own
    # history_length/flatten_history_dim are honoured -- verified directly
    # against the built manager's per-term dims.
    actor.history_length = None
    actor.flatten_history_dim = True

    actor.terms["hand_tracking_error_left"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_left,
        params={"site_name": LEFT_HAND_SITE, "command_name": "hand_pose"},
    )
    actor.terms["hand_tracking_error_right"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_right,
        params={"site_name": RIGHT_HAND_SITE, "command_name": "hand_pose"},
    )

    # (A) DROP the generic whole-body `actions` term (was 145 dims).
    # Measured exactly redundant against terms that remain in the same
    # vector: its 15-dim lower slice is bit-identical to
    # `previous_lower_action` (max abs diff 0.0, r = 1.000), and its
    # 14-dim arm slice is an exact clamped affine image of
    # `analytical_arm_joint_target` (max abs diff 0.0). Nothing is lost.
    # This supersedes the old "keep it so the actor-obs prefix stays
    # byte-identical to model_3200" argument -- the lean contract changes
    # the layout anyway, so prefix-preserving checkpoint transfer is no
    # longer available and the redundancy is no longer worth paying for.
    # `composed_action_original_arm_norm` (Track 1.1) is consequently no
    # longer registered on the actor; it stays in mdp/ for the legacy path.
    actor.terms.pop("actions", None)

    actor.terms["analytical_arm_joint_target"] = ObservationTermCfg(func=carry_mdp.analytical_arm_joint_target)

    # (B) DROP `analytical_arm_tracking_error` (was 70 dims). Measured to
    # equal `analytical_arm_joint_target[t] - q_arm[t-1]` exactly (residual
    # max 0.0, RMS 0.0) -- both operands are already in this same vector
    # (analytical_arm_joint_target and the joint_pos history), so the term
    # is a linear function of dims the policy already receives.
    actor.terms.pop("analytical_arm_tracking_error", None)

    # (C) REPLACE `analytical_arm_saturation` (unsigned |tau|/tau_lim
    # clamped to [0, 1]; 99.95% of measured samples fell below 0.5, and it
    # discarded the sign) with the SIGNED normalization of the exact same
    # actuator_force source. Signed joint torque is the most direct
    # deployable proprioceptive proxy for an external hand load -- the one
    # force-bearing signal the old contract was missing -- and it is
    # readable on the real G1 via the joint current estimate, so it does
    # not violate the actor's deployability constraint.
    actor.terms.pop("analytical_arm_saturation", None)
    actor.terms["arm_joint_torque"] = ObservationTermCfg(func=carry_mdp.arm_joint_torque)

    actor.terms["previous_lower_action"] = ObservationTermCfg(func=carry_mdp.previous_lower_action)

    # (D)/(E) below mutate term cfgs in place. The base velocity cfg builds
    # its critic dict as ``{**actor_terms}``, so actor and critic share the
    # SAME ObservationTermCfg objects -- deep-copy every actor term first so
    # the per-term history and the joint_vel noise change cannot leak into
    # the critic (or into the env-var-gated ``actor_base`` snapshot).
    actor.terms = {name: deepcopy(term) for name, term in actor.terms.items()}

    # (E) joint_vel observation noise. mjlab's velocity base cfg ships
    # Unoise(-1.5, 1.5) -> sigma = 0.866 rad/s, measured against a
    # per-joint SIGNAL sigma of only 0.16-1.39 rad/s in this env: SNR < 1
    # for 20 of the 29 joints, i.e. the velocity channel was mostly noise
    # exactly where the force transient lives. 0.15 is a hardware-plausible
    # encoder-differentiation level (sigma 0.087 rad/s). joint_pos noise is
    # deliberately NOT touched (already fine: sigma 0.0058 vs a per-joint
    # signal sigma of 0.044-0.252). Overridden here, not in the shared
    # Stage-2 helper, so legacy runs keep the old noise level.
    if "joint_vel" in actor.terms:
        actor.terms["joint_vel"].noise = Unoise(n_min=-0.15, n_max=0.15)

    # (D) Per-term history. See _ARCHB_SHORT_HISTORY_TERMS for the measured
    # justification of each 5 -> 1 reduction, and _ARCHB_STRIDED_TERMS for the
    # 5 -> strided-7 upgrade of the transient-critical terms. Any term in
    # neither list keeps the legacy uniform `history` (CARRY_ARCHB_HISTORY),
    # which today is an empty set -- the assertion below keeps it that way
    # rather than letting a renamed term silently fall back.
    missing = [n for n in _ARCHB_STRIDED_TERMS if n not in actor.terms]
    if missing:
        raise ValueError(f"strided history configured for absent actor terms: {missing}")
    for name, term in actor.terms.items():
        if name in _ARCHB_SHORT_HISTORY_TERMS:
            term.history_length = 1
            term.flatten_history_dim = True
        elif name in _ARCHB_STRIDED_TERMS:
            carry_mdp.make_strided_history(term)
        else:
            term.history_length = history
            term.flatten_history_dim = True


def _add_balance_critic_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    """Privileged dynamic-balance signals (Track C, 2026-07-24 user
    request) -- CRITIC ONLY, never the actor. True external hand wrench
    (left/right_hand_external_force_b) is ALREADY critic-only via
    _add_force_observations; not re-added here."""
    critic = cfg.observations["critic"]
    critic.terms["zmp_position"] = ObservationTermCfg(func=carry_mdp.zmp_position)
    critic.terms["zmp_margin"] = ObservationTermCfg(func=carry_mdp.zmp_margin)
    critic.terms["capture_point_position"] = ObservationTermCfg(func=carry_mdp.capture_point_position)
    critic.terms["capture_point_margin"] = ObservationTermCfg(func=carry_mdp.capture_point_margin)
    critic.terms["com_position"] = ObservationTermCfg(func=carry_mdp.com_position)
    critic.terms["com_velocity"] = ObservationTermCfg(func=carry_mdp.com_velocity)
    critic.terms["centroidal_linear_momentum"] = ObservationTermCfg(func=carry_mdp.centroidal_linear_momentum)
    critic.terms["centroidal_angular_momentum"] = ObservationTermCfg(func=carry_mdp.centroidal_angular_momentum)
    critic.terms["foot_contact_state"] = ObservationTermCfg(func=carry_mdp.foot_contact_state)
    critic.terms["foot_vertical_grf"] = ObservationTermCfg(func=carry_mdp.foot_vertical_grf)
    critic.terms["support_phase"] = ObservationTermCfg(func=carry_mdp.support_phase_onehot)


def _add_analytical_upper_critic_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    """Analytical-controller state for the CRITIC (2026-07-26 lean-contract
    revision). The critic previously saw NONE of it, even though its value
    estimate has to explain returns that depend directly on what the frozen
    upper controller is doing. Deployability does not constrain the critic,
    but these four are all actor-visible signals anyway -- the point is
    parity, not extra privilege. Registered unconditionally (unlike
    _add_balance_critic_observations, which is opt-in) because it mirrors
    terms the actor always has.

    Note the critic group runs at history_length=1 (set in
    _add_force_observations), so these add 14 + 3 + 3 + 14 = 34 dims.
    """
    critic = cfg.observations["critic"]
    critic.terms["analytical_arm_joint_target"] = ObservationTermCfg(func=carry_mdp.analytical_arm_joint_target)
    critic.terms["hand_tracking_error_left"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_left,
        params={"site_name": LEFT_HAND_SITE, "command_name": "hand_pose"},
    )
    critic.terms["hand_tracking_error_right"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_right,
        params={"site_name": RIGHT_HAND_SITE, "command_name": "hand_pose"},
    )
    critic.terms["arm_joint_torque"] = ObservationTermCfg(func=carry_mdp.arm_joint_torque)


# Joint-scope restriction (2026-07-27). `pose`, `stand_still` and
# `joint_acc_l2` are inherited from g1_base's velocity base cfg
# (velocity_env_cfg.py:295/319/363) and span ALL 29 joints. In Architecture B
# the lower actor controls only ids 0..14 (LEG_WAIST_SLICE); ids 15..28 are
# driven by the frozen analytical controller and the policy cannot influence
# them at all, so any arm contribution to these three terms is pure
# non-stationary noise in the return.
#
# MEASURED before the fix (perturbing ONLY the 14 arm joints by +0.10 rad):
#   pose        1.0 -> 0.1450   (weighted swing -0.0171/step, LARGER than any
#                                intentional balance term at +0.0027/step)
#   stand_still 0.0 -> 0.1400
#   arms are 23.8% of `pose`'s exponent, 23.8% of `stand_still`'s sum and
#   35.7% of `joint_acc_l2`'s sum.
#
# Fixed by OVERRIDING each term's `asset_cfg` here rather than re-registering
# project-local sliced wrappers, because all three upstream implementations
# already index by `asset_cfg.joint_ids`:
#   * `stand_still`  -- `joint_pos[:, joint_ids]`  (locomotion mdp/rewards.py:397)
#   * `joint_acc_l2` -- `joint_acc[:, joint_ids]`, and `joint_acc` is ALREADY
#     reduced out of nv-space by `qacc[:, indexing.joint_v_adr]`
#     (mjlab entity/data.py:379-381), so joint_ids is the correct index space
#     here -- this is NOT the `qfrc_bias`-style nv(35)-vs-nq(36) trap, which
#     only bites code touching qacc/qvel/qfrc directly.
#   * `pose` (`variable_posture`) -- `joint_pos[:, joint_ids]` in `__call__`,
#     with per-joint stds resolved from `asset_cfg.joint_names` in `__init__`
#     (which runs AFTER `SceneEntityCfg.resolve`, see manager_base.py:141-147).
# A wrapper would duplicate upstream code into a second maintenance site and
# buy nothing. The only extra work the config route needs is rebuilding
# `pose`'s three per-joint std dicts (below) -- a wrapper would need that too.
_LOWER_JOINT_IDS = list(range(LEG_WAIST_SLICE.start, LEG_WAIST_SLICE.stop))
_LOWER_JOINT_NAMES = tuple(f"{name}_joint" for name in LEG_WAIST_JOINT_NAMES)
_LOWER_SCOPED_JOINT_REWARD_TERMS = ("pose", "stand_still", "joint_acc_l2")


def _lower_std_dict(std: dict[str, float]) -> dict[str, float]:
    """Re-key one of `pose`'s per-joint std dicts onto the 15 lower joints.

    `variable_posture.__init__` calls `resolve_matching_names_values`, which
    raises if ANY key fails to match (so the arm patterns must go) and returns
    one value per MATCHED joint name (so every one of the 15 lower joints must
    still be covered, or the std tensor would be shorter than the 15-column
    `joint_pos` slice and broadcast wrongly instead of erroring). Keying the
    result on the 15 exact joint names satisfies both by construction, and
    preserves each joint's original value exactly -- no pattern is reweighted.
    """
    out: dict[str, float] = {}
    for name in _LOWER_JOINT_NAMES:
        matches = [value for pattern, value in std.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f"`pose` std dict must map {name!r} to exactly one value, got {len(matches)}: {std}")
        out[name] = matches[0]
    return out


def _restrict_joint_terms_to_lower(cfg: ManagerBasedRlEnvCfg) -> None:
    """Scope `pose`/`stand_still`/`joint_acc_l2` to the 15 controlled joints.

    Deep-copies each term cfg (and its params) before mutating: the base
    velocity cfg is a factory, but `_resolve_common_term_cfg` also REPLACES
    `RewardTermCfg.func` with a constructed instance for class-based terms
    like `variable_posture`, so sharing a cfg object across two envs is never
    safe. Scoped to the Architecture B builder only -- Stage-1 and the
    monolithic Stage-2 configs keep the whole-body versions so their
    historical numbers stay reproducible.
    """
    missing = [name for name in _LOWER_SCOPED_JOINT_REWARD_TERMS if name not in cfg.rewards]
    if missing:
        raise ValueError(f"expected whole-body joint reward terms absent from the base cfg: {missing}")

    for name in _LOWER_SCOPED_JOINT_REWARD_TERMS:
        term = deepcopy(cfg.rewards[name])
        term.params = dict(term.params)
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_ids=list(_LOWER_JOINT_IDS))
        if name == "pose":
            for key in ("std_standing", "std_walking", "std_running"):
                term.params[key] = _lower_std_dict(term.params[key])
        cfg.rewards[name] = term


# Dead-term removal (2026-07-27).
#
# (a) `track_left_hand_force`/`track_right_hand_force` multiply their Gaussian
#     match reward by `clamp((curriculum_scale - gate) / (1 - gate), 0, 1)`
#     (mdp/rewards.py `track_hand_applied_force`), which is identically 0
#     whenever `curriculum_scale <= gate` (default gate 0.3). Under
#     `curriculum_gate_mode="fixed"` the scale is pinned to
#     `curriculum_start_scale` FOREVER (force_field.py:425-426), so with the
#     ArchB default (`train_analytical_upper.py`: mode `fixed`, start 0.0) both
#     terms are provably dead for the whole run -- unregistered below.
#     Under the `falls`/`steps` modes the scale CAN rise past the gate later in
#     the same run, so they stay registered there and the in-term gate keeps
#     doing its job: the terms come back automatically, with no config change.
_FORCE_TRACK_TERMS = ("track_left_hand_force", "track_right_hand_force")


def _force_track_terms_are_dead() -> bool:
    """True iff the force-match gate is provably 0 for the entire run."""
    mode = os.environ.get("CARRY_FORCE_CURRICULUM_MODE", "falls")
    if mode != "fixed":
        return False
    start = float(os.environ.get("CARRY_FORCE_CURRICULUM_START", "0.0"))
    gate = float(os.environ.get("CARRY_FORCE_TRACK_CURRICULUM_GATE", "0.3"))
    return start <= gate


def _add_analytical_upper_rewards(cfg: ManagerBasedRlEnvCfg, hand_scale: float | None = None) -> None:
    """Reward wiring for Architecture B's single lower-body agent.

    Action-rate/joint-limit terms scoped to LEG_WAIST_SLICE only (reusing
    the same sliced-reward helpers the dual-agent path already validated,
    carry_mdp.action_rate_l2_slice/joint_pos_limits) -- no arm-sliced
    counterpart registered, since nothing trains against it.

    Hand-related reward terms (see _HAND_RELATED_REWARD_TERMS) scaled by
    `hand_scale` -- defaults to CARRY_ARCHB_HAND_REWARD_SCALE (0.2, a
    MODEST fraction) for the no_balance_shaping/zmp_only/zmp_cp_roll modes
    ("preservation only, not
    dominant") ablation, but `build_analytical_upper_env_cfg` passes 1.0
    explicitly for balance_reward_mode="balance_gated_hand_priority" (2026-07-24 redesign:
    hand tracking becomes a MAJOR objective again, see
    _add_combined_hand_rewards).
    """
    action_rate_weight = cfg.rewards["action_rate_l2"].weight if "action_rate_l2" in cfg.rewards else -0.05
    cfg.rewards.pop("action_rate_l2", None)
    cfg.rewards["lower_action_rate"] = RewardTermCfg(
        func=carry_mdp.action_rate_l2_slice,
        weight=action_rate_weight,
        params={"action_slice": LEG_WAIST_SLICE},
    )

    joint_limit_weight = cfg.rewards["joint_pos_limits"].weight if "joint_pos_limits" in cfg.rewards else -10.0
    cfg.rewards.pop("joint_pos_limits", None)
    cfg.rewards["joint_pos_limits_legs_waist"] = RewardTermCfg(
        func=carry_mdp.joint_pos_limits,
        weight=joint_limit_weight,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_ids=list(range(LEG_WAIST_SLICE.start, LEG_WAIST_SLICE.stop)))
        },
    )

    _restrict_joint_terms_to_lower(cfg)

    # (a) Provably-dead force-match terms -- see `_force_track_terms_are_dead`.
    if _force_track_terms_are_dead():
        for name in _FORCE_TRACK_TERMS:
            cfg.rewards.pop(name, None)

    if hand_scale is None:
        hand_scale = float(os.environ.get("CARRY_ARCHB_HAND_REWARD_SCALE", "0.2"))

    # (b) `coupled_hand_separation` -> `relative_hand_geometry`. The old term
    # measured identically 1.0 in all 5 sampled zero-force states (its carry
    # gate needs |Fz_L| + |Fz_R| > 1 N), i.e. a constant +0.0012/step with zero
    # gradient. Replaced with a real bimanual-coordination signal that is live
    # at zero force: the error between the MEASURED and the COMMANDED
    # inter-hand vector (mdp/rewards.py `bimanual_relative_hand_error`).
    # The registered weight is carried over unchanged (0.3 pre-scale, 0.06
    # after the 0.2 hand scale -> at most 0.0012/step at step_dt=0.02), so the
    # reward-magnitude balance measured for this config is unaffected -- only
    # the gradient is new. Registered BEFORE the hand-scale loop so it is
    # scaled with the rest of the hand family.
    old_separation = cfg.rewards.pop("coupled_hand_separation", None)
    if old_separation is not None:
        cfg.rewards["relative_hand_geometry"] = RewardTermCfg(
            func=carry_mdp.bimanual_relative_hand_error,
            weight=old_separation.weight,
            params={
                "command_name": "hand_pose",
                "left_site_name": LEFT_HAND_SITE,
                "right_site_name": RIGHT_HAND_SITE,
                "std": float(old_separation.params["std"]),
            },
        )

    for name in _HAND_RELATED_REWARD_TERMS:
        if name in cfg.rewards:
            cfg.rewards[name].weight *= hand_scale


# ===========================================================================
# Orientation split: pelvis primary + torso-RELATIVE secondary (2026-07-27).
#
# WHAT WAS WRONG. `body_orientation_l2` is inherited from the shared velocity
# base cfg at weight -1.0, and `g1_base/env_cfg.py:129` re-anchors its
# `asset_cfg` onto `torso_link`. Measured properties of that as-configured term:
#   * It has NO constant frame offset -- the pelvis -> waist_yaw -> waist_roll
#     -> torso_link MJCF chain is all-identity quats -- so it does read exactly
#     0 for an upright robot, and is not simply mis-zeroed.
#   * BUT it fires on PURE WAIST ARTICULATION with a perfectly upright base, and
#     it does NOT fire when the waist counter-rotates a pelvis lean back to
#     vertical. It is an undeclared waist-pitch penalty that actively tolerates
#     the one posture (leaning base, compensating waist) a "stay upright"
#     objective is meant to forbid. Both halves are measured, not argued:
#     logs/deploy/orientation_hand_kernel.json states (ii) and (iii).
#
# COMMUNITY REFERENCE. 5/5 established G1 repos penalise PELVIS/root
# orientation at -1.0..-1.5 (IsaacLab 7.8k stars, unitree_rl_gym 3.5k, ASAP
# 2.1k, OpenHomie 595, FALCON 408). Only FALCON adds a torso term at all, and it
# adds it ADDITIVELY, in L1, at a lower weight -- never as the sole anchor.
#
# THE SPLIT. Primary = pelvis flat-orientation L2 at -1.0 (registered under a
# NEW key, `pelvis_orientation_l2`, deliberately: keeping the old name for a
# term whose anchor body changed would silently make new W&B curves
# incomparable to every historical `Rewards/body_orientation_l2` curve).
# Secondary = `torso_relative_orientation_l1` at -0.2, penalising torso-to-
# PELVIS relative tilt away from a nominal offset -- NOT torso-to-world. The
# torso is therefore still supervised; only the frame it is supervised in
# changed. `body_ang_vel` keeps its own `torso_link` anchor (a velocity term,
# not an orientation term -- out of scope for this change).
_PELVIS_ORIENTATION_WEIGHT = -1.0
# Start value inside the approved -0.1..-0.3 band. Deliberately a module
# constant: this is the first number to re-tune if the waist ends up either
# rigid (too negative) or free-floating (too close to 0).
_TORSO_RELATIVE_ORIENTATION_WEIGHT = -0.2
# The nominal relative tilt itself lives with the reward function
# (`carry_mdp.NOMINAL_TORSO_REL_TILT_RAD`) and is currently a 0.0 PLACEHOLDER
# awaiting an empirical measurement -- see the TODO block there.
_PELVIS_BODY = ("pelvis",)
_TORSO_BODY = ("torso_link",)


def _apply_orientation_split(cfg: ManagerBasedRlEnvCfg) -> None:
    """Re-anchor the primary orientation penalty on the pelvis and add the
    torso-relative secondary term. See the block comment above.

    Registers fresh `RewardTermCfg`/`SceneEntityCfg` objects rather than mutating
    the inherited ones: the base velocity cfg shares term objects, and
    `_resolve_common_term_cfg` replaces `.func` in place for class-based terms,
    so in-place mutation can leak across envs built in the same process.
    """
    old = cfg.rewards.get("body_orientation_l2")
    if old is None:
        raise ValueError("expected inherited `body_orientation_l2` reward term to re-anchor onto the pelvis.")
    if float(old.weight) != _PELVIS_ORIENTATION_WEIGHT:
        raise ValueError(
            "inherited `body_orientation_l2` weight drifted from the value this split was calibrated "
            f"against ({_PELVIS_ORIENTATION_WEIGHT}); got {old.weight}. Re-derive the split rather than "
            "silently changing the orientation magnitude."
        )
    orientation_func = old.func
    cfg.rewards.pop("body_orientation_l2", None)

    cfg.rewards["pelvis_orientation_l2"] = RewardTermCfg(
        func=orientation_func,
        weight=_PELVIS_ORIENTATION_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=_PELVIS_BODY)},
    )
    cfg.rewards["torso_relative_orientation_l1"] = RewardTermCfg(
        func=carry_mdp.torso_relative_orientation_l1,
        weight=_TORSO_RELATIVE_ORIENTATION_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=_TORSO_BODY),
            "nominal_rel_tilt_rad": carry_mdp.NOMINAL_TORSO_REL_TILT_RAD,
        },
    )


# ===========================================================================
# Hand Cartesian kernel softening (2026-07-27).
#
# The inherited per-hand std is 0.15 m -- exp(-e^2/0.0225). ASAP's Cartesian
# body-tracking kernel has an effective sigma of ~0.30 m, so ours is ~4x
# sharper. The 10-20 cm band it punishes hardest is dominated by IK residual,
# arm servo error and force compliance -- error the LOWER policy cannot control
# at all in Architecture B, since the arms are driven by a frozen analytical
# controller. A sharp kernel there is pure noise in the return, not signal.
#
# THE EVALUATOR IS NOT TOUCHED. This softens the REWARD kernel only; evaluation
# stays strict. Verified by audit (logs/deploy/orientation_hand_kernel.json,
# `evaluator_threshold_audit`): nothing under eval/ imports `_HAND_TRACK_STD*`
# or reads a reward term's `std` as a success threshold, and the only
# hand-error eval gate in the tree -- `GATE_HAND_ERR_MAX = 0.25` in
# eval/archB_gate_analysis.py -- is unchanged. (The 0.07 m criterion quoted in
# the approval is not present as a literal anywhere in this tree; wherever it is
# enforced, it is not enforced off a reward std.)
_HAND_TRACK_STD_SOFT = 0.28
_HAND_TRACK_STD_LEGACY = 0.15
# Per-hand Cartesian trackers: one squared error in the exponent each.
_SOFTENED_HAND_STD_TERMS = (
    "track_left_hand",
    "track_right_hand",
    "track_left_hand_compliant",
    "track_right_hand_compliant",
)
# `bimanual_hand_mean` sums BOTH hands' squared errors in ONE exponent, so it
# needs sqrt(2) * the per-hand std to keep the same per-hand sensitivity (the
# same reasoning that produced _BIMANUAL_HAND_STD = sqrt(2) * 0.15 below).
# Only registered in the balance_gated_hand_priority mode, so under the
# zmp_cp_roll scope this is a no-op today -- handled anyway so the two stds
# cannot silently desynchronise if the softening is widened to that mode.
_SOFTENED_BIMANUAL_STD_TERMS = ("bimanual_hand_mean",)


def _soften_hand_tracking_kernel(cfg: ManagerBasedRlEnvCfg) -> None:
    """Widen the hand Cartesian Gaussian kernel from 0.15 m to 0.28 m.

    Deep-copies each term cfg before mutating (`params` too), for the same
    shared-object reason as `_apply_orientation_split`.
    """
    bimanual_soft = math.sqrt(2.0) * _HAND_TRACK_STD_SOFT
    for name in _SOFTENED_HAND_STD_TERMS + _SOFTENED_BIMANUAL_STD_TERMS:
        term = cfg.rewards.get(name)
        if term is None:
            continue
        bimanual = name in _SOFTENED_BIMANUAL_STD_TERMS
        expected_old = math.sqrt(2.0) * _HAND_TRACK_STD_LEGACY if bimanual else _HAND_TRACK_STD_LEGACY
        old_std = float(term.params["std"])
        if abs(old_std - expected_old) > 1e-3:
            raise ValueError(
                f"reward term {name!r} std drifted from the {expected_old:.4f} this softening was "
                f"derived against (found {old_std}); re-derive rather than silently overwriting."
            )
        new_std = bimanual_soft if bimanual else _HAND_TRACK_STD_SOFT
        term = deepcopy(term)
        term.params = dict(term.params)
        term.params["std"] = new_std
        cfg.rewards[name] = term


# Modest weights (Track C ablation §C/§D, 2026-07-24) -- deliberately
# small relative to the base env's own locomotion/hand-tracking terms
# (e.g. track_base_velocity_comp=1.0, is_terminated=-200.0), per
# instruction ("modest terms", not a large generic centering reward).
_ZMP_MARGIN_WEIGHT = 0.15
_CAPTURE_POINT_MARGIN_WEIGHT = 0.15
_SIGNED_ROLL_WEIGHT = 0.10
_FOOT_LOAD_SYMMETRY_WEIGHT = 0.10

# "Combined objective" weights (2026-07-24 user redirect). These are
# CALIBRATED AGAINST A MEASURED SMOKE TEST, not guessed -- the first
# attempt (roll -20.0 / roll_bias -10.0 / hand_mean 1.5 @ std 0.15)
# measured a balance subtotal of 28.8% of total reward magnitude with
# roll_penalty alone at 24.8%, against a hand subtotal of just 4.3%:
# the exact inversion of the spec's "do not let balance rewards dominate
# total return" / "hand tracking and locomotion should remain major
# objectives", and it destabilized the resumed policy (fell_over 1.0
# within 30 iterations). See PLAN_LOG.md's 2026-07-24 combined-mode
# calibration entry. Two fixes:
#
# 1. Roll weights cut ~10x. phi^2 in RADIANS is a small number, but -20.0
#    against it still dominated everything else; the old exp-kernel
#    signed_roll_reward it replaces contributed only ~2.5%.
# 2. _BIMANUAL_HAND_STD is sqrt(2) * the per-hand 0.15 rather than 0.15
#    itself. The JOINT exponential exp(-(e_L^2+e_R^2)/std^2) sums BOTH
#    squared errors, so reusing the per-hand std doubles the exponent and
#    lands the term at exp(-4.3) ~ 0.014 -- saturated near-dead, giving
#    almost no gradient at the frozen controller's own ~0.22m baseline
#    hand error. Scaling std by sqrt(2) restores the same per-hand
#    sensitivity the single-hand terms had (exp(-2.15) ~ 0.116).
#
# Re-measure with extract_reward_breakdown.py after ANY change here --
# the target is balance subtotal 5-10% AND hand subtotal clearly larger.
_ZMP_MARGIN_WEIGHT_V2 = 0.15
_CAPTURE_POINT_MARGIN_WEIGHT_V2 = 0.15
_ROLL_PENALTY_WEIGHT = -2.0
_ROLL_BIAS_PENALTY_WEIGHT = -3.0
_FOOT_LOAD_SYMMETRY_WEIGHT_V2 = 0.10
_HAND_MEAN_WEIGHT = 6.0
_HAND_WORST_WEIGHT = -1.0
_LOWER_HAND_SUPPORT_WEIGHT = 0.30
# sqrt(2) * the per-hand 0.15 -- see the calibration note above for why
# reusing 0.15 directly saturates the joint exponential.
_BIMANUAL_HAND_STD = 0.212


def _add_combined_hand_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """The "combined objective" redesign's hand-tracking terms
    (2026-07-24 user redirect): hand tracking is a MAJOR objective again
    (not the modest, preservation-only role _HAND_RELATED_REWARD_TERMS
    played under the non-combined modes), via a JOINT bimanual formulation --
    r_hand-mean = exp(-(e_L^2+e_R^2)/std^2) plus a worst-hand penalty
    c_hand-max*max(e_L,e_R), so tracking one hand accurately can never
    mask the other going untracked. Replaces the raw per-hand
    track_left_hand/track_right_hand terms (independent-sum shape) --
    track_*_compliant and relative_hand_geometry are left alone (a
    different mechanism -- force admittance / inter-hand geometry -- not
    covered by this redesign; already unscaled since the caller passes
    hand_scale=1.0 for this mode). Also adds a modest lower-body hand-support reward so the
    lower policy has a direct incentive to keep both targets reachable
    via base/torso positioning, without ever controlling the arms."""
    cfg.rewards.pop("track_left_hand", None)
    cfg.rewards.pop("track_right_hand", None)

    hand_std = float(os.environ.get("CARRY_ARCHB_BIMANUAL_HAND_STD", str(_BIMANUAL_HAND_STD)))
    bimanual_params = {
        "command_name": "hand_pose",
        "left_site_name": LEFT_HAND_SITE,
        "right_site_name": RIGHT_HAND_SITE,
        "left_wrist_body_name": LEFT_WRIST_BODY,
        "right_wrist_body_name": RIGHT_WRIST_BODY,
    }
    cfg.rewards["bimanual_hand_mean"] = RewardTermCfg(
        func=carry_mdp.bimanual_hand_tracking_mean,
        weight=_HAND_MEAN_WEIGHT,
        params={**bimanual_params, "std": hand_std},
    )
    cfg.rewards["bimanual_hand_worst"] = RewardTermCfg(
        func=carry_mdp.bimanual_hand_tracking_worst,
        weight=_HAND_WORST_WEIGHT,
        params=bimanual_params,
    )
    cfg.rewards["lower_hand_support"] = RewardTermCfg(
        func=carry_mdp.lower_hand_support_reward, weight=_LOWER_HAND_SUPPORT_WEIGHT
    )


def _add_balance_reward_terms(cfg: ManagerBasedRlEnvCfg, mode: str) -> None:
    """`mode`: "no_balance_shaping" (no balance reward terms at all),
    "zmp_only" (ZMP-margin reward alone), "zmp_cp_roll" (ZMP margin +
    capture-point margin + signed roll + foot-load symmetry -- the name is a
    shorthand for that 4-term set), "balance_gated_hand_priority" (the
    2026-07-24 combined objective: constraint-style ZMP/CP margin +
    quadratic roll penalty + roll-bias EMA penalty + load symmetry, all
    upweighted near instability via `_safety_multiplier` -- see
    mdp/balance_rewards.py's "Combined objective" section). Requires
    include_balance_observations=True (the critic-only signals these
    terms read from `env._balance_computer` must exist).

    These modes were previously labelled Ablation A/B ("none"), Ablation C
    ("zmp_only"), Ablation D ("full") and "combined"; the old opaque letters
    survive only in append-only PLAN_LOG.md history, mapped in
    DEPLOYMENT_CONTRACT.md."""
    if mode == "no_balance_shaping":
        return
    if mode == "balance_gated_hand_priority":
        cfg.rewards["zmp_margin_reward_v2"] = RewardTermCfg(
            func=carry_mdp.zmp_margin_reward_v2, weight=_ZMP_MARGIN_WEIGHT_V2
        )
        cfg.rewards["capture_point_margin_reward_v2"] = RewardTermCfg(
            func=carry_mdp.capture_point_margin_reward_v2, weight=_CAPTURE_POINT_MARGIN_WEIGHT_V2
        )
        cfg.rewards["roll_penalty"] = RewardTermCfg(func=carry_mdp.roll_penalty, weight=_ROLL_PENALTY_WEIGHT)
        cfg.rewards["roll_bias_penalty"] = RewardTermCfg(
            func=carry_mdp.roll_bias_penalty, weight=_ROLL_BIAS_PENALTY_WEIGHT
        )
        cfg.rewards["foot_load_symmetry_reward_v2"] = RewardTermCfg(
            func=carry_mdp.foot_load_symmetry_reward_v2, weight=_FOOT_LOAD_SYMMETRY_WEIGHT_V2
        )
        return
    cfg.rewards["zmp_margin_reward"] = RewardTermCfg(func=carry_mdp.zmp_margin_reward, weight=_ZMP_MARGIN_WEIGHT)
    if mode == "zmp_only":
        return
    if mode != "zmp_cp_roll":
        raise ValueError(f"unknown balance reward mode {mode!r}")
    cfg.rewards["capture_point_margin_reward"] = RewardTermCfg(
        func=carry_mdp.capture_point_margin_reward, weight=_CAPTURE_POINT_MARGIN_WEIGHT
    )
    cfg.rewards["signed_roll_reward"] = RewardTermCfg(func=carry_mdp.signed_roll_reward, weight=_SIGNED_ROLL_WEIGHT)
    cfg.rewards["foot_load_symmetry_reward"] = RewardTermCfg(
        func=carry_mdp.foot_load_symmetry_reward, weight=_FOOT_LOAD_SYMMETRY_WEIGHT
    )


def build_analytical_upper_env_cfg(
    play: bool = False,
    include_balance_observations: bool = False,
    balance_reward_mode: str = "no_balance_shaping",
) -> ManagerBasedRlEnvCfg:
    """Full Architecture B env cfg -- standard force-reactive flat env
    (native position-actuated arms, unchanged actuator model), lower-
    policy observations/rewards per the two functions above. Does NOT
    wrap with FrozenAnalyticalUpperEnvWrapper itself -- that needs a live
    env instance (ManagerBasedRlEnv + RslRlVecEnvWrapper), not just a
    cfg; see train_analytical_upper.py for the full construction.

    ``include_balance_observations``: default False, so the plain
    no-balance-shaping B1/B2 Stage-1 callers are completely unaffected. Set
    True for every shaping mode (critic-only signals, see
    mdp/balance_observations.py).

    ``balance_reward_mode``: "no_balance_shaping" (no balance reward terms),
    "zmp_only" (ZMP-margin reward alone), "zmp_cp_roll" (ZMP margin +
    capture-point margin + signed roll + foot-load symmetry),
    "balance_gated_hand_priority" (2026-07-24 redesign -- balance as a
    constraint-style safety gate, hand tracking restored to a MAJOR
    objective via the bimanual joint reward; see
    _add_combined_hand_rewards/_add_balance_reward_terms). Requires
    include_balance_observations=True for anything other than
    "no_balance_shaping" (the reward terms read the same critic-only
    computer the observations do). Formerly Ablation A/B, C, D and
    "combined" respectively -- see DEPLOYMENT_CONTRACT.md.
    """
    if balance_reward_mode != "no_balance_shaping" and not include_balance_observations:
        raise ValueError("balance_reward_mode != 'no_balance_shaping' requires include_balance_observations=True.")
    cfg = unitree_g1_force_reactive_flat_env_cfg(play=play)
    # Matches the frame convention GlobalIKPostureController/_ref_pose
    # already assumes (validated throughout today's Track C evaluations).
    cfg.commands["hand_pose"].torso_relative = True

    # D-03 fix (2026-07-26). The palm force was previously applied at the wrist
    # body's CENTRE OF MASS with a moment arm of exactly 0.0 m, because
    # `force_pos_ratio_range` defaults to (0.0, 0.0) and nothing overrode it.
    # A box held in the hand applies its load at the palm, not at the wrist
    # link's CoM, and the measured CoM->`hand_grasp` offset is 0.0466 m -- so
    # the setup was dropping a wrist moment of F x 0.0466: 0.47 N-m at 10 N
    # (~9% of the wrist actuator's 5 N-m limit) and 1.17 N-m at the 25 N
    # CARRY_MAX_FORCE_N ceiling (~23%). Ratio 1.0 puts the application point at
    # the grasp site, which is the physically correct carry condition.
    #
    # Scoped to Architecture B deliberately: Stage-1/Stage-2 legacy configs keep
    # the old behaviour so their historical numbers stay reproducible.
    #
    # WARNING: this CHANGES THE PHYSICS. Every force result measured before this
    # date used the zero-moment-arm condition and is not directly comparable --
    # see DEPLOYMENT_CONTRACT.md. Safe w.r.t. the guard at force_field.py:218
    # only because `use_torque_aware_curriculum` is False throughout this chain;
    # that guard will raise if anyone enables both.
    cfg.commands["hand_disturbance"].force_pos_ratio_range = (1.0, 1.0)

    _add_analytical_upper_observations(cfg)
    _add_analytical_upper_critic_observations(cfg)
    _add_analytical_upper_rewards(
        cfg, hand_scale=(1.0 if balance_reward_mode == "balance_gated_hand_priority" else None)
    )
    if balance_reward_mode == "balance_gated_hand_priority":
        _add_combined_hand_rewards(cfg)
    if include_balance_observations:
        _add_balance_critic_observations(cfg)
    _add_balance_reward_terms(cfg, balance_reward_mode)
    # Approved reward-design decisions of 2026-07-27, SCOPED TO `zmp_cp_roll`
    # ONLY (the config these were approved for). Every other ArchB mode --
    # no_balance_shaping / zmp_only / balance_gated_hand_priority -- plus
    # Stage-1 and monolithic Stage-2 keep the previous orientation anchor and
    # the 0.15 m hand kernel, so their historical numbers stay reproducible.
    # Widening the scope is a one-line change to this condition; do it
    # deliberately, and re-measure the reward breakdown when you do.
    if balance_reward_mode == "zmp_cp_roll":
        _apply_orientation_split(cfg)
        _soften_hand_tracking_kernel(cfg)
    return cfg
