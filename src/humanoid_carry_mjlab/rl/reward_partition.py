"""Dual-agent reward partitioning (2026-07-21, DUAL_AGENT_DESIGN.md
section 9/"RewardManager access").

`mjlab`'s `RewardManager` is a pinned external git dependency
(`pyproject.toml`: `mjlab = { git = "...", rev = "..." }`, installed into
site-packages, NOT an editable in-repo path) -- patching it directly (as
originally sketched: "add a small public method to MJLab") would not
survive a `pixi install`/environment rebuild and isn't tracked by this
repo's own version control at all. `get_step_reward_terms` below achieves
the same goal (a clean, tested access layer instead of a bare private-
attribute read scattered through the coordinator) as a local wrapper in
this project's own source tree instead -- same net engineering property
the design doc asked for, without depending on an external package edit
that would silently vanish.

Both reward streams MUST be computed from one cached call to
`get_step_reward_terms` per step, never two independent calls -- stateful
reward terms (anything with `_episode_sums`/class-based counters) could
otherwise return subtly different values on a second call within the
same step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardManager

# Declarative reward partition (DUAL_AGENT_DESIGN.md section 5/6, revised
# 2026-07-21 per FALCON_PORT_ANALYSIS.md items 1-2 after reading FALCON's
# actual reward_groups config directly: their upper_body reward group has
# NO termination term at all -- only lower_body does -- and neither group
# has any artificial cross-agent coupling term (coordination comes from
# shared observation + synchronized training + real physics alone).
# `is_terminated` is therefore LOWER-ONLY now (not shared), and the 4
# coupling terms (lower_hand_coupling_left/right, upper_base_angvel_
# coupling, upper_momentum_coupling) are removed -- this is a more direct
# architectural fix for the Case-4-style pattern (fall rate improving
# while upper-agent tracking silently degrades) than a composite gate:
# if the upper agent never feels termination, it has no incentive to
# trade tracking for survival in the first place.
#
# Values are an ADDITIONAL multiplier on top of each term's own
# already-configured RewardTermCfg.weight -- 1.0 means "use exactly what's
# configured".
LOWER_REWARD_TERMS: dict[str, float] = {
    "track_linear_velocity": 1.0,
    "track_angular_velocity": 1.0,
    "body_orientation_l2": 1.0,
    "body_ang_vel": 1.0,
    "angular_momentum": 1.0,
    "foot_gait": 1.0,
    "foot_clearance": 1.0,
    "foot_slip": 1.0,
    "soft_landing": 1.0,
    "stand_still": 1.0,
    "self_collisions": 1.0,
    "joint_pos_limits_legs_waist": 1.0,
    "lower_action_rate": 1.0,
    "is_terminated": 1.0,
}

UPPER_REWARD_TERMS: dict[str, float] = {
    "track_left_hand": 1.0,
    "track_right_hand": 1.0,
    "track_left_hand_compliant": 1.0,
    "track_right_hand_compliant": 1.0,
    "track_left_hand_force": 1.0,
    "track_right_hand_force": 1.0,
    "coupled_hand_separation": 1.0,
    "joint_pos_limits_arms": 1.0,
    "upper_action_rate": 1.0,
}

# No terms are shared between streams anymore (see module comment above) --
# an empty frozenset, not a missing declaration: validate_reward_partition's
# "stale SHARED_TERMS declaration" check requires this to stay in sync with
# LOWER/UPPER_REWARD_TERMS' actual overlap (currently none).
SHARED_TERMS: frozenset[str] = frozenset()

# Expected action-tensor index ranges per agent, for validating sliced
# terms (`joint_pos_limits_legs_waist`/`_arms`, `lower_action_rate`/
# `upper_action_rate`) actually received the right indices, not just
# trusting the registration call site.
_EXPECTED_LOWER_IDS = list(range(LEG_WAIST_SLICE.start, LEG_WAIST_SLICE.stop))
_EXPECTED_UPPER_IDS = list(range(ARM_SLICE.start, ARM_SLICE.stop))


def _unwrap_reward_manager(env: "ManagerBasedRlEnv") -> "RewardManager":
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    return base.reward_manager


def get_step_reward_terms(env: "ManagerBasedRlEnv") -> dict[str, torch.Tensor]:
    """Per-term, per-env weighted reward contribution for the CURRENT step
    (already-computed by the most recent `reward_manager.compute()` call
    inside `env.step()` -- does not recompute anything, does not call any
    reward term function a second time).

    Reads `RewardManager._step_reward` (private, single-underscore) --
    accepted for this project's own internal use since it's read-only and
    the shape/ordering contract (`(num_envs, num_terms)`, columns in
    `active_terms` order) is verified by `validate_reward_partition`
    below, not just assumed.

    `RewardManager.compute()` stores `_step_reward[:, i] = value / scale`
    (i.e. BEFORE the dt scaling applied to the combined `reward_buf` it
    returns, when `scale_by_dt` is on) -- so the raw `_step_reward` columns
    do NOT sum to the same thing `env.step()`'s returned `rewards` does.
    Re-applying the same `scale` here is required for the per-term values
    to reconstruct the combined output exactly.
    """
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    rm = _unwrap_reward_manager(env)
    active_terms = rm.active_terms
    step_reward = rm._step_reward  # noqa: SLF001 -- see module docstring
    assert step_reward.shape[1] == len(active_terms), (
        f"FAIL: RewardManager's cached term ordering changed unexpectedly -- "
        f"_step_reward has {step_reward.shape[1]} columns but active_terms has {len(active_terms)} entries."
    )
    scale = base.step_dt if rm._scale_by_dt else 1.0  # noqa: SLF001 -- see module docstring
    return {name: step_reward[:, i] * scale for i, name in enumerate(active_terms)}


def validate_reward_partition(env: "ManagerBasedRlEnv") -> None:
    """Fail loudly at construction time, not silently at training time,
    for every failure mode DUAL_AGENT_DESIGN.md's checklist calls out."""
    rm = _unwrap_reward_manager(env)
    active_terms = set(rm.active_terms)

    for label, terms in (("LOWER_REWARD_TERMS", LOWER_REWARD_TERMS), ("UPPER_REWARD_TERMS", UPPER_REWARD_TERMS)):
        if not terms:
            raise ValueError(f"FAIL: {label} is empty -- a reward stream with zero terms is not a valid agent reward.")
        missing = set(terms) - active_terms
        if missing:
            raise ValueError(
                f"FAIL: {label} references term(s) not registered in the reward manager: {sorted(missing)}. "
                f"Registered terms: {sorted(active_terms)}."
            )

    overlap = set(LOWER_REWARD_TERMS) & set(UPPER_REWARD_TERMS)
    undeclared_overlap = overlap - SHARED_TERMS
    if undeclared_overlap:
        raise ValueError(
            f"FAIL: term(s) {sorted(undeclared_overlap)} appear in BOTH LOWER_REWARD_TERMS and "
            f"UPPER_REWARD_TERMS without being declared in SHARED_TERMS -- this looks like an "
            f"accidental double-assignment, not an intentional shared signal. If intentional, add "
            f"to SHARED_TERMS explicitly."
        )
    declared_but_not_overlapping = SHARED_TERMS - overlap
    if declared_but_not_overlapping:
        raise ValueError(
            f"FAIL: SHARED_TERMS declares {sorted(declared_but_not_overlapping)} as shared, but it "
            f"does not actually appear in both LOWER_REWARD_TERMS and UPPER_REWARD_TERMS -- stale "
            f"declaration."
        )

    # Sliced-term joint/action-index validation -- confirm the terms
    # actually registered with the RIGHT indices, not just that they exist.
    _validate_sliced_term(rm, "joint_pos_limits_legs_waist", "asset_cfg", "joint_ids", _EXPECTED_LOWER_IDS)
    _validate_sliced_term(rm, "joint_pos_limits_arms", "asset_cfg", "joint_ids", _EXPECTED_UPPER_IDS)
    _validate_action_slice_term(rm, "lower_action_rate", LEG_WAIST_SLICE)
    _validate_action_slice_term(rm, "upper_action_rate", ARM_SLICE)


def _validate_sliced_term(rm: "RewardManager", term_name: str, param_key: str, attr: str, expected: list[int]) -> None:
    if term_name not in rm.active_terms:
        return  # covered by the missing-term check above
    cfg = rm.get_term_cfg(term_name)
    asset_cfg = cfg.params[param_key]
    actual = list(getattr(asset_cfg, attr))
    if actual != expected:
        raise ValueError(
            f"FAIL: '{term_name}' registered with {attr}={actual}, expected {expected} -- sliced "
            f"term received incorrect joint indices."
        )


def _validate_action_slice_term(rm: "RewardManager", term_name: str, expected: slice) -> None:
    if term_name not in rm.active_terms:
        return
    cfg = rm.get_term_cfg(term_name)
    actual = cfg.params["action_slice"]
    if actual != expected:
        raise ValueError(
            f"FAIL: '{term_name}' registered with action_slice={actual}, expected {expected} -- "
            f"sliced term received incorrect action indices."
        )


def compute_partitioned_rewards(env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, torch.Tensor]:
    """Single cached read of the per-step term breakdown, partitioned into
    (lower_reward, upper_reward) -- never two independent reward-manager
    passes for the two streams."""
    terms = get_step_reward_terms(env)
    lower = sum(terms[name] * mult for name, mult in LOWER_REWARD_TERMS.items())
    upper = sum(terms[name] * mult for name, mult in UPPER_REWARD_TERMS.items())
    return lower, upper
