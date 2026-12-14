"""Stage 2 — bimanual force-reactive fine-tuning."""

from __future__ import annotations

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, RelativeJointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from humanoid_carry_mjlab import mdp as carry_mdp
from humanoid_carry_mjlab.constants import (
    DEFAULT_BOX_HAND_SEPARATION_M,
    DEFAULT_OBS_HISTORY,
    FORCE_CMD_RANGE_N,
    LEFT_HAND_SITE,
    LEFT_WRIST_BODY,
    MAX_OBS_HISTORY,
    RIGHT_HAND_SITE,
    RIGHT_WRIST_BODY,
    STIFFNESS_RANGE,
)
from humanoid_carry_mjlab.env_cfg import _WALKING_REWARD_KEYS, _zero_velocity_command
from humanoid_carry_mjlab.env_cfg_stage1 import unitree_g1_bimanual_reach_flat_env_cfg
from humanoid_carry_mjlab.mdp.commands import BimanualForceStiffnessCommandCfg
from humanoid_carry_mjlab.mdp.force_field import HandForceFieldCommandCfg
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE

_HAND_TRACK_STD = 0.15
_FORCE_TRACK_STD = 20.0
_BASE_DAMPING = 200.0


def _obs_history_length() -> int:
    """Stage-2 history. Default 1 so Stage-1 checkpoints prefix-load cleanly.

    Set ``CARRY_OBS_HISTORY=8`` later as a second finetune once force skills exist;
    history stacking uses term-major ordering and will scramble a H=1 first-layer.
    """
    raw = int(os.environ.get("CARRY_OBS_HISTORY", str(DEFAULT_OBS_HISTORY)))
    return max(1, min(raw, MAX_OBS_HISTORY))


def _add_force_commands(cfg: ManagerBasedRlEnvCfg) -> None:
    k_lo = float(os.environ.get("CARRY_STIFFNESS_MIN", str(STIFFNESS_RANGE[0])))
    k_hi = float(os.environ.get("CARRY_STIFFNESS_MAX", str(STIFFNESS_RANGE[1])))
    cfg.commands["hand_wrench"] = BimanualForceStiffnessCommandCfg(
        resampling_time_range=(2.0, 5.0),
        stiffness_range=(k_lo, k_hi),
    )
    mass_min = float(os.environ.get("CARRY_BOX_MASS_MIN", "2.0"))
    # Keep mass range FIXED for this phase — curriculum_scale is the only
    # difficulty axis (do not also widen mass mid-run). A heavier Stage-2b
    # should be a separate run from a Stage-2a checkpoint.
    mass_max = float(os.environ.get("CARRY_BOX_MASS_MAX", "8.0"))
    cfg.commands["hand_disturbance"] = HandForceFieldCommandCfg(
        resampling_time_range=(1e9, 1e9),  # schedule driven internally
        carry_mass_min=mass_min,
        carry_mass_max=mass_max,
        carry_prob=float(os.environ.get("CARRY_REGIME_PROB", "0.7")),
        push_resistance_scale=float(os.environ.get("CARRY_PUSH_RESISTANCE", "15.0")),
        spring_field_prob=float(os.environ.get("CARRY_SPRING_FIELD_PROB", "0.0")),
        coupling_noise_scale=float(os.environ.get("CARRY_COUPLING_NOISE_SCALE", "0.05")),
        single_hand_eval_fraction=float(os.environ.get("CARRY_SINGLE_HAND_EVAL_FRACTION", "0.1")),
        global_single_hand_mode=os.environ.get("CARRY_SINGLE_HAND_DISTURBANCE", "off"),
        curriculum_gate_mode=os.environ.get("CARRY_FORCE_CURRICULUM_MODE", "falls"),
        curriculum_start_scale=float(os.environ.get("CARRY_FORCE_CURRICULUM_START", "0.0")),
        curriculum_min_scale=float(os.environ.get("CARRY_FORCE_CURRICULUM_MIN", "0.0")),
        # Legacy linear schedule only (mode=steps). Prefer fall-gated mode.
        curriculum_env_steps=float(os.environ.get("CARRY_FORCE_CURRICULUM_STEPS", "600000")),
        curriculum_advance_fall_rate=float(os.environ.get("CARRY_CURRICULUM_ADVANCE_FALL", "0.10")),
        curriculum_retreat_fall_rate=float(os.environ.get("CARRY_CURRICULUM_RETREAT_FALL", "0.25")),
        curriculum_scale_step=float(os.environ.get("CARRY_CURRICULUM_SCALE_STEP", "0.025")),
        curriculum_min_dwell_env_steps=int(os.environ.get("CARRY_CURRICULUM_DWELL_STEPS", "7200")),
        curriculum_burnin_env_steps=int(os.environ.get("CARRY_CURRICULUM_BURNIN_STEPS", "7200")),
        curriculum_retreat_vel_xy_error=float(os.environ.get("CARRY_CURRICULUM_RETREAT_VEL_XY", "0.0")),
        curriculum_advance_vel_xy_error=float(os.environ.get("CARRY_CURRICULUM_ADVANCE_VEL_XY", "0.0")),
        max_force_n=float(os.environ.get("CARRY_MAX_FORCE_N", "25.0")),
        # Gate on periodic deterministic-policy eval instead of raw
        # stochastic-rollout fall rate (2026-07-20 fix; see PLAN_LOG.md --
        # stochastic sampling alone produced an 84% fall rate under real
        # push perturbations for a checkpoint whose deterministic behavior
        # falls 0% of the time under the same conditions, which is why
        # curriculum_scale never advanced past 0 across a full 25000-
        # iteration run). Only takes effect when
        # CARRY_CURRICULUM_EVAL_INTERVAL_ITERS > 0 (ForceEstimatorPPO
        # actually runs the eval); this flag alone just selects which EMA
        # the gate reads.
        curriculum_use_deterministic_eval=os.environ.get("CARRY_CURRICULUM_USE_DETERMINISTIC_EVAL", "0") == "1",
    )


def _add_estimator_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    """Privileged force targets for estimator supervision (not in actor obs)."""
    cfg.observations["estimator"] = ObservationGroupCfg(
        terms={
            "hand_force_target": ObservationTermCfg(
                func=carry_mdp.hand_force_estimator_target,
                params={"disturbance_command_name": "hand_disturbance"},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
        history_length=1,
    )


def _add_force_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    history = _obs_history_length()
    actor = cfg.observations["actor"]
    actor.history_length = history
    actor.flatten_history_dim = True

    actor.terms["hand_force_cmd_left"] = ObservationTermCfg(
        func=carry_mdp.hand_force_command_left,
        params={"command_name": "hand_wrench"},
        scale=1.0 / FORCE_CMD_RANGE_N,
        noise=Unoise(n_min=-0.05, n_max=0.05),
    )
    actor.terms["hand_force_cmd_right"] = ObservationTermCfg(
        func=carry_mdp.hand_force_command_right,
        params={"command_name": "hand_wrench"},
        scale=1.0 / FORCE_CMD_RANGE_N,
        noise=Unoise(n_min=-0.05, n_max=0.05),
    )
    actor.terms["hand_stiffness_cmd_left"] = ObservationTermCfg(
        func=carry_mdp.hand_stiffness_command_left,
        params={"command_name": "hand_wrench"},
        scale=1.0 / STIFFNESS_RANGE[1],
    )
    actor.terms["hand_stiffness_cmd_right"] = ObservationTermCfg(
        func=carry_mdp.hand_stiffness_command_right,
        params={"command_name": "hand_wrench"},
        scale=1.0 / STIFFNESS_RANGE[1],
    )

    critic = cfg.observations["critic"]
    critic.history_length = history
    critic.flatten_history_dim = True
    critic.terms["hand_force_gt_left"] = ObservationTermCfg(
        func=carry_mdp.left_hand_external_force_b,
        params={"command_name": "hand_disturbance"},
        scale=1.0 / FORCE_CMD_RANGE_N,
    )
    critic.terms["hand_force_gt_right"] = ObservationTermCfg(
        func=carry_mdp.right_hand_external_force_b,
        params={"command_name": "hand_disturbance"},
        scale=1.0 / FORCE_CMD_RANGE_N,
    )


def _add_dual_agent_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    """Dual-agent (FALCON-style) design, 2026-07-21 -- DUAL_AGENT_DESIGN.md
    section 2/3. Standalone, additive function: NOT wired into
    ``unitree_g1_force_reactive_flat_env_cfg``'s default call chain, so
    every existing single-agent task (role-inversion, whole-body-residual)
    is completely unaffected. Callers building a dual-agent task cfg call
    this explicitly, after ``_add_force_observations``.

    Both agents read the SAME actor group -- there is no separate
    "dual_actor_shared" group name needed, since the existing ``actor``
    group already carries everything section 2a asks for (joint pos/vel,
    base ang vel, projected gravity, previous COMPOSED action via
    ``last_action`` reading ``env.action_manager.action``, twist command,
    hand pose commands) once ``_add_force_observations`` has run -- this
    function adds only the two genuinely new terms (hand-tracking error)
    and overrides history length to H=5 (a fresh decision, NOT inherited
    from the unrelated H=8 two-head-estimator finding -- see design doc).

    Critic privilege: both agents' critics reuse the existing ``critic``
    group unchanged -- it already carries ``base_lin_vel`` and
    ``foot_contact_forces`` (inherited from g1_base's base
    config) plus ``hand_force_gt_left/right`` (added by
    ``_add_force_observations`` above), which together already cover
    DUAL_AGENT_DESIGN.md's privileged-critic list for both agents except
    contact point -- explicitly deferred (per review: "leaving it out of
    the first implementation is reasonable"), not silently missing.
    """
    history = int(os.environ.get("CARRY_DUAL_AGENT_HISTORY", "5"))
    actor = cfg.observations["actor"]
    actor.history_length = history
    actor.flatten_history_dim = True

    actor.terms["hand_tracking_error_left"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_left,
        params={"site_name": LEFT_HAND_SITE, "command_name": "hand_pose"},
    )
    actor.terms["hand_tracking_error_right"] = ObservationTermCfg(
        func=carry_mdp.hand_tracking_error_right,
        params={"site_name": RIGHT_HAND_SITE, "command_name": "hand_pose"},
    )


def _add_dual_agent_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """Dual-agent reward split, 2026-07-21 -- DUAL_AGENT_DESIGN.md section
    5/6. Additive, standalone (same non-wiring convention as
    ``_add_dual_agent_observations``): registers the NEW per-body-group
    terms the split needs (existing whole-body terms like
    ``track_linear_velocity``/``track_left_hand`` are reused as-is, no
    re-registration). Actual partitioning into lower/upper reward scalars
    happens in ``rl/reward_partition.py`` (``LOWER_REWARD_TERMS``/
    ``UPPER_REWARD_TERMS``), reading these terms' per-step values back out
    of the reward manager's own cache -- this function only needs to make
    sure the terms EXIST with the right scope.
    """
    # joint_pos_limits already accepts asset_cfg.joint_ids directly (no new
    # reward function needed) -- confirmed by reading
    # mjlab/envs/mdp/rewards.py directly, not assumed.
    base_weight = cfg.rewards["joint_pos_limits"].weight if "joint_pos_limits" in cfg.rewards else -10.0
    cfg.rewards["joint_pos_limits_legs_waist"] = RewardTermCfg(
        func=carry_mdp.joint_pos_limits,
        weight=base_weight,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_ids=list(range(LEG_WAIST_SLICE.start, LEG_WAIST_SLICE.stop)))
        },
    )
    cfg.rewards["joint_pos_limits_arms"] = RewardTermCfg(
        func=carry_mdp.joint_pos_limits,
        weight=base_weight,
        params={"asset_cfg": SceneEntityCfg("robot", joint_ids=list(range(ARM_SLICE.start, ARM_SLICE.stop)))},
    )

    # action_rate_l2 has no slicing parameter -- new sliced variant, see
    # mdp/rewards.py's action_rate_l2_slice.
    action_rate_weight = cfg.rewards["action_rate_l2"].weight if "action_rate_l2" in cfg.rewards else -0.05
    cfg.rewards["lower_action_rate"] = RewardTermCfg(
        func=carry_mdp.action_rate_l2_slice,
        weight=action_rate_weight,
        params={"action_slice": LEG_WAIST_SLICE},
    )
    cfg.rewards["upper_action_rate"] = RewardTermCfg(
        func=carry_mdp.action_rate_l2_slice,
        weight=action_rate_weight,
        params={"action_slice": ARM_SLICE},
    )

    # No cross-agent coordination reward terms (removed 2026-07-21, per
    # FALCON_PORT_ANALYSIS.md item 2, after reading FALCON's actual
    # reward_groups config directly: their real implementation has zero
    # artificial coupling terms of this kind -- coordination comes from
    # shared observation + synchronized joint training + real physics
    # coupling alone, not a reward-level patch. Previously registered
    # lower_hand_coupling_left/right, upper_base_angvel_coupling,
    # upper_momentum_coupling here; removed along with their entries in
    # reward_partition.py's LOWER_REWARD_TERMS/UPPER_REWARD_TERMS.


def _add_waist_deviation_penalty(cfg: ManagerBasedRlEnvCfg) -> None:
    """Opt-in, default-off (5-hour runbook, 2026-07-17, Phase 5 directional
    prototype only -- not validated, see PLAN_LOG.md). Penalizes waist_yaw/
    roll/pitch deviation from zero to directly discourage the torso-rotation
    lever identified in Phase 1/2 as the dominant contributor to
    `track_hand_position`'s reward, independent of arm movement."""
    weight = float(os.environ.get("CARRY_WAIST_DEVIATION_WEIGHT", "0.0"))
    if weight == 0.0:
        cfg.rewards.pop("waist_deviation_l2", None)
        return
    cfg.rewards["waist_deviation_l2"] = RewardTermCfg(
        func=carry_mdp.joint_deviation_l2,
        weight=-abs(weight),
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"),
            )
        },
    )


def _add_waist_yaw_deviation_penalty(cfg: ManagerBasedRlEnvCfg) -> None:
    """Opt-in, default-off (next-steps runbook, 2026-07-17, Step 1 follow-up
    -- not validated, see PLAN_LOG.md). Separate, yaw-only variant of
    `_add_waist_deviation_penalty`: the FK decomposition found the uniform
    all-axis penalty suppressed roll/pitch (~65-75%) but barely touched
    yaw's contribution to hand-tracking closure (right hand: <10% change).
    Scoped to `waist_yaw_joint` alone so it can't be diluted across axes."""
    weight = float(os.environ.get("CARRY_WAIST_YAW_DEVIATION_WEIGHT", "0.0"))
    if weight == 0.0:
        cfg.rewards.pop("waist_yaw_deviation_l2", None)
        return
    cfg.rewards["waist_yaw_deviation_l2"] = RewardTermCfg(
        func=carry_mdp.joint_deviation_l2,
        weight=-abs(weight),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_yaw_joint",))},
    )


def _add_frozen_estimator_observation(cfg: ManagerBasedRlEnvCfg) -> None:
    """Feed a frozen, offline-pretrained force estimator's own prediction
    into the actor as a fixed input (10-hour batch plan, 2026-07-17: offline
    pretraining showed real disentanglement signal that never appeared under
    joint PPO training -- see PLAN_LOG.md). No-op unless
    ``CARRY_FROZEN_ESTIMATOR_CKPT`` is set, so ordinary Stage-2 training is
    completely unaffected by default.

    Must run AFTER ``_add_force_observations`` (needs the actor group's full,
    final 112-dim term list to duplicate). Registers a SEPARATE
    ``actor_base`` group holding an identical copy of the current actor
    terms (same ``ObservationTermCfg`` objects, so any future edit to the
    real actor terms stays in sync automatically) -- the new
    ``hand_force_estimate`` term (added only to ``actor``, not
    ``actor_base``) reads its input via ``compute_group("actor_base")``,
    which is a genuinely separate group name. Calling ``compute_group("actor")``
    directly from a term that is itself *part of* the actor group would
    recurse infinitely (confirmed by reading mjlab's own
    ``ObservationManager.compute_group``, which reiterates every term in the
    named group with no cache short-circuit) -- the separate group name is
    what avoids that, not a caching mechanism.
    """
    if not os.environ.get("CARRY_FROZEN_ESTIMATOR_CKPT"):
        return

    actor = cfg.observations["actor"]
    cfg.observations["actor_base"] = ObservationGroupCfg(
        terms=dict(actor.terms),
        history_length=actor.history_length,
        flatten_history_dim=actor.flatten_history_dim,
    )
    actor.terms["hand_force_estimate"] = ObservationTermCfg(
        func=carry_mdp.hand_force_estimate,
        params={},
        scale=1.0 / FORCE_CMD_RANGE_N,
    )


def _add_force_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    # Compliant targets (UniFP Eq. 2) replace raw hand tracking as the PRIMARY
    # hand reward, but a modest-weight raw tracker is kept alongside it (not
    # popped) -- see PLAN_LOG.md's 2026-07-15 entry. The compliant target
    # equals x_cmd exactly whenever F_ext == F_cmd (delta = 0 regardless of
    # the clamp), so during real training -- where some force is almost
    # always present -- the compliant reward alone gives very little direct
    # gradient toward tracking a *changed* x_cmd precisely; it mostly teaches
    # "comply with force," not "track position, then comply." This term
    # supplies that missing, force-independent pull toward x_cmd directly,
    # at a low enough weight that it shouldn't fight the compliant reward's
    # job of yielding to genuine force.
    raw_weight = float(os.environ.get("CARRY_HAND_POSE_RAW_WEIGHT", "0.3"))
    if raw_weight > 0.0:
        cfg.rewards["track_left_hand"] = RewardTermCfg(
            func=carry_mdp.track_hand_position,
            weight=raw_weight,
            params={
                "command_name": "hand_pose",
                "site_name": LEFT_HAND_SITE,
                "hand_index": 0,
                "std": _HAND_TRACK_STD,
                "wrist_body_name": LEFT_WRIST_BODY,
            },
        )
        cfg.rewards["track_right_hand"] = RewardTermCfg(
            func=carry_mdp.track_hand_position,
            weight=raw_weight,
            params={
                "command_name": "hand_pose",
                "site_name": RIGHT_HAND_SITE,
                "hand_index": 1,
                "std": _HAND_TRACK_STD,
                "wrist_body_name": RIGHT_WRIST_BODY,
            },
        )
    else:
        cfg.rewards.pop("track_left_hand", None)
        cfg.rewards.pop("track_right_hand", None)

    # Prefer compensated base tracking under load; keep residual weight on the
    # original twist tracker so unloaded gait stays sharp.
    if "track_linear_velocity" in cfg.rewards:
        cfg.rewards["track_linear_velocity"].weight = 0.5

    common = {
        "pose_command_name": "hand_pose",
        "wrench_command_name": "hand_wrench",
        "disturbance_command_name": "hand_disturbance",
        "std": _HAND_TRACK_STD,
    }
    cfg.rewards["track_left_hand_compliant"] = RewardTermCfg(
        func=carry_mdp.track_compliant_hand_position,
        weight=1.0,
        params={**common, "site_name": LEFT_HAND_SITE, "hand_index": 0, "wrist_body_name": LEFT_WRIST_BODY},
    )
    cfg.rewards["track_right_hand_compliant"] = RewardTermCfg(
        func=carry_mdp.track_compliant_hand_position,
        weight=1.0,
        params={**common, "site_name": RIGHT_HAND_SITE, "hand_index": 1, "wrist_body_name": RIGHT_WRIST_BODY},
    )
    # F_cmd stays full-range in obs; reward weight is curriculum-gated inside
    # the term so early training isn't dominated by saturated-off gradients.
    force_gate = float(os.environ.get("CARRY_FORCE_TRACK_CURRICULUM_GATE", "0.3"))
    cfg.rewards["track_left_hand_force"] = RewardTermCfg(
        func=carry_mdp.track_hand_applied_force,
        weight=0.1,
        params={
            "wrench_command_name": "hand_wrench",
            "disturbance_command_name": "hand_disturbance",
            "hand_index": 0,
            "std": _FORCE_TRACK_STD,
            "curriculum_gate": force_gate,
        },
    )
    cfg.rewards["track_right_hand_force"] = RewardTermCfg(
        func=carry_mdp.track_hand_applied_force,
        weight=0.1,
        params={
            "wrench_command_name": "hand_wrench",
            "disturbance_command_name": "hand_disturbance",
            "hand_index": 1,
            "std": _FORCE_TRACK_STD,
            "curriculum_gate": force_gate,
        },
    )
    cfg.rewards["track_base_velocity_comp"] = RewardTermCfg(
        func=carry_mdp.track_compensated_base_velocity,
        weight=1.0,
        params={
            "velocity_command_name": "twist",
            "disturbance_command_name": "hand_disturbance",
            "damping": _BASE_DAMPING,
            "std": math.sqrt(0.25),
        },
    )
    separation = float(os.environ.get("CARRY_BOX_HAND_SEPARATION", str(DEFAULT_BOX_HAND_SEPARATION_M)))
    cfg.rewards["coupled_hand_separation"] = RewardTermCfg(
        func=carry_mdp.coupled_hand_separation,
        weight=0.3,
        params={
            "target_separation": separation,
            "std": 0.08,
            "left_site_name": LEFT_HAND_SITE,
            "right_site_name": RIGHT_HAND_SITE,
            "disturbance_command_name": "hand_disturbance",
        },
    )


def _add_force_domain_randomization(cfg: ManagerBasedRlEnvCfg) -> None:
    """Light DR on top of Stage-0 for loco-manipulation under hand loads."""
    if "reset_robot_joints" in cfg.events:
        cfg.events["reset_robot_joints"].params["position_range"] = (-0.03, 0.03)
        cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.05, 0.05)

    if "base_com" in cfg.events:
        cfg.events["base_com"].params["ranges"] = {
            0: (-0.03, 0.03),
            1: (-0.03, 0.03),
            2: (-0.035, 0.035),
        }

    # Hand force fields already stress balance; keep base pushes mild so they
    # don't combine with payload loads into action/value explosions.
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.25, 0.25),
            "y": (-0.25, 0.25),
            "z": (-0.15, 0.15),
            "roll": (-0.25, 0.25),
            "pitch": (-0.25, 0.25),
            "yaw": (-0.35, 0.35),
        }
    # Keep Stage-0 smoothness; softening to -0.01 removed a brake on noisy actions
    # while entropy was still free-lunching under clip_actions.
    if "action_rate_l2" in cfg.rewards:
        cfg.rewards["action_rate_l2"].weight = -0.05


def _configure_stage2_sim(cfg: ManagerBasedRlEnvCfg) -> None:
    """Raise contact budgets — falling under load overflows flat-loco limits."""
    cfg.sim.njmax = 2000
    cfg.sim.nconmax = 256
    cfg.sim.contact_sensor_maxmatch = 512
    cfg.sim.mujoco.ccd_iterations = 100


def _tighten_hand_pose_resample(cfg: ManagerBasedRlEnvCfg) -> None:
    """Shorten hand_pose's resample interval for Stage 2 only (env-var tunable).

    Stage 1 tracks a freshly-resampled target fine with the inherited
    (3.0, 8.0)s interval -- untouched, not broken. In Stage 2,
    num_steps_per_env=24 (~0.48s at step_dt=0.02) is only 6-16% of that
    interval, so a rollout batch rarely contains a "just switched" transition
    at all -- confirmed via a direct network-sensitivity probe that the actor
    DOES respond substantially to hand_pose_cmd changes at the single-step
    level (rules out "input ignored"), while two independent reward-weight
    interventions (compliance-clamp tightening, added raw-position reward)
    both produced zero improvement in mid-episode responsiveness. Read
    together: the switch-transition signal is rare, and Stage 2's added
    competing objectives (compliance, force-tracking, base-vel compensation)
    are apparently enough to crowd out that already-marginal signal in a way
    Stage 1's simpler reward set doesn't need to. This increases how often
    that transition actually appears in training data, rather than
    reweighting a signal that's rarely present in the first place.
    """
    hand_pose_cfg = cfg.commands.get("hand_pose")
    if hand_pose_cfg is None:
        return
    lo = float(os.environ.get("CARRY_HAND_POSE_RESAMPLE_MIN", "3.0"))
    hi = float(os.environ.get("CARRY_HAND_POSE_RESAMPLE_MAX", "8.0"))
    hand_pose_cfg.resampling_time_range = (lo, hi)
    # NOTE (2026-07-15): tested at 0.6/2.0 -- real cost (elevated fall rate,
    # lower reward, worse error_vel_xy), zero benefit on tracking precision.
    # A natural-in-distribution-resample probe (no force pinning, real
    # training conditions) showed distance-to-target flat at ~0.21m from
    # step 0 through step 120+ after a resample -- i.e. tracking precision
    # plateaus regardless of time-since-resample, so "switch transitions are
    # too rare to learn from" was not the dominant mechanism after all.
    # Defaults left as pass-through (3.0/8.0, i.e. inert) pending the next
    # diagnosis -- see PLAN_LOG.md.


def _apply_hand_tracking_ablation(cfg: ManagerBasedRlEnvCfg) -> None:
    """Diagnostic-only: isolate raw hand-position tracking from the other
    ~22 competing reward terms.

    Three weight-based fixes (compliance-clamp tighten, raw reward at 0.3,
    tighter hand_pose resample interval) all failed to move the ~0.21m
    hand-tracking-precision plateau identically (see PLAN_LOG.md,
    2026-07-15). A free arithmetic check showed the true "never move off
    default posture" baseline distance is ~0.317m, and the observed
    plateau (~0.21m, 66% of baseline) is real but insufficient movement --
    consistent with the existing hand-tracking reward signal being present
    but diluted by competition from everything else at weight 1.0, since a
    weight of 0.3 (or even the compliant reward's 1.0) is a small
    perturbation against ~23 other terms.

    This zeros every reward term except raw hand tracking and the minimum
    needed for basic viability (don't fall over), to test the dilution
    hypothesis directly rather than guessing at a bigger weight number
    against unchanged competition. Opt-in via CARRY_HAND_TRACKING_ABLATION=1;
    no effect on any existing default config.

    Run 1 (fully stripped, no floor) destabilized before finishing --
    Loss/entropy climbed continuously (-8.2 -> -3.6, never levelled off)
    and error_vel_xy blew up to 1.5 mean -- so its tracking result was
    untrustworthy either way. Run 2 keeps the smallest floor that targets
    those two specific failures and nothing more (deliberately not
    restoring more terms "just to be safe" -- that would defeat the
    ablation's purpose of reducing competition):
      - track_linear_velocity at its original stage-2 weight (0.5), to
        stop the base-velocity/vel_xy blowout.
      - action_rate_l2 at its original weight (-0.05), to keep actions
        smooth and remove the main suspect for the unbounded entropy
        climb (unconstrained action magnitude reward-hacking exploration).
    joint_acc_l2 is deliberately left out of the floor: its base weight
    (-2.5e-7, see g1_base/velocity_env_cfg.py) is too small to
    plausibly explain either failure, so adding it back would only
    reintroduce competition without buying stability.
    Watch entropy and error_vel_xy at the halfway check-in same as Run 1 --
    if either starts climbing by iteration 750, that's the early-warning
    signal to add one more stability term rather than waiting for another
    full wasted run.
    """
    if os.environ.get("CARRY_HAND_TRACKING_ABLATION", "0") not in ("1", "true", "True"):
        return
    keep = {"track_left_hand", "track_right_hand", "is_terminated", "body_orientation_l2", "foot_gait"}
    raw_weight = float(os.environ.get("CARRY_HAND_TRACKING_ABLATION_WEIGHT", "1.0"))
    floor_weights = {
        "track_linear_velocity": float(os.environ.get("CARRY_ABLATION_FLOOR_VEL_WEIGHT", "0.5")),
        "action_rate_l2": float(os.environ.get("CARRY_ABLATION_FLOOR_ACTION_RATE_WEIGHT", "-0.05")),
    }
    for name, term in cfg.rewards.items():
        if name in ("track_left_hand", "track_right_hand"):
            term.weight = raw_weight
        elif name in floor_weights:
            term.weight = floor_weights[name]
        elif name not in keep:
            term.weight = 0.0


def unitree_g1_force_reactive_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 2: Stage-1 obs/rewards + force/stiffness commands and disturbances."""
    cfg = unitree_g1_bimanual_reach_flat_env_cfg(play=play)
    # Hand forcefield owns sustained load; do not stack Stage-1 torso wrenches.
    cfg.commands.pop("torso_disturbance", None)
    _configure_stage2_sim(cfg)
    _add_force_commands(cfg)
    _add_estimator_observations(cfg)
    _add_force_observations(cfg)
    _add_frozen_estimator_observation(cfg)
    _add_force_rewards(cfg)
    _add_waist_deviation_penalty(cfg)
    _add_waist_yaw_deviation_penalty(cfg)
    if not play:
        _tighten_hand_pose_resample(cfg)
        _add_force_domain_randomization(cfg)
        _apply_hand_tracking_ablation(cfg)
    _add_oracle_force_observation(cfg)
    _apply_uncapped(cfg, play)
    _apply_palm_wrench(cfg, play)
    _apply_hand_orient(cfg, play)
    _apply_stance(cfg, play)
    if os.environ.get("CARRY_NET_WRENCH", "0") == "1":              # W1 (EXPERIMENT_LOG §13): appended last
        from humanoid_carry_mjlab.mdp import net_wrench
        cfg.observations["actor"].terms["net_wrench"] = ObservationTermCfg(func=net_wrench.net_wrench_obs)
    tr = os.environ.get("CARRY_TWIST_RESAMPLE", "")                    # W2: walking commands change more often
    if tr and "twist" in cfg.commands:
        cfg.commands["twist"].resampling_time_range = tuple(float(x) for x in tr.replace(":", ",").split(","))
    lv = os.environ.get("CARRY_ACTOR_LINVEL", "")                     # R2 (§15): the actor sees its base velocity
    if lv and "base_lin_vel" in cfg.observations["critic"].terms:
        import dataclasses as _dc
        t = _dc.replace(cfg.observations["critic"].terms["base_lin_vel"])
        t.noise = Unoise(n_min=-0.1, n_max=0.1) if lv == "noisy" else None
        cfg.observations["actor"].terms["base_lin_vel_actor"] = t
    if os.environ.get("CARRY_ARM_REACTION_OBS", "0") == "1":        # R7c/d (§16): predicted arm reaction wrench,
        from humanoid_carry_mjlab.mdp import arm_reaction                 # appended after base_lin_vel_actor
        for g in ("actor", "critic"):
            cfg.observations[g].terms["arm_reaction"] = ObservationTermCfg(func=arm_reaction.arm_reaction_obs)
    if os.environ.get("CARRY_INTERACTION_HISTORY", "0") == "1":     # H0 (EXPERIMENT_LOG §12): appended last
        from humanoid_carry_mjlab.mdp import interaction_history
        cfg.observations["actor"].terms["interaction_history"] = ObservationTermCfg(
            func=interaction_history.interaction_history)
    return cfg


def _apply_stance(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """EXPERIMENT_LOG §10 (mdp/stance.py): CARRY_START_STAND="lo,hi" starts every training episode standing for
    U(lo, hi) s while the load comes on; CARRY_POSE_LOAD_AWARE=1 replaces the posture reward with one whose walking
    threshold is 0.1 (not 0.5) and whose standing tolerance opens with the hand load (CARRY_POSE_LOAD_REF N)."""
    from humanoid_carry_mjlab.mdp import stance
    # velocity emphasis (EXPERIMENT_LOG §10, B5): training velocity error sat at 0.57-0.71 m/s; the trackers were weight
    # 0.5 / 1.0 with std 0.5, so missing a 0.3 m/s command by half cost almost nothing next to the hand terms
    vw, vs = os.environ.get("CARRY_VEL_WEIGHT", ""), os.environ.get("CARRY_VEL_STD", "")
    for key in ("track_linear_velocity", "track_base_velocity_comp"):
        if key in cfg.rewards:
            if vw:
                cfg.rewards[key].weight = float(vw)
            if vs:
                cfg.rewards[key].params = dict(cfg.rewards[key].params, std=float(vs))
    from humanoid_carry_mjlab.mdp import stance
    if os.environ.get("CARRY_POSE_LOAD_AWARE", "0") == "1" and "pose" in cfg.rewards:
        r = cfg.rewards["pose"]
        r.func = stance.posture_load_aware
        r.params = dict(r.params, walking_threshold=0.1, load_ref=stance.LOAD_REF)
        if "stand_still" in cfg.rewards:
            ss = cfg.rewards["stand_still"]
            ss.func = stance.stand_still_load_aware
            ss.params = dict(ss.params, load_ref=stance.LOAD_REF)
    if stance.START_STAND is not None and not play:
        cfg.events["start_stand_reset"] = EventTermCfg(func=stance.stand_reset, mode="reset", params={})
        cfg.events["start_stand_step"] = EventTermCfg(func=stance.stand_step, mode="interval",
                                                      interval_range_s=(0.0, 0.0), is_global_time=True, params={})


def _apply_hand_orient(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """CARRY_HAND_ORIENT=1 (EXPERIMENT_LOG §10): a commanded palm orientation per hand (palm normal + finger axis,
    heading frame) held under the palm wrench; actor + critic observe the target and the error, appended last.
      CARRY_HAND_ORIENT_WEIGHT        orientation tracking reward weight (default 1.0, std 0.3 rad)
      CARRY_HAND_ORIENT_STEADY_WEIGHT palm angular-velocity steadiness weight (default 0.3)
      CARRY_HAND_ORIENT_PLAY_GRIP     fixed grip in play / eval (inward | up | down | forward; default inward)
    Sampling options in mdp/hand_orient.py (CARRY_HAND_ORIENT_P, _CONE, _T)."""
    if os.environ.get("CARRY_HAND_ORIENT", "0") != "1":
        return
    from humanoid_carry_mjlab.mdp import hand_orient
    for g in ("actor", "critic"):
        cfg.observations[g].terms["hand_orient_target"] = ObservationTermCfg(func=hand_orient.orient_target_obs)
        cfg.observations[g].terms["hand_orient_error"] = ObservationTermCfg(func=hand_orient.orient_error_obs)
    if play:
        cfg.events["hand_orient_play"] = EventTermCfg(
            func=hand_orient.orient_play, mode="reset",
            params={"grip": os.environ.get("CARRY_HAND_ORIENT_PLAY_GRIP", "inward")})
    else:
        cfg.events["hand_orient_reset"] = EventTermCfg(func=hand_orient.orient_reset, mode="reset", params={})
        cfg.events["hand_orient_resample"] = EventTermCfg(func=hand_orient.orient_interval, mode="interval",
                                                          interval_range_s=hand_orient.T_RESAMPLE, params={})
    if float(os.environ.get("CARRY_PALM_TORQUE_MAX", "0")) > 0:
        from humanoid_carry_mjlab.mdp import palm_wrench
        for g in ("actor", "critic"):
            cfg.observations[g].terms["palm_torque_oracle"] = ObservationTermCfg(
                func=palm_wrench.palm_torque_obs, scale=1.0 / 5.0, params={"actor": g == "actor"})
    cfg.rewards["track_hand_orient"] = RewardTermCfg(
        func=hand_orient.track_hand_orientation, weight=float(os.environ.get("CARRY_HAND_ORIENT_WEIGHT", "1.0")),
        params={"std": 0.3, "finger_weight": 0.5})
    cw = float(os.environ.get("CARRY_HAND_ORIENT_COARSE_WEIGHT", "0"))   # G2 (§13): the fine term (std 0.3 rad) is
    if cw > 0:                                                            # ~0 beyond 40 deg, so add a coarse one
        cfg.rewards["track_hand_orient_coarse"] = RewardTermCfg(
            func=hand_orient.track_hand_orientation, weight=cw, params={"std": 1.0, "finger_weight": 0.5})
    fs = os.environ.get("CARRY_HAND_ORIENT_STD", "")
    if fs:
        cfg.rewards["track_hand_orient"].params = dict(cfg.rewards["track_hand_orient"].params, std=float(fs))
    cfg.rewards["palm_ang_steady"] = RewardTermCfg(
        func=hand_orient.palm_angular_steady, weight=float(os.environ.get("CARRY_HAND_ORIENT_STEADY_WEIGHT", "0.3")),
        params={"std": 1.0})


def _apply_uncapped(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """CARRY_UNCAPPED=1: gravity-compensated upper body, wrist range uncapped, physical palm payloads with a
    carrying-performance curriculum, per-episode 0/20 ms action delay, a 2 cm-sensitive tracking reward, force
    field and force command off (docs/EXPERIMENT_LOG.md §5–6). Off by default."""
    if os.environ.get("CARRY_UNCAPPED", "0") != "1":
        return
    import dataclasses as _dc
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from humanoid_carry_mjlab.mdp import uncapped
    old = cfg.actions["joint_pos"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old) if f.init}
    scale = dict(kw["scale"]) if isinstance(kw["scale"], dict) else kw["scale"]
    if isinstance(scale, dict):
        arm_scale = scale.get(".*_shoulder_pitch_joint", 0.4386)
        for k in list(scale):
            if "wrist_pitch" in k or "wrist_yaw" in k:
                scale[k] = arm_scale
        kw["scale"] = scale
    kw["delay_prob"] = 0.0 if play else float(os.environ.get("CARRY_DELAY_PROB", "0.5"))
    cfg.actions["joint_pos"] = uncapped.UncappedJointPositionActionCfg(**kw)
    # force field and force command off: the load is a physical payload now
    hd = cfg.commands["hand_disturbance"]
    hd.curriculum_gate_mode = "fixed"
    hd.curriculum_start_scale = 0.0
    cfg.commands["hand_wrench"].zero_force_prob = 1.0
    for side, idx, site, wrist in (("left", 0, LEFT_HAND_SITE, LEFT_WRIST_BODY), ("right", 1, RIGHT_HAND_SITE, RIGHT_WRIST_BODY)):
        cfg.rewards[f"track_{side}_hand_tight"] = RewardTermCfg(
            func=carry_mdp.track_hand_position, weight=float(os.environ.get("CARRY_TIGHT_HAND_WEIGHT", "1.0")),
            params={"command_name": "hand_pose", "site_name": site, "hand_index": idx, "std": 0.03,
                    "wrist_body_name": wrist})
    if not play:
        cfg.events["palm_payload"] = EventTermCfg(func=uncapped.palm_payload, mode="reset", params={})
        cfg.curriculum["payload"] = CurriculumTermCfg(
            func=uncapped.payload_curriculum,
            params={"max_kg": float(os.environ.get("CARRY_PAYLOAD_MAX_KG", "6.0")),
                    "advance_hand_err_m": float(os.environ.get("CARRY_PAYLOAD_ADVANCE_HAND_M", "0.05"))})


def _apply_palm_wrench(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """CARRY_PALM_WRENCH=1 (on top of CARRY_UNCAPPED=1): a force at each palm in any direction with the exact
    -J^T F feedforward on the waist + arms (mdp/palm_wrench.py, EXPERIMENT_LOG §8). Replaces the palm payload.
      CARRY_PALM_WRENCH_OBS=1        actor + critic observe both hands' force (oracle), appended last
      CARRY_PALM_WRENCH_FF=0         no -J^T F feedforward (gravity compensation only)
      CARRY_PALM_WRENCH_FF_CLIP=1    clip the feedforward at the effort limits (default: unclipped)
      CARRY_PALM_WRENCH_SCHEDULE=0   forces set externally (eval)
      CARRY_PALM_WRENCH_TABLE=<npz>  direction -> static limit table for the magnitude curriculum
      CARRY_PALM_STEADY_WEIGHT       palm-steadiness reward weight (default 0.5)"""
    if os.environ.get("CARRY_PALM_WRENCH", "0") != "1":
        return
    assert os.environ.get("CARRY_UNCAPPED", "0") == "1", "CARRY_PALM_WRENCH needs CARRY_UNCAPPED=1"
    import dataclasses as _dc
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from humanoid_carry_mjlab.mdp import palm_wrench
    old = cfg.actions["joint_pos"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old) if f.init}
    kw["wrench_ff"] = os.environ.get("CARRY_PALM_WRENCH_FF", "1") == "1"
    kw["ff_clip"] = os.environ.get("CARRY_PALM_WRENCH_FF_CLIP", "0") == "1"
    kw["schedule"] = os.environ.get("CARRY_PALM_WRENCH_SCHEDULE", "1") == "1"
    kw["limit_table"] = os.environ.get("CARRY_PALM_WRENCH_TABLE", "")
    cfg.actions["joint_pos"] = palm_wrench.PalmWrenchActionCfg(**kw)
    cfg.events.pop("palm_payload", None)
    cfg.curriculum.pop("payload", None)
    if os.environ.get("CARRY_PALM_WRENCH_OBS", "0") == "1":
        for g in ("actor", "critic"):
            cfg.observations[g].terms["palm_force_oracle"] = ObservationTermCfg(
                func=palm_wrench.palm_force_obs, scale=1.0 / 50.0, params={"actor": g == "actor"})
    cfg.rewards["palm_steady"] = RewardTermCfg(
        func=palm_wrench.palm_steady, weight=float(os.environ.get("CARRY_PALM_STEADY_WEIGHT", "0.5")),
        params={"std": 0.10})
    # second Stage-1 run (EXPERIMENT_LOG §8.6). CARRY_PALM_V2: per-direction curriculum with an along-command speed
    # gate + carried-mass episodes. CARRY_PALM_BALANCE: extended-ZMP observation, privileged balance critic inputs,
    # force-aware capture-point reward, slip penalty at every command (mdp/palm_balance.py). Both appended last.
    if os.environ.get("CARRY_PALM_BALANCE", "0") == "1":
        from humanoid_carry_mjlab.mdp import palm_balance
        for g in ("actor", "critic"):
            cfg.observations[g].terms["balance_zmp"] = ObservationTermCfg(func=palm_balance.balance_obs)
        cfg.observations["critic"].terms["balance_priv"] = ObservationTermCfg(func=palm_balance.balance_privileged)
        cfg.rewards["capture_point_support"] = RewardTermCfg(
            func=palm_balance.capture_point_support, weight=float(os.environ.get("CARRY_CP_WEIGHT", "-1.0")),
            params={"margin": 0.05, "std": 0.10})
        cfg.rewards["foot_slip_any"] = RewardTermCfg(
            func=palm_balance.foot_slip_any, weight=float(os.environ.get("CARRY_SLIP_ANY_WEIGHT", "-1.0")))
    # bottleneck tests (EXPERIMENT_LOG §8.8), both off by default:
    #   CARRY_HAND_REL_WEIGHT>0   tight reward on the left-minus-right palm vector (bar / box geometry), std
    #                             CARRY_HAND_REL_STD (m); pair with CARRY_TIGHT_HAND_WEIGHT=0 to relax the absolute
    #                             targets to the loose (15 cm) compliant term only
    #   CARRY_POSE_STD_SCALE      multiplies every default-posture tolerance (standing 0.05 rad on all joints)
    rel_w = float(os.environ.get("CARRY_HAND_REL_WEIGHT", "0"))
    if rel_w > 0:
        cfg.rewards["hand_relative_tight"] = RewardTermCfg(
            func=carry_mdp.bimanual_relative_hand_error, weight=rel_w,
            params={"command_name": "hand_pose", "left_site_name": LEFT_HAND_SITE,
                    "right_site_name": RIGHT_HAND_SITE, "std": float(os.environ.get("CARRY_HAND_REL_STD", "0.02"))})
    pose_scale = float(os.environ.get("CARRY_POSE_STD_SCALE", "1"))
    if pose_scale != 1.0 and "pose" in cfg.rewards:
        p = cfg.rewards["pose"].params
        for key in ("std_standing", "std_walking", "std_running"):
            if key in p:
                p[key] = {k: v * pose_scale for k, v in p[key].items()}
    if not play:
        if palm_wrench.V2:
            cfg.curriculum["palm_wrench"] = CurriculumTermCfg(func=palm_wrench.palm_wrench_curriculum_v2, params={})
            cfg.events["palm_mass"] = EventTermCfg(func=palm_wrench.palm_mass_episode, mode="reset", params={})
        else:
            cfg.curriculum["palm_wrench"] = CurriculumTermCfg(func=palm_wrench.palm_wrench_curriculum, params={})


def _add_oracle_force_observation(cfg: ManagerBasedRlEnvCfg) -> None:
    """H4/H5 upper-bound finetunes only (docs/EXPERIMENT_LOG.md). Off by default.

    CARRY_ORACLE_FORCE_OBS=true     -> actor also sees the true applied hand force (H4)
    CARRY_ORACLE_FORCE_OBS=expected -> actor also sees the object's expected load (H5)
    Appended LAST so a Stage-2 checkpoint prefix-loads (112 -> 118 dims at H=1).
    """
    mode = os.environ.get("CARRY_ORACLE_FORCE_OBS", "").strip().lower()
    if not mode:
        return
    from humanoid_carry_mjlab.mdp import oracle_force_observations as oracle

    if mode == "true":
        fl, fr = carry_mdp.left_hand_external_force_b, carry_mdp.right_hand_external_force_b
    elif mode == "expected":
        fl, fr = oracle.left_hand_expected_force, oracle.right_hand_expected_force
    else:
        raise ValueError(f"CARRY_ORACLE_FORCE_OBS must be 'true' or 'expected', got {mode!r}")
    actor = cfg.observations["actor"]
    for name, fn in (("oracle_force_left", fl), ("oracle_force_right", fr)):
        actor.terms[name] = ObservationTermCfg(
            func=fn, params={"command_name": "hand_disturbance"}, scale=1.0 / FORCE_CMD_RANGE_N
        )


# Runbook (2026-07-19): torso+arms isolation test. Every literature
# validation of relative/delta joint actions is arm-only manipulation --
# none include legged locomotion, which is exactly where the whole-body
# Phase 2 instability (PLAN_LOG.md, 2026-07-19: vel_xy_err_ema breaking
# silently, reproduced across two seeds, cause still unidentified) lives.
# This tests the literature-matched setting directly: legs held at a
# fixed default stance via the standard PD controller (no RL control over
# leg joints at all, no locomotion command), torso/waist + arms under RL
# control with relative actions, full force-reactive reward stack.
_ISOLATION_ACTION_CLIP = {
    # Same derivation as env_cfg_stage1.py's _DELTA_ACTION_CLIP (Phase 0,
    # 2026-07-19): velocity_limit (rad/s, g1_base/constants.py's
    # ElectricActuator.velocity_limit) x control timestep (0.02s).
    r".*_shoulder_(pitch|roll|yaw)_joint": (-0.74, 0.74),
    r".*_elbow_joint": (-0.74, 0.74),
    r".*_wrist_roll_joint": (-0.74, 0.74),
    r".*_wrist_(pitch|yaw)_joint": (-0.44, 0.44),
    r"waist_yaw_joint": (-0.64, 0.64),
    r"waist_(pitch|roll)_joint": (-0.40, 0.40),
}
_ISOLATION_ARM_TORSO_ACTUATORS = tuple(_ISOLATION_ACTION_CLIP.keys())
_ISOLATION_LEG_JOINTS = (
    r".*_hip_(pitch|yaw)_joint",
    r".*_hip_roll_joint",
    r".*_knee_joint",
    r".*_ankle_(pitch|roll)_joint",
)

# Leg-reflex redesign (2026-07-19): the original isolation test's legs were
# fully rigid (zero active balance correction), and BOTH the relative- and
# absolute-action variants showed identical, complete falling behavior
# (100% of envs fall at least once in the offline diagnostic) -- confirming
# the falling is about leg-rigidity, not the action space, and that Step 1
# as originally built cannot test its own hypothesis. Fix: give hip_pitch/
# roll + ankle_pitch/roll (the classic ankle/hip balance-strategy joints)
# a small RL-controlled range -- NOT this project's hand-tracking
# compliance/K_cmd mechanism (that computes a compliant target from a
# directly-sensed external force at a known contact point; legs have no
# analogous force signal, they need to react to base tilt/angular
# momentum, a different physical quantity -- reusing it would force a
# wrong-shaped tool onto the problem). No new reward term either -- PPO
# learns whatever correction it needs within the small range using the
# reward terms that already exist (body_orientation_l2, body_ang_vel,
# is_terminated). Hip_yaw and knee stay rigidly held exactly as before --
# no stepping capability, still zero locomotion.
#
# Per-step clip alone does NOT bound cumulative drift for a RELATIVE
# action term -- confirmed empirically, not just theorized
# (isolation_leg_reflex_hard_gates.py's adversarial max-action check:
# driving hip_pitch at its +/-0.06 rad/step clip, same sign, every step
# walked it from a -0.312 rad default to +2.85 rad within 100 steps,
# clearly hitting a mechanical limit, not a bounded equilibrium). A
# per-step delta clip only bounds the STEP size, not how far sustained
# same-direction commands can walk the target -- the same failure shape
# this project already found once in the delta-action Phase 2 substep-
# compounding investigation. Fix: use ABSOLUTE actions for the reflex
# joints specifically (a separate action term from the arms/torso, which
# keep relative actions -- that's the actual hypothesis under test).
# `use_default_offset=True` + a small `scale` means ANY raw action value,
# however extreme or sustained, maps to at most `default +/- scale` --
# a hard cap on total displacement by construction, not by hoping the
# empirical test confirms it.
_ISOLATION_LEG_REFLEX_ACTUATORS = (
    r".*_hip_pitch_joint",
    r".*_hip_roll_joint",
    r".*_ankle_(pitch|roll)_joint",
)
_ISOLATION_LEG_REFLEX_SCALE = 0.06
_ISOLATION_LEG_RIGID_JOINTS = (
    r".*_hip_yaw_joint",
    r".*_knee_joint",
)


def _apply_arms_torso_isolation(cfg: ManagerBasedRlEnvCfg, leg_reflex: bool = False) -> None:
    joint_pos_action = cfg.actions["joint_pos"]
    rigid_leg_joints = _ISOLATION_LEG_RIGID_JOINTS if leg_reflex else _ISOLATION_LEG_JOINTS
    # Absolute-action counterpart (2026-07-19, same rigid-leg setup, same
    # disturbance schedule, same offline diagnostic): needed to disambiguate
    # whether Step 1's persistent-falling result is about relative actions
    # or about the rigid-leg design itself (a bipedal robot with locked
    # legs is a tall, narrow, unstabilized object -- not equivalent to the
    # fixed/wheeled bases every cited relative-action paper actually used).
    # Opt-in via CARRY_ISOLATION_ABSOLUTE_ACTIONS=1; default (unset) keeps
    # the relative action space this test was originally built for.
    if os.environ.get("CARRY_ISOLATION_ABSOLUTE_ACTIONS", "0") == "1":
        cfg.actions["joint_pos"] = JointPositionActionCfg(
            entity_name=joint_pos_action.entity_name,
            actuator_names=_ISOLATION_ARM_TORSO_ACTUATORS,
            scale=0.25,  # matches the original whole-body absolute-action scale
            use_default_offset=True,
        )
    else:
        cfg.actions["joint_pos"] = RelativeJointPositionActionCfg(
            entity_name=joint_pos_action.entity_name,
            actuator_names=_ISOLATION_ARM_TORSO_ACTUATORS,
            scale=1.0,
            clip=dict(_ISOLATION_ACTION_CLIP),
        )
    if leg_reflex:
        # Separate action term, deliberately ABSOLUTE regardless of
        # whether the arms/torso term above is relative or absolute --
        # see the module comment above for why cumulative-drift safety
        # requires this, not a per-step clip on a relative term.
        cfg.actions["leg_reflex"] = JointPositionActionCfg(
            entity_name=joint_pos_action.entity_name,
            actuator_names=_ISOLATION_LEG_REFLEX_ACTUATORS,
            scale=_ISOLATION_LEG_REFLEX_SCALE,
            use_default_offset=True,
        )
    # Entity.clear_state() (scene.reset(), which runs before reset-mode
    # events) zeros joint_pos_target for every joint, including legs --
    # which no action term drives anymore. Without this, the PD
    # controller would target raw angle 0.0 for the legs, not their
    # default stance. Pin it back every reset; nothing else touches
    # these indices afterward, so it holds for the whole episode.
    cfg.events["hold_legs_at_default"] = EventTermCfg(
        func=carry_mdp.hold_joints_at_default,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=rigid_leg_joints)},
    )
    _zero_velocity_command(cfg)
    for key in _WALKING_REWARD_KEYS:
        cfg.rewards.pop(key, None)
    for group in ("actor", "critic"):
        cfg.observations[group].terms.pop("phase", None)

    # The frozen estimator's `actor_base` mirror group (see
    # _add_frozen_estimator_observation) is hard-tied to the standard
    # 29-dim-action layout it was trained against -- shrinking the live
    # action space to 17 dims breaks that dimensional match (confirmed
    # directly: RuntimeError, 100 vs. the estimator's trained 112, caught
    # by the hard-gate script before any training). Swapping in
    # ground-truth force to route around this was rejected on review: the
    # estimator is exactly what the deployed system will actually have,
    # and this test needs to validate relative actions against that real,
    # imperfect signal -- not against a privileged one that changes what
    # the test is even measuring. Fix the mismatch at its source instead:
    # keep the estimator genuinely in the loop, but reconstruct the
    # actor_base group's "actions" slot as a full 29-dim vector (legs
    # zero-padded -- "no commanded delta," the correct value for joints
    # genuinely not moving under RL control) rather than the raw 17-dim
    # live action tensor.
    if "actor_base" in cfg.observations:
        action_names = ("joint_pos", "leg_reflex") if leg_reflex else "joint_pos"
        cfg.observations["actor_base"].terms["actions"] = ObservationTermCfg(
            func=carry_mdp.padded_action_for_estimator,
            params={"action_name": action_names, "num_total_joints": 29},
        )


def unitree_g1_arms_torso_isolation_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Torso+arms manipulation only, legs fixed -- the literature-matched
    isolation test for the relative-action runbook (see module docstring
    above `_apply_arms_torso_isolation`)."""
    cfg = unitree_g1_force_reactive_flat_env_cfg(play=play)
    _apply_arms_torso_isolation(cfg)
    return cfg


def unitree_g1_arms_torso_isolation_leg_reflex_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Torso+arms isolation, redesigned: hip_pitch/roll + ankle_pitch/roll
    get a small RL-controlled range for balance correction (hip_yaw/knee
    stay rigidly held, still zero locomotion/stepping) -- see the
    leg-reflex module comment above `_apply_arms_torso_isolation` for why
    this redesign was needed (both action-space variants of the original,
    fully-rigid-legs test showed identical 100% falling)."""
    cfg = unitree_g1_force_reactive_flat_env_cfg(play=play)
    _apply_arms_torso_isolation(cfg, leg_reflex=True)
    return cfg
