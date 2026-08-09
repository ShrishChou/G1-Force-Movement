"""Simulated hand force disturbances for Stage 2 training.

Implements the ramp-hold-ramp external force schedule shared by UniFP and
ForceControl.  Two regimes:

* **carry** — sustained, mostly vertical load on both hands (box weight).
* **push** — horizontal resistance correlated with forward ``v_base_cmd``.

Ground-truth net wrench applied to each wrist is stored on the term and read
by reward / critic functions.  This is privileged sim information.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from humanoid_carry_mjlab.constants import (
    DEFAULT_BOX_HAND_SEPARATION_M,
    FORCE_FIELD_KD,
    FORCE_FIELD_KP,
    FORCE_HOLD_S,
    FORCE_RAMP_S,
    FORCE_ZERO_S,
    LEFT_HAND_SITE,
    LEFT_WRIST_BODY,
    RIGHT_HAND_SITE,
    RIGHT_WRIST_BODY,
)
from humanoid_carry_mjlab.mdp.torque_curriculum import (
    HandJacobianComputer,
    build_joint_torque_limits,
    clamp_to_torque_feasible,
    sample_axis_ratio,
    torque_feasible_force_bound,
)
from humanoid_carry_mjlab.rl.residual_actor import LEFT_ARM_SLICE, RIGHT_ARM_SLICE

if TYPE_CHECKING:
    import viser
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class DisturbanceRegime(enum.IntEnum):
    CARRY = 0
    PUSH = 1


class DisturbanceEvalMode(enum.IntEnum):
    """How per-env disturbances are shaped for estimator eval splits."""

    COUPLED = 0
    SINGLE_LEFT = 1
    SINGLE_RIGHT = 2


# Metrics keys that represent the single most recent COMPLETE periodic
# deterministic evaluation (a population-level scalar broadcast to every
# env by report_deterministic_eval_multi), not a per-env-episode running
# quantity -- see HandForceFieldCommand.reset()'s override below for why
# these must be exempted from the base CommandTerm.reset()'s generic
# per-env metric zeroing.
_DET_EVAL_METRIC_KEYS = (
    "det_eval_vx_err",
    "det_eval_vy_err",
    "det_eval_yaw_err",
    "det_eval_hand_left_err",
    "det_eval_hand_right_err",
    "det_eval_fall_rate",
)


def compute_det_eval_tracking_errors(
    env, velocity_command_name: str, hand_pose_command_name: str
) -> dict[str, torch.Tensor]:
    """Stateless (no EMA, no side effects), per-env-per-step error tensors
    for vx, vy, yaw-rate, and left/right hand tracking -- used ONLY by the
    deterministic multi-metric curriculum eval (2026-07-22,
    ``MultiAgentOnPolicyRunner._run_deterministic_curriculum_eval`` /
    ``report_deterministic_eval_multi``). Deliberately separate from
    ``_observe_vel_xy_tracking``/``_observe_hand_tracking``'s own
    stochastic-EMA bookkeeping (mean SUM-OF-SQUARES, vx+vy COMBINED into
    one scalar) -- this investigation found that combined stochastic
    metric overstated real degradation by 5-8x, and per explicit
    instruction the new deterministic gate must track vx, vy, yaw, and
    each hand as SEPARATE mean-ABSOLUTE-error signals (vx is the primary
    drift source while yaw can improve; a combined scalar would hide
    exactly that). Returns per-env tensors, not a reduced scalar, so the
    caller can accumulate over many eval steps before reducing once at
    the end.
    """
    from humanoid_carry_mjlab.mdp.observations import hand_tracking_error_left, hand_tracking_error_right

    robot = env.scene["robot"]
    twist = env.command_manager.get_command(velocity_command_name)
    v_actual = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)
    # Body-frame, matching mjlab.tasks.velocity.mdp.rewards.track_angular_
    # velocity's own convention (root_link_ang_vel_b) -- 2026-07-23 fix
    # (Step 3 of the post-Step-7 yaw investigation): this previously read
    # root_link_ang_vel_w (world-frame), a real frame inconsistency
    # between what the REWARD optimizes and what this deterministic
    # evaluator/gate measured. Quantified directly on Combined_BC_final
    # (256-env matched rollout): the discrepancy is real but small
    # (world-frame yaw_err 0.138 vs body-frame 0.135, ~2-3% relative) --
    # not the primary driver of the observed yaw regression, but a
    # genuine consistency bug worth fixing regardless, since "does the
    # evaluator measure the same thing the reward optimizes" should never
    # depend on how upright the robot happens to be.
    yaw_actual = robot.data.root_link_ang_vel_b[:, 2]
    vx_err = (v_actual[:, 0] - twist[:, 0]).abs()
    vy_err = (v_actual[:, 1] - twist[:, 1]).abs()
    yaw_err = (yaw_actual - twist[:, 2]).abs()
    left_err = hand_tracking_error_left(env, LEFT_HAND_SITE, hand_pose_command_name).norm(dim=-1)
    right_err = hand_tracking_error_right(env, RIGHT_HAND_SITE, hand_pose_command_name).norm(dim=-1)
    return {
        "vx_err": vx_err,
        "vy_err": vy_err,
        "yaw_err": yaw_err,
        "hand_left_err": left_err,
        "hand_right_err": right_err,
    }


def ramp_hold_ramp_scale(
    phase_timer: torch.Tensor,
    ramp_duration: torch.Tensor,
    hold_duration: torch.Tensor,
) -> torch.Tensor:
    """Ramp-up → hold → ramp-down multiplier in [0, 1].

    Single source of truth for the disturbance schedule: shared by this
    module's hand forcefield and by ``torso_force_field.py``'s Stage-1 torso
    wrench (which used to carry a verbatim copy).
    """
    t = phase_timer
    ramp = ramp_duration
    hold = hold_duration
    total = 2.0 * ramp + hold
    scale = torch.clamp(t / torch.clamp(ramp, min=1e-3), 0.0, 1.0)
    in_hold = (t >= ramp) & (t < ramp + hold)
    scale = torch.where(in_hold, torch.ones_like(scale), scale)
    t_down = t - (ramp + hold)
    down = 1.0 - torch.clamp(t_down / torch.clamp(ramp, min=1e-3), 0.0, 1.0)
    in_down = t >= ramp + hold
    scale = torch.where(in_down, down, scale)
    scale = torch.where(t >= total + FORCE_ZERO_S, torch.zeros_like(scale), scale)
    return scale


class HandForceFieldCommand(CommandTerm):
    """Applies per-hand external wrenches and exposes ground-truth forces."""

    cfg: HandForceFieldCommandCfg

    def __init__(self, cfg: HandForceFieldCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]

        left_site_ids, _ = self.robot.find_sites((LEFT_HAND_SITE,), preserve_order=True)
        right_site_ids, _ = self.robot.find_sites((RIGHT_HAND_SITE,), preserve_order=True)
        left_body_ids, _ = self.robot.find_bodies((LEFT_WRIST_BODY,), preserve_order=True)
        right_body_ids, _ = self.robot.find_bodies((RIGHT_WRIST_BODY,), preserve_order=True)
        self._left_site_id = int(left_site_ids[0])
        self._right_site_id = int(right_site_ids[0])
        self._left_body_id = int(left_body_ids[0])
        self._right_body_id = int(right_body_ids[0])

        # Torque-limit-aware force curriculum (DUAL_AGENT_DESIGN.md section
        # 10, task #86; rescoped 2026-07-21 per FALCON_PORT_ANALYSIS.md item
        # 3, confirmed directly against FALCON's own source
        # (_calculate_max_ee_forces): each hand's Jacobian/torque-limit
        # computation is scoped to THAT ARM'S OWN 7 joints only (never the
        # shared waist, never the other arm) -- left_arm_dof_indices/
        # right_arm_dof_indices are disjoint by construction in FALCON's
        # code too. This removes the need for a headroom_fraction
        # hands-split (the two hands' joint sets no longer overlap at all)
        # and is why FALCON's own commented-out waist-torque-scaling code
        # was apparently never needed in practice.
        # Opt-in, off by default (this project's standing convention for
        # new levers). Built once here, reused every _update_command call.
        self._left_jac_computer: HandJacobianComputer | None = None
        self._right_jac_computer: HandJacobianComputer | None = None
        self._left_joint_torque_limits: torch.Tensor | None = None
        self._right_joint_torque_limits: torch.Tensor | None = None
        if self.cfg.use_torque_aware_curriculum:
            left_arm_joint_ids = torch.arange(
                LEFT_ARM_SLICE.start, LEFT_ARM_SLICE.stop, device=self.device, dtype=torch.long
            )
            right_arm_joint_ids = torch.arange(
                RIGHT_ARM_SLICE.start, RIGHT_ARM_SLICE.stop, device=self.device, dtype=torch.long
            )
            self._left_jac_computer = HandJacobianComputer(env, self.robot, left_arm_joint_ids)
            self._right_jac_computer = HandJacobianComputer(env, self.robot, right_arm_joint_ids)
            all_joint_torque_limits = build_joint_torque_limits(self.robot, self.device)
            self._left_joint_torque_limits = all_joint_torque_limits[LEFT_ARM_SLICE]
            self._right_joint_torque_limits = all_joint_torque_limits[RIGHT_ARM_SLICE]
            # write_external_wrench_to_sim's body_ids are entity-LOCAL (see
            # its own docstring/usage below); mujoco_warp's jac() needs the
            # sim-GLOBAL body id -- confirmed by reading
            # differential_ik.py's _resolve_frame, which does the same
            # local->global conversion before ever calling jac().
            self._left_body_id_global = int(self.robot.indexing.body_ids[self._left_body_id].item())
            self._right_body_id_global = int(self.robot.indexing.body_ids[self._right_body_id].item())
            # Dirichlet(1,1,1)-sampled per-axis ratio (FALCON's Eq. 5),
            # resampled once per force cycle in _resample_command below,
            # not every step.
            self._left_force_axis_ratio = sample_axis_ratio(self.num_envs, self.device)
            self._right_force_axis_ratio = sample_axis_ratio(self.num_envs, self.device)

        pos_ratio_lo, pos_ratio_hi = self.cfg.force_pos_ratio_range
        if (pos_ratio_lo, pos_ratio_hi) != (0.0, 0.0) and self.cfg.use_torque_aware_curriculum:
            raise ValueError(
                "force_pos_ratio_range != (0.0, 0.0) together with use_torque_aware_curriculum=True is "
                "not yet supported: the torque-feasibility clamp only bounds the translational-Jacobian "
                "force contribution, not the extra rotational-Jacobian torque this off-CoM application "
                "point introduces, so combining both would silently invalidate the clamp's safety "
                "guarantee. Extend torque_feasible_force_bound to account for the rotational Jacobian "
                "before enabling both together."
            )
        # Force application point randomization (FALCON port #6): resampled
        # once per force cycle in _resample_command below, initialized here
        # to the range midpoint (matching FALCON's own init-time convention).
        self._left_force_pos_ratio = torch.full(
            (self.num_envs,), (pos_ratio_lo + pos_ratio_hi) / 2.0, device=self.device
        )
        self._right_force_pos_ratio = torch.full(
            (self.num_envs,), (pos_ratio_lo + pos_ratio_hi) / 2.0, device=self.device
        )

        self.regime = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase_timer = torch.zeros(self.num_envs, device=self.device)
        self.ramp_duration = torch.ones(self.num_envs, device=self.device)
        self.hold_duration = torch.full((self.num_envs,), FORCE_HOLD_S, device=self.device)
        self.target_force_b = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.applied_force_b = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.spring_setpoint_b = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self._use_spring = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_hand_pos_b = torch.zeros(self.num_envs, 2, 3, device=self.device)

        self.eval_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics["force_left_mag"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["force_right_mag"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frac_carry"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frac_push"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frac_coupled_load"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frac_single_left_eval"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frac_single_right_eval"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["schedule_scale"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["curriculum_scale"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["fall_rate_ema"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["deterministic_fall_rate_ema"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["vel_xy_err_ema"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hand_err_ema"] = torch.zeros(self.num_envs, device=self.device)
        # Deterministic multi-metric gate's latest per-metric readings
        # (2026-07-22) -- logged unconditionally (0 when the gate is off
        # or before the first eval fires), matching this file's existing
        # convention for every other metric key. Scalar-per-env (broadcast
        # of one global value), same pattern as fall_rate_ema etc.
        self.metrics["det_eval_vx_err"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["det_eval_vy_err"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["det_eval_yaw_err"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["det_eval_hand_left_err"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["det_eval_hand_right_err"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["det_eval_fall_rate"] = torch.zeros(self.num_envs, device=self.device)
        # Torque-aware curriculum metrics (task #86) -- declared
        # unconditionally (stay at 0 when use_torque_aware_curriculum is
        # off), matching this file's existing convention for every other
        # metric key.
        self.metrics["torque_bound_left_mean"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["torque_bound_right_mean"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["torque_clamp_active_left"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["torque_clamp_active_right"] = torch.zeros(self.num_envs, device=self.device)

        # Performance-gated curriculum state (updated from termination outcomes).
        floor = float(self.cfg.curriculum_min_scale)
        self._curriculum_scale_value = min(1.0, max(floor, float(self.cfg.curriculum_start_scale)))
        # Start EMA in the hold band so a cold resume neither advances (EMA=0)
        # nor retreats (EMA=1) before real episode outcomes arrive.
        advance = float(self.cfg.curriculum_advance_fall_rate)
        retreat = float(self.cfg.curriculum_retreat_fall_rate)
        self._fall_rate_ema = 0.5 * (advance + retreat)
        # Same cold-start convention as _fall_rate_ema, for the deterministic-
        # eval gate (see curriculum_use_deterministic_eval).
        self._deterministic_fall_rate_ema = 0.5 * (advance + retreat)
        # Start vel-error EMA below retreat threshold so it only engages after
        # real tracking degradation is observed (not on resume cold-start).
        self._vel_xy_err_ema = 0.0
        # Same convention, for the composite advancement gate's hand-tracking
        # term (DUAL_AGENT_DESIGN.md section 11).
        self._hand_err_ema = 0.0
        self._fall_event_count = 0
        self._episode_end_count = 0
        self._steps_since_curriculum_change = 0
        self._curriculum_updates_enabled = True
        # Burn-in: observe falls / update EMA, but freeze scale changes.
        self._curriculum_burnin_remaining = int(self.cfg.curriculum_burnin_env_steps)

        # Deterministic multi-metric gate state (2026-07-22): per-metric
        # consecutive-FAILING-eval-event streaks (retreat trigger) and one
        # consecutive-ALL-PASSING-eval-event streak (advance trigger).
        # Event-counted (one increment per periodic deterministic eval),
        # NOT per env-step -- deliberately a different cadence from
        # _fall_rate_ema's per-step EMA, since "two consecutive
        # evaluations" means two separate eval events.
        self._det_advance_streak = 0
        self._det_retreat_streaks: dict[str, int] = {
            "fall_rate": 0,
            "vx_err": 0,
            "vy_err": 0,
            "yaw_err": 0,
            "hand_left_err": 0,
            "hand_right_err": 0,
        }
        self._latest_det_eval_metrics: dict[str, float] | None = None

        # Set by create_gui() when the viewer is active.
        self._manual_enabled: viser.GuiCheckboxHandle | None = None
        self._manual_sliders: list[viser.GuiSliderHandle] = []
        self._manual_get_env_idx: Callable[[], int] | None = None

    @property
    def command(self) -> torch.Tensor:
        """Flattened applied forces for optional logging: [F_L(3), F_R(3)]."""
        return self.applied_force_b.reshape(self.num_envs, 6)

    @property
    def left_applied_force_b(self) -> torch.Tensor:
        return self.applied_force_b[:, 0, :]

    @property
    def right_applied_force_b(self) -> torch.Tensor:
        return self.applied_force_b[:, 1, :]

    def _clamp_to_torque_feasible(
        self, left_f_w: torch.Tensor, right_f_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bound each hand's WORLD-frame force per axis to what the current
        pose's torque budget allows (DUAL_AGENT_DESIGN.md section 10),
        evaluated fresh every call (current pose, not resample-time pose).
        Each hand's Jacobian/torque-limit is scoped to THAT ARM'S OWN 7
        joints only (see __init__'s comment) -- the two hands' budgets are
        independent, no hands-split needed.
        """
        assert self._left_jac_computer is not None and self._right_jac_computer is not None
        left_pos_w = self.robot.data.site_pos_w[:, self._left_site_id, :]
        right_pos_w = self.robot.data.site_pos_w[:, self._right_site_id, :]
        left_tau_nominal = self._env.sim.data.qfrc_bias[:, self._left_jac_computer._joint_dof_ids]
        right_tau_nominal = self._env.sim.data.qfrc_bias[:, self._right_jac_computer._joint_dof_ids]

        left_jacp = self._left_jac_computer.compute_jacp(self._left_body_id_global, left_pos_w)
        left_bound = torque_feasible_force_bound(
            left_jacp,
            left_tau_nominal,
            self._left_joint_torque_limits,
            self.cfg.torque_safety_alpha,
            self._left_force_axis_ratio,
        )
        right_jacp = self._right_jac_computer.compute_jacp(self._right_body_id_global, right_pos_w)
        right_bound = torque_feasible_force_bound(
            right_jacp,
            right_tau_nominal,
            self._right_joint_torque_limits,
            self.cfg.torque_safety_alpha,
            self._right_force_axis_ratio,
        )

        self.metrics["torque_bound_left_mean"] = left_bound.mean(dim=-1)
        self.metrics["torque_bound_right_mean"] = right_bound.mean(dim=-1)
        clamped_left = clamp_to_torque_feasible(left_f_w, left_bound)
        clamped_right = clamp_to_torque_feasible(right_f_w, right_bound)
        self.metrics["torque_clamp_active_left"] = (clamped_left != left_f_w).any(dim=-1).float()
        self.metrics["torque_clamp_active_right"] = (clamped_right != right_f_w).any(dim=-1).float()
        return clamped_left, clamped_right

    def _hand_site_pos_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        base_pos = self.robot.data.root_link_pos_w
        base_quat = self.robot.data.root_link_quat_w
        left_w = self.robot.data.site_pos_w[:, self._left_site_id, :]
        right_w = self.robot.data.site_pos_w[:, self._right_site_id, :]
        left_b = quat_apply_inverse(base_quat, left_w - base_pos)
        right_b = quat_apply_inverse(base_quat, right_w - base_pos)
        return left_b, right_b

    def _schedule_scale(self) -> torch.Tensor:
        """Ramp-up → hold → ramp-down multiplier in [0, 1]."""
        return ramp_hold_ramp_scale(self.phase_timer, self.ramp_duration, self.hold_duration)

    def _curriculum_scale(self) -> float:
        """Global disturbance intensity in ``[start, 1]``.

        Default mode is **fall-rate gated**: advance only when a rolling EMA of
        ``fell_over / episode_ends`` stays below ``curriculum_advance_fall_rate``,
        hold in a deadband, and step back if falls spike. This targets the v4
        5k/11k failure (curriculum outpaced competence) instead of guessing a
        fixed step count.

        Set ``curriculum_gate_mode="steps"`` to restore the old linear schedule
        over ``curriculum_env_steps`` (debug / ablations only).

        Set ``curriculum_gate_mode="fixed"`` (2026-07-20, fixed-difficulty
        consolidation experiments) to pin the scale at exactly
        ``curriculum_start_scale`` forever -- deliberately reads the cfg
        value directly rather than ``_curriculum_scale_value``, so it is
        immune to whatever scale got restored from a resumed checkpoint's
        curriculum state. ``_update_gated_curriculum`` already no-ops for
        any mode other than "falls", so no change needed there.

        Mass range is intentionally **not** ramped here — keep ``carry_mass_*``
        fixed for a phase so ``curriculum_scale`` stays a single physical axis.
        """
        if self.cfg.curriculum_gate_mode == "steps":
            start = float(self.cfg.curriculum_start_scale)
            if start >= 1.0:
                return 1.0
            steps = float(getattr(self._env, "common_step_counter", 0))
            progress = min(1.0, steps / max(float(self.cfg.curriculum_env_steps), 1.0))
            return start + (1.0 - start) * progress
        if self.cfg.curriculum_gate_mode == "fixed":
            return float(self.cfg.curriculum_start_scale)
        return float(self._curriculum_scale_value)

    def curriculum_state_dict(self) -> dict:
        """Fall-gated curriculum scalars, for round-tripping through a checkpoint's
        ``infos`` dict (same pattern as ``env_state``/``common_step_counter`` in
        ``mjlab.rl.runner``) so a resume continues from the actual curriculum
        level instead of re-paying the from-scratch climb every time."""
        return {
            "curriculum_scale_value": float(self._curriculum_scale_value),
            "fall_rate_ema": float(self._fall_rate_ema),
            "deterministic_fall_rate_ema": float(self._deterministic_fall_rate_ema),
            "fall_event_count": int(self._fall_event_count),
            "episode_end_count": int(self._episode_end_count),
            "steps_since_curriculum_change": int(self._steps_since_curriculum_change),
            "curriculum_burnin_remaining": int(self._curriculum_burnin_remaining),
            "det_advance_streak": int(self._det_advance_streak),
            "det_retreat_streaks": dict(self._det_retreat_streaks),
            "latest_det_eval_metrics": dict(self._latest_det_eval_metrics) if self._latest_det_eval_metrics else None,
        }

    def report_deterministic_eval(self, fall_rate: float) -> None:
        """Feed a periodic deterministic-policy eval's fall rate into the
        gate (see ForceEstimatorPPO._run_deterministic_curriculum_eval).
        Only used for gating when curriculum_use_deterministic_eval=True;
        _fall_rate_ema keeps updating from the raw stochastic rollout
        regardless, for comparison/logging."""
        alpha = float(self.cfg.curriculum_deterministic_eval_alpha)
        self._deterministic_fall_rate_ema = (1.0 - alpha) * self._deterministic_fall_rate_ema + alpha * fall_rate

    def report_deterministic_eval_multi(self, metrics: dict) -> None:
        """Feed one full periodic deterministic-eval EVENT's metrics
        (``fall_rate``, ``vx_err``, ``vy_err``, ``yaw_err``,
        ``hand_left_err``, ``hand_right_err`` -- all plain floats, computed
        by ``MultiAgentOnPolicyRunner._run_deterministic_curriculum_eval``
        from the SAME deterministic rollout that also produces
        ``fall_rate``) into the 2026-07-22 multi-metric gate.

        Always records the latest reading (for logging/hard-gate
        verification) regardless of whether the gate itself is enabled --
        mirrors ``report_deterministic_eval``'s own always-update-EMA
        convention. The actual advance/retreat DECISION only happens when
        ``curriculum_deterministic_multi_metric`` is on, gated on
        ``curriculum_gate_mode == "falls"`` same as the EMA-based gate,
        and is made ONCE per call (one eval event), not per env-step --
        deliberately a different mechanism from ``_update_gated_curriculum``,
        which is guarded to no-op entirely when this flag is set (see
        below) so the two decision paths never both act on the same
        curriculum_scale in the same step.
        """
        self._latest_det_eval_metrics = dict(metrics)
        for key in ("fall_rate", "vx_err", "vy_err", "yaw_err", "hand_left_err", "hand_right_err"):
            self.metrics[f"det_eval_{key}"] = torch.full((self.num_envs,), float(metrics[key]), device=self.device)

        if not self.cfg.curriculum_deterministic_multi_metric:
            return
        if self.cfg.curriculum_gate_mode != "falls":
            return

        # Minimum inter-action dwell (2026-07-23 fix, ported from the OLD
        # EMA-based gate's curriculum_min_dwell_env_steps): the Step 7 run
        # showed this gate retreating at EVERY eval event (every 200
        # iterations, the minimum possible cadence) because nothing
        # enforced a cooldown between actions -- unlike
        # _update_gated_curriculum, which never lets curriculum_scale
        # change again until curriculum_min_dwell_env_steps has elapsed.
        # _steps_since_curriculum_change is the SAME shared counter that
        # function increments every env-step (restructured above to run
        # unconditionally for exactly this reason); reset to 0 below
        # whenever THIS gate acts, exactly mirroring the old gate's own
        # convention. While inside dwell: the metrics are still logged
        # (above, unconditionally) but streak counters are NOT
        # incremented and no action is evaluated at all -- a metric that
        # recovers during dwell is judged fresh, from 0, the first time
        # streak-counting resumes after dwell clears, and a persistently
        # bad metric needs a full fresh `curriculum_deterministic_
        # consecutive_evals` streak post-dwell before it can act again.
        if self._steps_since_curriculum_change < int(self.cfg.curriculum_min_dwell_env_steps):
            return

        cfg = self.cfg
        advance_ok = {
            "fall_rate": metrics["fall_rate"] < float(cfg.curriculum_advance_fall_rate),
            "vx_err": metrics["vx_err"] < float(cfg.curriculum_advance_vx_error),
            "vy_err": metrics["vy_err"] < float(cfg.curriculum_advance_vy_error),
            "yaw_err": metrics["yaw_err"] < float(cfg.curriculum_advance_yaw_error),
            "hand_left_err": metrics["hand_left_err"] < float(cfg.curriculum_advance_hand_left_error),
            "hand_right_err": metrics["hand_right_err"] < float(cfg.curriculum_advance_hand_right_error),
        }
        retreat_bad = {
            "fall_rate": metrics["fall_rate"] > float(cfg.curriculum_retreat_fall_rate),
            "vx_err": metrics["vx_err"] > float(cfg.curriculum_retreat_vx_error),
            "vy_err": metrics["vy_err"] > float(cfg.curriculum_retreat_vy_error),
            "yaw_err": metrics["yaw_err"] > float(cfg.curriculum_retreat_yaw_error),
            "hand_left_err": metrics["hand_left_err"] > float(cfg.curriculum_retreat_hand_left_error),
            "hand_right_err": metrics["hand_right_err"] > float(cfg.curriculum_retreat_hand_right_error),
        }

        need = int(cfg.curriculum_deterministic_consecutive_evals)
        for name, bad in retreat_bad.items():
            self._det_retreat_streaks[name] = self._det_retreat_streaks.get(name, 0) + 1 if bad else 0
        should_retreat = any(streak >= need for streak in self._det_retreat_streaks.values())

        all_pass = all(advance_ok.values())
        self._det_advance_streak = self._det_advance_streak + 1 if all_pass else 0
        should_advance = self._det_advance_streak >= need

        floor = float(cfg.curriculum_min_scale)
        step = float(cfg.curriculum_scale_step)
        self._curriculum_scale_value = min(1.0, max(floor, float(self._curriculum_scale_value)))
        if should_retreat:
            new_scale = max(floor, self._curriculum_scale_value - step)
            if new_scale < self._curriculum_scale_value - 1e-9:
                self._curriculum_scale_value = new_scale
            # Reset both streaks AND re-arm the full dwell after any
            # action -- exactly the EMA gate's own convention
            # (_steps_since_curriculum_change = 0 on every scale change).
            self._det_retreat_streaks = {k: 0 for k in self._det_retreat_streaks}
            self._det_advance_streak = 0
            self._steps_since_curriculum_change = 0
        elif should_advance:
            new_scale = min(1.0, self._curriculum_scale_value + step)
            if new_scale > self._curriculum_scale_value + 1e-9:
                self._curriculum_scale_value = new_scale
            self._det_advance_streak = 0
            self._steps_since_curriculum_change = 0

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        """Override ``CommandTerm.reset()`` (mjlab.managers.command_manager),
        which generically zeros EVERY ``self.metrics`` entry for resetting
        envs -- correct for genuinely per-episode metrics, but wrong for
        ``_DET_EVAL_METRIC_KEYS`` (2026-07-22): those represent the single
        most recent COMPLETE periodic deterministic evaluation (a
        population-level scalar broadcast to every env by
        ``report_deterministic_eval_multi``), not a per-env-episode running
        quantity. Confirmed as the root cause of a display-only artifact
        (the logged value decayed toward 0 as individual envs reset between
        eval events, worst right before the next scheduled refresh) --
        non-gate-affecting (the gate reads fresh values passed directly to
        ``report_deterministic_eval_multi``, never reads back
        ``self.metrics``), but corrupted the tensorboard trace for any
        trajectory analysis. Fix: snapshot these specific keys before
        calling the base reset, restore them after -- every OTHER metric
        still resets exactly as before, unaffected.
        """
        preserved = {k: self.metrics[k][env_ids].clone() for k in _DET_EVAL_METRIC_KEYS if k in self.metrics}
        extras = super().reset(env_ids)
        for k, v in preserved.items():
            self.metrics[k][env_ids] = v
        return extras

    def load_curriculum_state_dict(self, state: dict) -> None:
        self._curriculum_scale_value = float(state["curriculum_scale_value"])
        if "deterministic_fall_rate_ema" in state:
            self._deterministic_fall_rate_ema = float(state["deterministic_fall_rate_ema"])
        self._fall_rate_ema = float(state["fall_rate_ema"])
        self._fall_event_count = int(state["fall_event_count"])
        self._episode_end_count = int(state["episode_end_count"])
        self._steps_since_curriculum_change = int(state["steps_since_curriculum_change"])
        self._curriculum_burnin_remaining = int(state["curriculum_burnin_remaining"])
        if "det_advance_streak" in state:
            self._det_advance_streak = int(state["det_advance_streak"])
        if "det_retreat_streaks" in state:
            self._det_retreat_streaks = dict(state["det_retreat_streaks"])
        if state.get("latest_det_eval_metrics"):
            self._latest_det_eval_metrics = dict(state["latest_det_eval_metrics"])
            for key in ("fall_rate", "vx_err", "vy_err", "yaw_err", "hand_left_err", "hand_right_err"):
                if key in self._latest_det_eval_metrics:
                    self.metrics[f"det_eval_{key}"] = torch.full(
                        (self.num_envs,), float(self._latest_det_eval_metrics[key]), device=self.device
                    )

    def _observe_episode_outcomes(self) -> None:
        """Update fall-rate EMA from this step's termination flags (if available)."""
        tm = getattr(self._env, "termination_manager", None)
        if tm is None:
            return
        try:
            fell = tm.get_term("fell_over")
        except (ValueError, KeyError):
            return
        dones = tm.dones
        if not bool(dones.any()):
            return
        n_end = int(dones.sum().item())
        n_fall = int(fell[dones].sum().item())
        self._episode_end_count += n_end
        self._fall_event_count += n_fall
        batch_rate = n_fall / max(n_end, 1)
        alpha = float(self.cfg.curriculum_fall_ema_alpha)
        self._fall_rate_ema = (1.0 - alpha) * self._fall_rate_ema + alpha * batch_rate

    def _observe_vel_xy_tracking(self) -> None:
        """Update EMA of planar velocity tracking error (for secondary gate)."""
        twist = self._env.command_manager.get_command(self.cfg.velocity_command_name)
        if twist is None:
            return
        v_cmd = twist[:, :2]
        v_actual = quat_apply_inverse(self.robot.data.root_link_quat_w, self.robot.data.root_link_lin_vel_w)[:, :2]
        # Match Metrics/twist/error_vel_xy convention: mean sum-of-squares.
        err = torch.sum(torch.square(v_actual - v_cmd), dim=-1).mean().item()
        alpha = float(self.cfg.curriculum_fall_ema_alpha)
        self._vel_xy_err_ema = (1.0 - alpha) * self._vel_xy_err_ema + alpha * err

    def _observe_hand_tracking(self) -> None:
        """Update EMA of hand-position tracking error (composite advancement
        gate, DUAL_AGENT_DESIGN.md section 11 -- direct fix for the
        whole-body-residual Case-4 finding: fall rate alone improving while
        hand-tracking quality silently degrades). Same treatment as
        ``_observe_vel_xy_tracking``, mean sum-of-squares error averaged
        across both hands.

        2026-07-22 frame-consistency fix (see PLAN_LOG.md): routed through
        `observations.hand_tracking_error_left/right` -- the SAME shared
        helper the actor observation and reward both use -- instead of a
        duplicated, hard-coded pelvis-only computation. This deterministic
        curriculum gate now agrees with the training metric by
        construction, whichever frame (`hand_pose` command term's own
        `torso_relative` field) is active."""
        from humanoid_carry_mjlab.mdp.observations import hand_tracking_error_left, hand_tracking_error_right

        term = self._env.command_manager.get_term(self.cfg.hand_pose_command_name)
        if term is None:
            return
        left_err = hand_tracking_error_left(self._env, LEFT_HAND_SITE, self.cfg.hand_pose_command_name)
        right_err = hand_tracking_error_right(self._env, RIGHT_HAND_SITE, self.cfg.hand_pose_command_name)
        err_left = torch.sum(torch.square(left_err), dim=-1)
        err_right = torch.sum(torch.square(right_err), dim=-1)
        err = (0.5 * (err_left + err_right)).mean().item()
        alpha = float(self.cfg.curriculum_fall_ema_alpha)
        self._hand_err_ema = (1.0 - alpha) * self._hand_err_ema + alpha * err

    def _update_gated_curriculum(self) -> None:
        """Advance / hold / retreat curriculum from measured fall competence.

        Scale may sit at exactly ``1.0`` and still retreat — do not early-return
        on the upper bound (v5 bug: pinned at max forever after first touch).

        Retreat floor is ``curriculum_min_scale`` (not ``curriculum_start_scale``),
        so a resume that *starts* at 1.0 can still step down when falls spike.

        Optional secondary retreat/advance gates on planar velocity tracking
        error (``curriculum_retreat_vel_xy_error``) force the scale toward the
        floor when gait is mediocre even if fall-rate has recovered — used by
        the cheap floor-probe ablation. A third, analogous gate on hand-
        tracking error (``curriculum_retreat_hand_error``/
        ``curriculum_advance_hand_error``, DUAL_AGENT_DESIGN.md section 11)
        exists for the same reason: the whole-body-residual consolidation run
        showed fall rate improving while hand-tracking quality quietly got
        WORSE under a fall-rate-only gate (Case 4, objective conflict) — this
        makes advancement require fall rate AND velocity tracking AND hand
        tracking to all be healthy, not fall rate alone. Both secondary gates
        default to 0.0 (disabled), matching this project's standing
        new-lever-off-by-default convention — existing single-agent runs are
        unaffected unless explicitly opted in.
        """
        if self.cfg.curriculum_gate_mode != "falls":
            return
        if not self._curriculum_updates_enabled:
            return

        floor = float(self.cfg.curriculum_min_scale)
        # Keep scale in [floor, 1] even before gate decisions (resume safety).
        self._curriculum_scale_value = min(1.0, max(floor, float(self._curriculum_scale_value)))

        # Burn-in after resume/start: accumulate EMA at fixed scale first.
        # Runs UNCONDITIONALLY (shared by both gates) -- 2026-07-23 fix:
        # this whole function used to early-return entirely when the
        # deterministic multi-metric gate was active, which meant
        # _steps_since_curriculum_change never incremented at all, so
        # report_deterministic_eval_multi's own dwell check (below) had no
        # counter to read -- the exact Step 7 bug (retreat every single
        # eval event, no cooldown). Only the OLD gate's own EMA-based
        # advance/retreat DECISION is skipped when the new gate is active
        # (see the guard further down); the step-counting/burn-in
        # bookkeeping itself is now shared infrastructure both gates rely
        # on for dwell.
        if self._curriculum_burnin_remaining > 0:
            self._curriculum_burnin_remaining -= 1
            self._steps_since_curriculum_change = 0
            return

        self._steps_since_curriculum_change += 1

        if self.cfg.curriculum_deterministic_multi_metric:
            # Decision-making moves entirely to report_deterministic_eval_
            # multi (event-counted, not per-step) when this flag is on --
            # this per-step EMA path must not also act, or the two
            # mechanisms would fight over the same curriculum_scale. EMAs
            # above still update every step regardless (health/debug
            # logging only); _steps_since_curriculum_change (just
            # incremented above) is the shared dwell clock the new gate
            # reads.
            return

        dwell = int(self.cfg.curriculum_min_dwell_env_steps)
        if self._steps_since_curriculum_change < dwell:
            return
        # Warm up EMA before moving — avoid advancing on empty statistics.
        if self._episode_end_count < int(self.cfg.curriculum_min_episodes):
            return

        rate = self._deterministic_fall_rate_ema if self.cfg.curriculum_use_deterministic_eval else self._fall_rate_ema
        advance_thr = float(self.cfg.curriculum_advance_fall_rate)
        retreat_thr = float(self.cfg.curriculum_retreat_fall_rate)
        step = float(self.cfg.curriculum_scale_step)
        vel_retreat = float(self.cfg.curriculum_retreat_vel_xy_error)
        vel_advance = float(self.cfg.curriculum_advance_vel_xy_error)
        vel_err = self._vel_xy_err_ema
        hand_retreat = float(self.cfg.curriculum_retreat_hand_error)
        hand_advance = float(self.cfg.curriculum_advance_hand_error)
        hand_err = self._hand_err_ema

        should_retreat = (
            rate > retreat_thr
            or (vel_retreat > 0.0 and vel_err > vel_retreat)
            or (hand_retreat > 0.0 and hand_err > hand_retreat)
        )
        # If the vel/hand-advance gates are enabled, require tracking to be
        # healthy on those axes too -- composite advancement gate
        # S = 1[fall_rate < eps_f  and  E_vel < eps_v  and  E_hand < eps_h]
        # (DUAL_AGENT_DESIGN.md section 11) when both are opted in.
        should_advance = (
            rate < advance_thr
            and (vel_advance <= 0.0 or vel_err < vel_advance)
            and (hand_advance <= 0.0 or hand_err < hand_advance)
        )

        if should_retreat:
            # Works from scale==1.0 as well — first retreat step is 1.0 - step.
            new_scale = max(floor, self._curriculum_scale_value - step)
            if new_scale < self._curriculum_scale_value - 1e-9:
                self._curriculum_scale_value = new_scale
                self._steps_since_curriculum_change = 0
        elif should_advance:
            new_scale = min(1.0, self._curriculum_scale_value + step)
            if new_scale > self._curriculum_scale_value + 1e-9:
                self._curriculum_scale_value = new_scale
                self._steps_since_curriculum_change = 0
        # else: deadband → hold
        self._curriculum_scale_value = min(1.0, max(floor, float(self._curriculum_scale_value)))

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        """Resample targets for ``env_ids``.

        All intermediate tensors are indexed in the *local* ``0..n-1`` batch that
        corresponds to ``env_ids``; global IDs are only used when writing into
        full ``(num_envs,)`` buffers.

        Direction is sampled uniformly across the full sphere, independent of
        regime -- matches UniFP's own training distribution (both its
        commanded force and its actual external disturbance are sampled
        broadly, not shaped toward task-specific directions; see
        PLAN_LOG.md, 2026-07-15). Regime controls magnitude only: carry uses
        a measured box-weight range, push uses a measured resistance-scale
        range correlated with commanded forward velocity. Direction is
        shared between hands; per-hand *magnitude* can be asymmetric (see
        below) -- this only models uneven loading, it does not reintroduce
        task-specific direction sampling.

        Asymmetric per-hand magnitude (2026-07-16, "a good first realistic
        asymmetry model" -- not claimed to be the general solution to uneven
        loading; see PLAN_LOG.md):
        - **carry**: episode-level lever-statics load-split. Samples a
          fractional load position ``f`` along the line between the hands
          (``f=0`` -> load at left hand, ``f=1`` -> load at right hand) and
          splits the *total* box weight via the standard two-point-support
          beam formula, ``F_left = W*(1-f)``, ``F_right = W*f`` -- NOT a
          naive spring/distance model (``F = K*(hand-anchor)`` gets this
          backwards: closer to the load would predict *less* force, the
          opposite of real lever statics).
        - **push**: yaw-rate-coupled resistance differential, additive on
          top of the existing forward-velocity-correlated magnitude --
          turning creates a linear-velocity difference between the two
          hands of roughly ``yaw_rate * hand_separation`` (same principle
          as the existing forward-velocity correlation, one more command
          dimension). Grounded in the existing ``DEFAULT_BOX_HAND_SEPARATION_M``
          constant rather than a new arbitrary distance.
        """
        n = len(env_ids)
        if n == 0:
            return

        r = torch.empty(n, device=self.device)
        carry_mask = r.uniform_(0.0, 1.0) < self.cfg.carry_prob
        local_carry = carry_mask.nonzero(as_tuple=False).flatten()
        local_push = (~carry_mask).nonzero(as_tuple=False).flatten()

        mag_left = torch.zeros(n, device=self.device)
        mag_right = torch.zeros(n, device=self.device)

        if len(local_carry) > 0:
            self.regime[env_ids[local_carry]] = int(DisturbanceRegime.CARRY)
            mass = torch.empty(len(local_carry), device=self.device).uniform_(
                self.cfg.carry_mass_min, self.cfg.carry_mass_max
            )
            total_weight = mass * 9.81
            load_frac = torch.empty(len(local_carry), device=self.device).uniform_(
                self.cfg.carry_load_split_range[0], self.cfg.carry_load_split_range[1]
            )
            mag_left[local_carry] = total_weight * (1.0 - load_frac)
            mag_right[local_carry] = total_weight * load_frac

        if len(local_push) > 0:
            self.regime[env_ids[local_push]] = int(DisturbanceRegime.PUSH)
            twist = self._env.command_manager.get_command(self.cfg.velocity_command_name)
            if twist is not None:
                forward = twist[env_ids[local_push], 0].clamp(min=0.0)
                yaw_rate = twist[env_ids[local_push], 2]
            else:
                forward = torch.empty(len(local_push), device=self.device).uniform_(0.0, 1.0)
                yaw_rate = torch.zeros(len(local_push), device=self.device)
            base_mag = forward * self.cfg.push_resistance_scale
            yaw_diff = yaw_rate * DEFAULT_BOX_HAND_SEPARATION_M * self.cfg.push_resistance_scale
            mag_left[local_push] = (base_mag - 0.5 * yaw_diff).clamp(min=0.0)
            mag_right[local_push] = (base_mag + 0.5 * yaw_diff).clamp(min=0.0)

        # Domain randomization: overall disturbance magnitude scale.
        mag_scale = torch.empty(n, device=self.device).uniform_(
            self.cfg.force_magnitude_scale[0], self.cfg.force_magnitude_scale[1]
        )
        mag_left = mag_left * mag_scale
        mag_right = mag_right * mag_scale

        # Direction: uniform over the unit sphere (normalized isotropic
        # Gaussian), regardless of regime -- shared between hands, only
        # magnitude is asymmetric.
        raw_dir = torch.randn(n, 3, device=self.device)
        direction = raw_dir / torch.norm(raw_dir, dim=-1, keepdim=True).clamp(min=1e-6)
        base_left = direction * mag_left.unsqueeze(-1)
        base_right = direction * mag_right.unsqueeze(-1)
        base = torch.stack((base_left, base_right), dim=1)

        self._assign_eval_modes(env_ids)

        if self.cfg.couple_bimanual:
            noise = torch.randn(n, 2, 3, device=self.device) * self.cfg.coupling_noise_scale
            coupled = base + noise * torch.abs(base).clamp(min=1.0)
            self.target_force_b[env_ids] = coupled
        else:
            self.target_force_b[env_ids] = base

        self._apply_single_hand_masks(env_ids)

        self.ramp_duration[env_ids] = torch.empty(n, device=self.device).uniform_(FORCE_RAMP_S[0], FORCE_RAMP_S[1])
        self.hold_duration[env_ids] = FORCE_HOLD_S
        self.phase_timer[env_ids] = 0.0

        left_b, right_b = self._hand_site_pos_b()
        self.spring_setpoint_b[env_ids, 0, :] = left_b[env_ids]
        self.spring_setpoint_b[env_ids, 1, :] = right_b[env_ids]
        self._prev_hand_pos_b[env_ids, 0, :] = left_b[env_ids]
        self._prev_hand_pos_b[env_ids, 1, :] = right_b[env_ids]
        self._use_spring[env_ids] = torch.empty(n, device=self.device).uniform_(0.0, 1.0) < self.cfg.spring_field_prob

        # Re-sample the Dirichlet(1,1,1) per-axis torque-headroom ratio once
        # per force cycle (FALCON's own cadence -- their force_xyz_scale is
        # resampled alongside the rest of _resample_force_settings, not
        # every step), for envs entering a new cycle.
        if self.cfg.use_torque_aware_curriculum:
            self._left_force_axis_ratio[env_ids] = sample_axis_ratio(n, self.device)
            self._right_force_axis_ratio[env_ids] = sample_axis_ratio(n, self.device)

        # Force application point randomization (FALCON port #6), resampled
        # once per force cycle (matching FALCON's own
        # _resample_force_settings cadence for apply_force_pos_ratio).
        pos_ratio_lo, pos_ratio_hi = self.cfg.force_pos_ratio_range
        if pos_ratio_lo != pos_ratio_hi:
            self._left_force_pos_ratio[env_ids] = torch.empty(n, device=self.device).uniform_(
                pos_ratio_lo, pos_ratio_hi
            )
            self._right_force_pos_ratio[env_ids] = torch.empty(n, device=self.device).uniform_(
                pos_ratio_lo, pos_ratio_hi
            )

    def _update_command(self) -> None:
        self.phase_timer += self._env.step_dt
        scale = self._schedule_scale()

        loop_mask = self.phase_timer >= (2.0 * self.ramp_duration + self.hold_duration + FORCE_ZERO_S)
        if loop_mask.any():
            loop_ids = loop_mask.nonzero(as_tuple=False).flatten()
            self.phase_timer[loop_ids] = 0.0
            self._resample_command(loop_ids)

        left_b, right_b = self._hand_site_pos_b()
        hand_pos_b = torch.stack((left_b, right_b), dim=1)
        hand_vel_b = (hand_pos_b - self._prev_hand_pos_b) / max(self._env.step_dt, 1e-4)
        self._prev_hand_pos_b = hand_pos_b.clone()

        # Observe falls + planar vel tracking + hand tracking, then maybe advance/retreat.
        self._observe_episode_outcomes()
        self._observe_vel_xy_tracking()
        self._observe_hand_tracking()
        self._update_gated_curriculum()

        # Global force curriculum: start light so Stage-1 walking survives transfer.
        curriculum = self._curriculum_scale()
        force_local = self.target_force_b * (scale * curriculum).unsqueeze(-1).unsqueeze(-1)

        # Torso-relative (full-quat) frame is correct for the spring and manual
        # overrides -- both are intrinsic body-relative mechanisms, not
        # simulated external loads. Tracked per-env so it composes with the
        # regime-based frame selection below.
        torso_relative = self._use_spring.clone()

        if self._use_spring.any():
            delta = self.spring_setpoint_b - hand_pos_b
            spring_force = FORCE_FIELD_KP * delta - FORCE_FIELD_KD * hand_vel_b
            # Springs also follow ramp × curriculum so they don't instant-snap.
            spring_force = spring_force * (scale * curriculum).unsqueeze(-1).unsqueeze(-1)
            force_local = torch.where(self._use_spring.unsqueeze(-1).unsqueeze(-1), spring_force, force_local)

        # Manual GUI override (play mode only): replaces the curriculum/
        # schedule-driven force for the focused env with direct slider values.
        # Done here (not in compute()) so the override is what actually gets
        # written to physics this step, not one step behind it.
        if self._manual_enabled is not None and self._manual_enabled.value:
            idx = self._manual_get_env_idx()
            manual = torch.tensor([s.value for s in self._manual_sliders], device=self.device).view(2, 3)
            force_local[idx] = manual
            torso_relative[idx] = True

        # Hard cap protects the contact solver when the policy thrashes.
        mag = torch.norm(force_local, dim=-1, keepdim=True).clamp(min=1e-6)
        force_local = force_local * (mag.clamp(max=self.cfg.max_force_n) / mag)

        self.applied_force_b = force_local

        # Frame convention (fixes a real bug: previously every disturbance was
        # rotated by the *full* torso quaternion, so a carried box's simulated
        # weight incorrectly tilted whenever the robot pitched/rolled -- most
        # active exactly during the disturbance-recovery moments this project
        # trains for). Carry's payload weight is generated directly in world
        # frame (a box's weight doesn't rotate with torso tilt, so no rotation
        # is applied at all). Push's resistance is rotated by yaw only (should
        # track the walking heading, which does legitimately change, but not
        # pitch/roll). Spring/manual forces stay torso-relative (full quat).
        base_quat = self.robot.data.root_link_quat_w
        yaw_q = yaw_quat(base_quat)
        carry_mask = self.regime == int(DisturbanceRegime.CARRY)

        left_local = force_local[:, 0, :]
        right_local = force_local[:, 1, :]
        left_f_w = torch.where(
            torso_relative.unsqueeze(-1),
            quat_apply(base_quat, left_local),
            torch.where(carry_mask.unsqueeze(-1), left_local, quat_apply(yaw_q, left_local)),
        )
        right_f_w = torch.where(
            torso_relative.unsqueeze(-1),
            quat_apply(base_quat, right_local),
            torch.where(carry_mask.unsqueeze(-1), right_local, quat_apply(yaw_q, right_local)),
        )

        # Torque-limit-aware clamp (DUAL_AGENT_DESIGN.md section 10, task
        # #86), opt-in: bound each hand's WORLD-frame force per axis so no
        # joint's demanded torque (current gravity/Coriolis compensation
        # plus this force's own contribution) can exceed
        # torque_safety_alpha * effort_limit, evaluated at the CURRENT pose
        # every step (not just once at resample time -- pose keeps
        # changing through the ramp-hold-ramp cycle, so feasibility at
        # resample time alone would not stay valid). A clamp on top of the
        # existing regime-based (carry/push) magnitude model, not a
        # replacement of its sampling distribution -- see
        # torque_curriculum.py's module docstring for the full rationale.
        if self.cfg.use_torque_aware_curriculum:
            left_f_w, right_f_w = self._clamp_to_torque_feasible(left_f_w, right_f_w)
            # applied_force_b (read by estimator/reward/observation code as
            # "ground-truth applied wrench") must reflect what was ACTUALLY
            # written to physics, not the pre-clamp value computed above --
            # otherwise the estimator would be trained against a target
            # larger than what the robot ever really felt. World frame here
            # (not the local/pre-rotation convention the non-clamped path
            # uses) is still a well-defined, self-consistent "ground truth
            # of what's applied" -- the magnitude-only consumers
            # (estimator_eval_masks) are rotation-invariant either way.
            self.applied_force_b = torch.stack((left_f_w, right_f_w), dim=1)

        forces = torch.stack((left_f_w, right_f_w), dim=1)

        # Force application point randomization (FALCON port #6): MuJoCo's
        # xfrc_applied convention applies force/torque at the body's CENTER
        # OF MASS (xipos, not the body-frame origin) -- applying the same
        # force at a different point P instead requires adding the
        # equivalent torque about the CoM, torque = (P - CoM) x F. At the
        # default ratio (0.0, 0.0), P == CoM exactly (r == 0), so this is an
        # EXACT (not approximate) no-op match to the pre-existing
        # fixed-at-CoM, zero-torque behavior.
        left_com_w = self.robot.data.body_com_pose_w[:, self._left_body_id, :3]
        right_com_w = self.robot.data.body_com_pose_w[:, self._right_body_id, :3]
        left_site_w = self.robot.data.site_pos_w[:, self._left_site_id, :]
        right_site_w = self.robot.data.site_pos_w[:, self._right_site_id, :]
        left_force_pos_w = left_com_w + self._left_force_pos_ratio.unsqueeze(-1) * (left_site_w - left_com_w)
        right_force_pos_w = right_com_w + self._right_force_pos_ratio.unsqueeze(-1) * (right_site_w - right_com_w)
        left_torque_w = torch.cross(left_force_pos_w - left_com_w, left_f_w, dim=-1)
        right_torque_w = torch.cross(right_force_pos_w - right_com_w, right_f_w, dim=-1)
        torques = torch.stack((left_torque_w, right_torque_w), dim=1)

        self.robot.write_external_wrench_to_sim(
            forces,
            torques,
            body_ids=[self._left_body_id, self._right_body_id],
        )

        # --- D-04 (2026-07-26): MEASURED readback, distinct from the request.
        # Everything above is what we ASKED for. `applied_force_b` is likewise
        # a request (post-schedule, post-clamp) despite its name. Probe E needs
        # "what did physics actually receive", so read `xfrc_applied` back out
        # of the sim after the write. A mismatch means the write did not land
        # (wrong body id, wrong env slice, overwritten by another term).
        # `body_external_wrench` is the entity-scoped view of xfrc_applied
        # (mjlab entity/data.py:319). NOTE: do NOT silently fall back to the
        # requested tensor if this is missing -- that makes the residual below
        # identically zero by construction and turns this whole check into a
        # dead control. Fail loudly instead.
        _xw = self.robot.data.body_external_wrench  # (N, nbody, 6), world frame
        self.measured_force_w = torch.stack(
            (_xw[:, self._left_body_id, 0:3], _xw[:, self._right_body_id, 0:3]), dim=1
        ).clone()
        self.measured_torque_w = torch.stack(
            (_xw[:, self._left_body_id, 3:6], _xw[:, self._right_body_id, 3:6]), dim=1
        ).clone()
        self.measured_readback_available = True

        # Requested-vs-measured residual, per hand. Should be ~0; anything else
        # is a delivery failure, not a modelling choice.
        self.metrics["force_delivery_err_left"] = torch.norm(self.measured_force_w[:, 0] - forces[:, 0], dim=-1)
        self.metrics["force_delivery_err_right"] = torch.norm(self.measured_force_w[:, 1] - forces[:, 1], dim=-1)
        # --- D-03: the palm/CoM moment arm, logged so the zero-torque
        # condition is VISIBLE rather than implicit in a default config value.
        # With force_pos_ratio_range = (0.0, 0.0) these are identically 0, i.e.
        # the "palm" force acts at the wrist body's centre of mass and produces
        # no wrist moment -- which a real carried box certainly does.
        self.metrics["force_moment_arm_left"] = torch.norm(left_force_pos_w - left_com_w, dim=-1)
        self.metrics["force_moment_arm_right"] = torch.norm(right_force_pos_w - right_com_w, dim=-1)
        # Full palm offset, independent of the ratio -- this is the moment arm
        # you WOULD get at ratio 1.0, i.e. the physical size of what D-03 drops.
        self.metrics["palm_offset_left"] = torch.norm(left_site_w - left_com_w, dim=-1)
        self.metrics["palm_offset_right"] = torch.norm(right_site_w - right_com_w, dim=-1)

        self.metrics["force_left_mag"] = torch.norm(force_local[:, 0, :], dim=-1)
        self.metrics["force_right_mag"] = torch.norm(force_local[:, 1, :], dim=-1)
        self.metrics["frac_carry"] = (self.regime == int(DisturbanceRegime.CARRY)).float()
        self.metrics["frac_push"] = (self.regime == int(DisturbanceRegime.PUSH)).float()
        self.metrics["schedule_scale"] = scale
        self.metrics["curriculum_scale"] = torch.full((self.num_envs,), curriculum, device=self.device)
        self.metrics["fall_rate_ema"] = torch.full((self.num_envs,), self._fall_rate_ema, device=self.device)
        self.metrics["deterministic_fall_rate_ema"] = torch.full(
            (self.num_envs,), self._deterministic_fall_rate_ema, device=self.device
        )
        self.metrics["vel_xy_err_ema"] = torch.full((self.num_envs,), self._vel_xy_err_ema, device=self.device)
        self.metrics["hand_err_ema"] = torch.full((self.num_envs,), self._hand_err_ema, device=self.device)

        masks = self.estimator_eval_masks()
        self.metrics["frac_coupled_load"] = masks["coupled"].float()
        self.metrics["frac_single_left_eval"] = masks["single_left"].float()
        self.metrics["frac_single_right_eval"] = masks["single_right"].float()

    def _assign_eval_modes(self, env_ids: torch.Tensor) -> None:
        """Tag envs for coupled training vs synthetic single-hand estimator eval."""
        mode = self.cfg.global_single_hand_mode.lower()
        if mode == "left":
            self.eval_mode[env_ids] = int(DisturbanceEvalMode.SINGLE_LEFT)
            return
        if mode == "right":
            self.eval_mode[env_ids] = int(DisturbanceEvalMode.SINGLE_RIGHT)
            return

        n = len(env_ids)
        r = torch.rand(n, device=self.device)
        frac = self.cfg.single_hand_eval_fraction
        half = 0.5 * frac
        modes = torch.zeros(n, dtype=torch.long, device=self.device)
        modes = torch.where(r < half, int(DisturbanceEvalMode.SINGLE_LEFT), modes)
        modes = torch.where((r >= half) & (r < frac), int(DisturbanceEvalMode.SINGLE_RIGHT), modes)
        self.eval_mode[env_ids] = modes

    def _apply_single_hand_masks(self, env_ids: torch.Tensor) -> None:
        """Zero the unloaded hand for synthetic single-hand estimator baselines."""
        modes = self.eval_mode[env_ids]
        left_only = modes == int(DisturbanceEvalMode.SINGLE_LEFT)
        right_only = modes == int(DisturbanceEvalMode.SINGLE_RIGHT)
        if left_only.any():
            ids = env_ids[left_only]
            self.target_force_b[ids, 1, :] = 0.0
        if right_only.any():
            ids = env_ids[right_only]
            self.target_force_b[ids, 0, :] = 0.0

    def estimator_eval_masks(self, load_threshold: float = 1.0) -> dict[str, torch.Tensor]:
        """Boolean masks for coupled vs single-hand estimator accuracy logging."""
        left_mag = torch.norm(self.applied_force_b[:, 0, :], dim=-1)
        right_mag = torch.norm(self.applied_force_b[:, 1, :], dim=-1)
        left_on = left_mag > load_threshold
        right_on = right_mag > load_threshold
        coupled = left_on & right_on
        single_left = (self.eval_mode == int(DisturbanceEvalMode.SINGLE_LEFT)) & left_on
        single_right = (self.eval_mode == int(DisturbanceEvalMode.SINGLE_RIGHT)) & right_on
        return {
            "coupled": coupled,
            "single_left": single_left,
            "single_right": single_right,
        }

    def _update_metrics(self) -> None:
        pass

    # ------------------------------------------------------------------
    # GUI (play mode only).
    # ------------------------------------------------------------------

    def create_gui(
        self,
        name: str,
        server: "viser.ViserServer",
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        """Manual per-hand force sliders (base frame, Newtons) in the Viser viewer.

        When enabled, fully replaces the curriculum/regime-sampled disturbance
        for the focused env — lets you dial in an arbitrary hand force and
        direction and watch the policy react, independent of training regime.
        """
        del on_change, request_action
        from viser import Icon

        max_n = float(self.cfg.max_force_n)
        sliders: list[viser.GuiSliderHandle] = []

        with server.gui.add_folder("Hand Force"):
            enabled = server.gui.add_checkbox("Manual override", initial_value=False)
            for hand_label in ("Left", "Right"):
                with server.gui.add_folder(hand_label):
                    for axis in ("Fx", "Fy", "Fz"):
                        sliders.append(
                            server.gui.add_slider(
                                axis,
                                min=-max_n,
                                max=max_n,
                                step=0.5,
                                initial_value=0.0,
                            )
                        )
            zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

            @zero_btn.on_click
            def _(_) -> None:
                for s in sliders:
                    s.value = 0.0

        self._manual_enabled = enabled
        self._manual_sliders = sliders
        self._manual_get_env_idx = get_env_idx


@dataclass(kw_only=True)
class HandForceFieldCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    velocity_command_name: str = "twist"
    # Carry-biased default: walking while holding a load is the primary use case.
    carry_prob: float = 0.7
    carry_mass_min: float = 2.0
    carry_mass_max: float = 8.0
    # Episode-level lever-statics load-split fraction (uneven box). 0.3-0.7
    # gives a weak/strong hand ratio of ~0.43 at the extremes -- a moderate,
    # still-both-handed asymmetry, not a near-single-hand edge case. Grounded
    # against carry_mass_min/max: at 8kg, splits to 54.9N/23.5N at f=0.3/0.7.
    carry_load_split_range: tuple[float, float] = (0.3, 0.7)
    push_resistance_scale: float = 30.0
    couple_bimanual: bool = True
    coupling_noise_scale: float = 0.05
    # Uniform scale DR applied to sampled disturbance magnitude each resample.
    force_magnitude_scale: tuple[float, float] = (0.85, 1.15)
    # Hard cap on per-hand applied force (Newtons).
    max_force_n: float = 45.0
    # Curriculum: ``falls`` (default) gates on measured fall rate; ``steps`` is
    # the legacy linear schedule over curriculum_env_steps (ablations only).
    curriculum_gate_mode: str = "falls"
    curriculum_start_scale: float = 0.0
    # Lower bound for retreat (independent of start). Fresh runs: 0. Resume at
    # full scale can still step down when falls spike (v6).
    curriculum_min_scale: float = 0.0
    curriculum_env_steps: float = 240_000.0  # used only when gate_mode == "steps"
    # Fall-gated controls (fraction of episode ends that are fell_over).
    # Defaults tightened vs v5: that run sprinted 0.4→1.0 in ~1.4k iters then
    # pinned at max (retreat early-return at scale==1.0).
    curriculum_advance_fall_rate: float = 0.10
    curriculum_retreat_fall_rate: float = 0.25
    curriculum_scale_step: float = 0.025
    curriculum_min_dwell_env_steps: int = 7_200  # ~300 PPO iters @ 24 steps
    curriculum_min_episodes: int = 512
    curriculum_fall_ema_alpha: float = 0.05
    # After start/resume: update fall EMA at fixed scale before any gate move.
    curriculum_burnin_env_steps: int = 7_200  # ~300 PPO iters
    # Gate on a periodic DETERMINISTIC policy eval instead of the raw
    # stochastic-rollout fall_rate_ema (2026-07-20 fix): confirmed via
    # roleinverted_trainmatched_fallrate.py that stochastic action sampling
    # alone produces an 84% fall rate under real push perturbations for a
    # checkpoint whose deterministic behavior falls 0% of the time under the
    # identical conditions -- the stochastic EMA was gating on exploration
    # noise, not real policy competence, which is why curriculum_scale never
    # advanced past 0 across a full 25000-iteration run. When True, the gate
    # in _update_gated_curriculum reads _deterministic_fall_rate_ema (fed
    # only by ForceEstimatorPPO's periodic eval, see report_deterministic_eval)
    # instead of _fall_rate_ema (still computed/logged as before, for
    # comparison, just no longer used for the gate decision).
    curriculum_use_deterministic_eval: bool = False
    curriculum_deterministic_eval_alpha: float = 0.3
    # Optional secondary gates on mean ||v_xy_cmd - v_xy||^2 EMA (0 = disabled).
    # Floor-probe ablation: retreat when tracking stays mediocre even if falls recover.
    curriculum_retreat_vel_xy_error: float = 0.0
    curriculum_advance_vel_xy_error: float = 0.0
    # Composite advancement gate, third axis (DUAL_AGENT_DESIGN.md section
    # 11): optional secondary gates on mean per-hand ||hand_pos - target||^2
    # EMA (0 = disabled). Direct fix for the whole-body-residual Case-4
    # finding -- fall rate alone improving while hand-tracking quality
    # quietly degrades. Same treatment as curriculum_retreat/advance_vel_xy_error.
    curriculum_retreat_hand_error: float = 0.0
    curriculum_advance_hand_error: float = 0.0
    hand_pose_command_name: str = "hand_pose"
    # Deterministic multi-metric curriculum gate (2026-07-22, Stage 4 spike
    # investigation): the stochastic-rollout vel_xy/hand EMAs above
    # (curriculum_retreat/advance_vel_xy_error, curriculum_retreat/
    # advance_hand_error) were found to overstate real policy degradation
    # by roughly 5-8x relative to a deterministic, matched-condition
    # offline evaluation of the SAME checkpoints (see PLAN_LOG.md) --
    # they remain logged as health/debug signals but must not drive
    # advance/retreat decisions once this flag is on. When True, ALL SIX
    # gate metrics (fall rate, vx, vy, yaw-rate, left hand, right hand)
    # are read exclusively from the periodic deterministic eval (see
    # report_deterministic_eval_multi / MultiAgentOnPolicyRunner.
    # _run_deterministic_curriculum_eval), tracked SEPARATELY (never
    # combined into one vel_xy or hand scalar, per explicit instruction --
    # vx is the primary source of drift while yaw can improve, so a
    # combined scalar would hide exactly the signal that matters), and the
    # decision is made once per periodic eval EVENT (requiring N
    # consecutive eval events to pass/fail), not every env-step the way
    # the EMA-based gate above operates. Off by default: disabling this
    # flag makes _update_gated_curriculum behave exactly as before (a pure
    # additive feature, not a replacement of the existing gate).
    curriculum_deterministic_multi_metric: bool = False
    curriculum_advance_vx_error: float = 0.0
    curriculum_retreat_vx_error: float = 0.0
    curriculum_advance_vy_error: float = 0.0
    curriculum_retreat_vy_error: float = 0.0
    curriculum_advance_yaw_error: float = 0.0
    curriculum_retreat_yaw_error: float = 0.0
    curriculum_advance_hand_left_error: float = 0.0
    curriculum_retreat_hand_left_error: float = 0.0
    curriculum_advance_hand_right_error: float = 0.0
    curriculum_retreat_hand_right_error: float = 0.0
    # Number of consecutive periodic deterministic-eval EVENTS a metric
    # must pass/fail before the multi-metric gate acts -- per explicit
    # instruction, not a same-step EMA crossing (2 = "two consecutive
    # evaluations").
    curriculum_deterministic_consecutive_evals: int = 2
    # Torque-limit-aware force curriculum (DUAL_AGENT_DESIGN.md section 10,
    # task #86) -- opt-in, off by default. When True, each hand's
    # WORLD-frame applied force is clamped per Cartesian axis every step so
    # no joint's demanded torque (current gravity/Coriolis compensation
    # plus this force's own contribution) can exceed
    # torque_safety_alpha * effort_limit -- a conservative, per-axis
    # decoupled bound (see mdp/torque_curriculum.py), not a replacement of
    # the existing regime-based (carry/push) magnitude sampling.
    use_torque_aware_curriculum: bool = False
    torque_safety_alpha: float = 0.8
    # Force application point randomization (FALCON port #6,
    # FALCON_PORT_ANALYSIS.md): FALCON applies each hand's force at a point
    # interpolated between the wrist link and an extended distal point via
    # a per-force-cycle-resampled ratio (``apply_force_pos_ratio_range``,
    # default [0,1]) rather than always at a fixed site -- improves
    # robustness to contact-point shift. Ported here as an interpolation
    # between the wrist body's own center of mass (ratio 0, exactly
    # matching this project's prior fixed-at-wrist-CoM behavior -- the
    # default) and the hand/grasp site (ratio 1). Opt-in, off by default
    # (matching this project's own standing convention for every new
    # lever): (0.0, 0.0) reduces EXACTLY to the pre-existing fixed-point
    # behavior (zero extra torque), not just approximately.
    #
    # NOT YET reconciled with use_torque_aware_curriculum: that clamp's
    # torque-feasibility bound only accounts for the translational
    # Jacobian's force contribution (J_p^T F), not the additional
    # rotational-Jacobian torque contribution (J_r^T tau) this off-CoM
    # application point introduces. Enabling both together would silently
    # invalidate the torque clamp's own safety guarantee -- __init__
    # raises rather than allow that combination until the bound is
    # extended to account for it.
    force_pos_ratio_range: tuple[float, float] = (0.0, 0.0)
    spring_field_prob: float = 0.0
    # Fraction of parallel envs that disturb only one hand (estimator baseline).
    single_hand_eval_fraction: float = 0.1
    # ``off`` = mixed coupled + eval split; ``left``/``right`` = all-env single-hand eval.
    global_single_hand_mode: str = "off"

    def build(self, env: ManagerBasedRlEnv) -> HandForceFieldCommand:
        return HandForceFieldCommand(self, env)
