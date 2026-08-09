"""Lower-policy observation terms specific to Architecture B (Track C,
2026-07-24 user redirect): retraining the lower body against a FROZEN
analytical upper controller. Gives the lower policy visibility into what
the analytical controller is doing -- its commanded arm joint target, how
well it's tracking that target, and whether it's saturating -- so the
lower policy can learn to support it, without ever seeing the raw
external force (that stays privileged/critic-only, per instruction:
"Do not expose true external force to the deployed actor").

Every term here reads `env.unwrapped._analytical_upper_controller`, the
``GlobalIKPostureController`` instance stashed by
``FrozenAnalyticalUpperEnvWrapper.__init__`` -- these terms only make
sense for an Architecture B env built through that wrapper.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _controller_attr(env: "ManagerBasedRlEnv", attr: str, n_dim: int) -> torch.Tensor:
    """``FrozenAnalyticalUpperEnvWrapper`` stashes the controller onto the
    env only AFTER the env (and its ObservationManager) is fully built --
    but ObservationManager._prepare_terms evaluates every term ONCE,
    immediately at construction time, purely to infer its output shape.
    That first call therefore always happens before the controller
    exists. A correctly-shaped zero placeholder is fine for that one
    shape-inference call (only .shape is read); every real call
    thereafter (post-wrapper, during actual rollout/training) reads the
    controller's genuine live state."""
    controller = getattr(env, "_analytical_upper_controller", None)
    if controller is None:
        return torch.zeros(env.num_envs, n_dim, device=env.device)
    return getattr(controller, attr)


def analytical_arm_joint_target(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """The analytical controller's current commanded arm joint target
    (radians, (N, 14), left-then-right, ARM_SLICE order)."""
    return _controller_attr(env, "last_q_cmd_arm", 14)


def analytical_arm_tracking_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Commanded-minus-actual arm joint position (radians, (N, 14)) --
    how well the analytical controller is currently being realized by
    the (position-actuated) arms, not a force/torque quantity."""
    return _controller_attr(env, "last_arm_tracking_error", 14)


def analytical_arm_saturation(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Per-arm-joint actuator saturation fraction in [0, 1], (N, 14) --
    |actuator_force| / effort_limit, one physics step stale (see
    analytical_upper_controller.py's compute_upper_action)."""
    return _controller_attr(env, "last_arm_saturation", 14)


def arm_joint_torque(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """SIGNED per-arm-joint actuator torque, normalized by the effort limit
    and clipped to [-1, 1], (N, 14) -- the ArchB lean-observation contract's
    replacement for ``analytical_arm_saturation`` (2026-07-26).

    Same underlying source as the saturation term (``sim.data.actuator_force``
    at the arm actuators' REAL registration indices, divided by
    ``_arm_effort_limit``, one physics step stale) -- see
    ``analytical_upper_controller.compute_upper_action``. The only change is
    that the sign survives and the clamp is two-sided instead of ``abs()``
    into [0, 1].

    Justification (measured): the unsigned saturation term put 99.95% of its
    samples below 0.5, so it used almost none of its range, and by discarding
    the sign it could not distinguish an upward from a downward hand load.
    Signed joint torque is the most direct proprioceptive proxy for an
    external hand wrench available WITHOUT a force sensor, and it is
    deployable on the real G1 (joint current estimate), unlike the privileged
    critic-only ground-truth wrench.
    """
    return _controller_attr(env, "last_arm_torque_norm", 14)


def composed_action_original_arm_norm(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Drop-in replacement for mjlab's generic ``last_action`` for
    Architecture B's ``physical_arm_action`` mode (Track 1.1).

    In that mode the ACTION TERM's arm slice is rescaled to the arm's full
    physical joint range, so the +-1 clamp coincides with the real joint
    limits instead of a narrow window (which was clipping ~1/7 of arm
    components, wrist_pitch 98-100% of the time -- see PLAN_LOG.md
    2026-07-25). That fixes the actuator command, but it would ALSO change
    14 entries of this observation by up to ~21x, throwing the lower
    actor's inputs far out of its training distribution (measured: fall
    rate 0.000 -> 0.062, effort +18%).

    This term therefore reports the arm entries in the ORIGINAL (narrow)
    normalization, captured before the rescale, so the lower policy sees
    bit-identical values to what it trained on while the ACTUATOR receives
    the unclipped physical target. Same name, shape (ACTION_DIM,), and
    position in the term dict as the base env's ``actions`` term, so the
    actor-observation prefix stays byte-identical and checkpoint transfer
    via ``_partial_load_wider_input`` is unaffected.

    Deliberately re-applies the original clamp(-1, 1): the goal is to
    reproduce the old observation EXACTLY, including its saturation, not to
    hand the policy a newly-informative signal it never trained against.
    """
    from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE

    action = env.action_manager.action
    controller = getattr(env, "_analytical_upper_controller", None)
    if controller is None or getattr(controller, "_obs_scale_arm", None) is None:
        # Shape-inference call (pre-wrapper), or physical_arm_action disabled
        # -> behave exactly like mjlab's last_action.
        return action
    out = action.clone()
    q_cmd_arm = controller.last_q_cmd_arm
    arm_norm = (q_cmd_arm - controller._obs_offset_arm) / controller._obs_scale_arm
    out[:, ARM_SLICE] = arm_norm.clamp(-1.0, 1.0)
    del LEG_WAIST_SLICE  # lower slice intentionally untouched
    return out


def previous_lower_action(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """The lower policy's OWN previous action (legs+waist, (N, 15)) --
    NOT the full composed action (unlike mjlab's generic `last_action`,
    which would include the analytical controller's arm action too, a
    different agent's output the lower policy shouldn't be conditioned
    on as if it were its own recent behavior)."""
    from humanoid_carry_mjlab.rl.residual_actor import LEG_WAIST_SLICE

    return env.action_manager.action[:, LEG_WAIST_SLICE]
