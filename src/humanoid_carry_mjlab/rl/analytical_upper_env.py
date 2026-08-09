"""Architecture B (Track C, 2026-07-24 user redirect) env wrapper: exposes
only the lower-body (legs+waist, 15-dim) action space to a PPO agent,
while the arms are driven every step by a FROZEN, deterministic analytical
controller (``GlobalIKPostureController``) instead of a second learned
actor.

This is the key structural difference from ``MultiAgentOnPolicyRunner``'s
dual-agent design (``rl/multi_agent_runner.py``): there, BOTH agents are
trainable and the runner itself composes their actions before stepping the
shared env. Here, the composition happens inside the ENV wrapper itself,
so a single, ordinary single-agent PPO training loop (built around
``_build_agent`` from ``multi_agent_runner.py``, see
``analytical_upper_runner.py``) never needs to know an analytical
controller exists at all -- it just sees a normal 15-dim-action VecEnv.

Built on the project's STANDARD position-actuated arm config (native
``BuiltinPositionActuator``, the same as every prior single-agent/
dual-agent env) -- explicitly NOT the torque/motor-actuated path built
for the Cartesian-impedance experiment, per instruction ("Do not begin
with the torque-controlled Cartesian impedance controller... The torque
branch changes actuator dynamics and should not be mixed into the first
retraining experiment.").
"""
from __future__ import annotations

import torch

from humanoid_carry_mjlab.rl.analytical_upper_controller import GlobalIKPostureController
from humanoid_carry_mjlab.rl.balance_computer import BalanceComputer
from humanoid_carry_mjlab.rl.multi_agent_runner import compose_action
from humanoid_carry_mjlab.rl.residual_actor import ACTION_DIM, ARM_SLICE, LEG_WAIST_SLICE

N_LOWER = LEG_WAIST_SLICE.stop - LEG_WAIST_SLICE.start
N_UPPER = ARM_SLICE.stop - ARM_SLICE.start

# Safety margin on the physical-range arm action map (Track 1.1): keeps the
# +-1 action bound just INSIDE the true joint limits rather than exactly on
# them, so the clamp never commands a target sitting precisely at a limit.
PHYSICAL_ARM_ACTION_MARGIN = 0.98


class FrozenAnalyticalUpperEnvWrapper:
    """Wraps a fully-built ``RslRlVecEnvWrapper`` env (29-dim whole-body
    action space, native position-actuated arms) so only the 15-dim
    lower-body slice is exposed to the caller. Every ``step()`` call
    computes the arm action via the frozen analytical controller and
    composes it with the caller's lower action before stepping the real
    underlying env -- the caller (a standard single-agent PPO runner)
    never sees or specifies an arm action.
    """

    def __init__(self, env, analytical_controller: GlobalIKPostureController | None = None,
                 physical_arm_action: bool = False, **controller_kwargs):
        """``physical_arm_action`` (Track 1.1, 2026-07-25): rescale the ACTION
        TERM's arm slice to the arm's full physical joint range, so the
        pipeline's +-1 clamp coincides with the real joint limits rather than
        a narrow window that was clipping ~1/7 of arm components (wrist_pitch
        98-100% of the time, normalized action reaching -7.14). The
        lower-policy `actions` observation is kept in the ORIGINAL
        normalization by `mdp.composed_action_original_arm_norm`, which reads
        the pre-rescale scale/offset stashed on the controller below -- so the
        actuator gets the unclipped physical target while the lower actor's
        input distribution is preserved bit-for-bit.

        Leg/waist scale/offset are NOT touched, so the lower PPO action path
        is unchanged.
        """
        self._env = env
        self.num_actions = N_LOWER
        robot = env.unwrapped.scene["robot"]
        self.analytical = analytical_controller or GlobalIKPostureController(env, robot, **controller_kwargs)
        self.analytical._obs_scale_arm = None
        self.analytical._obs_offset_arm = None
        if physical_arm_action:
            act_term = env.unwrapped.action_manager.get_term("joint_pos")
            # Capture the ORIGINAL arm normalization for the observation BEFORE
            # overwriting it, and hand it to the controller (the observation
            # function only receives `env`).
            self.analytical._obs_scale_arm = act_term.scale[:, ARM_SLICE].clone()
            self.analytical._obs_offset_arm = act_term.offset[:, ARM_SLICE].clone()
            lim = robot.data.joint_pos_limits[0, ARM_SLICE, :]
            mid = (lim[:, 0] + lim[:, 1]) / 2.0
            half = (lim[:, 1] - lim[:, 0]) / 2.0 * PHYSICAL_ARM_ACTION_MARGIN
            act_term.offset[:, ARM_SLICE] = mid
            act_term.scale[:, ARM_SLICE] = half
            # The controller derives its own normalization from the action term
            # at construction, so refresh it to the new (wide) mapping.
            self.analytical._scale_arm = act_term.scale[:, ARM_SLICE].clone()
            self.analytical._offset_arm = act_term.offset[:, ARM_SLICE].clone()
        # Stashed on the underlying env so the new lower-policy observation
        # terms (mdp/analytical_upper_observations.py) can read the
        # controller's per-step logged state (last_q_cmd_arm/
        # last_arm_tracking_error/last_arm_saturation) -- observation
        # functions only receive `env`, not this wrapper or the controller
        # directly.
        env.unwrapped._analytical_upper_controller = self.analytical

        # Dynamic-balance signals (ZMP/capture-point/CoM/momentum/contact,
        # Track C 2026-07-24 user request) -- privileged, critic-only, see
        # mdp/balance_observations.py. Updated every step alongside the
        # analytical controller, same stashing-on-env convention.
        self.balance = BalanceComputer(env, robot)
        env.unwrapped._balance_computer = self.balance

    def step(self, lower_action: torch.Tensor):
        with torch.inference_mode():
            upper_action = self.analytical.compute_upper_action()
        full_action = compose_action(lower_action, upper_action)
        result = self._env.step(full_action.to(self._env.device))
        with torch.inference_mode():
            self.balance.update()
        return result

    def reset(self, *args, **kwargs):
        result = self._env.reset(*args, **kwargs)
        self.analytical.reset()
        self.balance.reset()
        return result

    def get_observations(self):
        return self._env.get_observations()

    def __getattr__(self, name):
        # Proxy everything else (unwrapped, device, cfg, num_envs,
        # episode_length_buf, max_episode_length, action_manager, ...) to
        # the real underlying env -- this wrapper only overrides the
        # action-composition surface, nothing else.
        return getattr(self._env, name)
