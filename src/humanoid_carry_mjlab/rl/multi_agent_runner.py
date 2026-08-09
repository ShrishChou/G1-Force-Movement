"""Synchronized dual-agent (lower-body / upper-body) on-policy PPO runner.

DUAL_AGENT_DESIGN.md section 9 (as corrected by explicit review, 2026-07-21):
two separate, fully-trainable actor-critic pairs collect ONE synchronized
rollout together -- both agents act on the SAME shared observation each
step, their actions are composed into one full-body command before a single
``env.step()``, and each processes its OWN reward stream (read from the same
cached per-step reward-manager values via ``reward_partition``) off that same
transition. Neither agent updates mid-rollout while the other continues
collecting under its old policy: both collect the identical rollout and
update only after both have finished. This is the corrected framing from the
original (rejected) sketch, where each agent would have independently
treated the other as a stationary part of the environment -- in reality each
agent's policy is part of the other's environment dynamics during joint
training.

Deliberately NOT a subclass of ``mjlab``'s ``MjlabOnPolicyRunner``/rsl_rl's
``OnPolicyRunner`` -- those bake in a single alg/single reward stream at
nearly every method (``learn()``, ``save()``, ``load()``); mirroring their
conventions here (same logger, same checkpoint-interval/no-mid-rollout-update
discipline) is more maintainable than fighting a single-agent base class.
"""

from __future__ import annotations

import copy
import os
import time

import torch
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import check_nan, resolve_callable
from rsl_rl.utils.logger import Logger
from torch.distributions import Normal

from humanoid_carry_mjlab.rl.demo_policy import DemonstrationPolicy, current_step_stage1_slice
from humanoid_carry_mjlab.rl.force_estimator_ppo import clamp_actor_action_std
from humanoid_carry_mjlab.rl.residual_actor import ACTION_DIM, ARM_SLICE, LEG_WAIST_SLICE
from humanoid_carry_mjlab.rl.reward_partition import compute_partitioned_rewards, validate_reward_partition

N_LOWER = LEG_WAIST_SLICE.stop - LEG_WAIST_SLICE.start
N_UPPER = ARM_SLICE.stop - ARM_SLICE.start
assert N_LOWER + N_UPPER == ACTION_DIM

# Both agents read the SAME actor/critic observation groups (identical
# whole-body context, DUAL_AGENT_DESIGN.md section 2a) -- fixed, not
# resolved via rsl_rl's wildcard obs_groups machinery, since the Phase 2a
# implementation extends the existing "actor"/"critic" groups directly
# rather than introducing separate per-agent group names.
_OBS_GROUPS = {"actor": ["actor"], "critic": ["critic"]}


def compose_action(lower_action: torch.Tensor, upper_action: torch.Tensor) -> torch.Tensor:
    """Compose the two agents' own action tensors into one ``ACTION_DIM``-wide
    command. Exact slice ordering, verified index-by-index by construction
    (not assumed from slice arithmetic alone) -- see
    ``multi_agent_runner_hardgates.py`` gate 2."""
    if lower_action.shape[-1] != N_LOWER:
        raise ValueError(f"lower_action last dim {lower_action.shape[-1]} != N_LOWER={N_LOWER}.")
    if upper_action.shape[-1] != N_UPPER:
        raise ValueError(f"upper_action last dim {upper_action.shape[-1]} != N_UPPER={N_UPPER}.")
    n_env = lower_action.shape[0]
    full = torch.zeros(n_env, ACTION_DIM, device=lower_action.device, dtype=lower_action.dtype)
    full[:, LEG_WAIST_SLICE] = lower_action
    full[:, ARM_SLICE] = upper_action
    return full


def _build_agent(
    obs,
    agent_cfg: dict,
    output_dim: int,
    num_envs: int,
    num_steps_per_env: int,
    device: str,
    anchor_ckpt_path: str | None = None,
    anchor_ckpt_agent_key: str = "lower",
) -> PPO:
    """Construct one independent PPO instance (actor + critic + storage +
    optimizer) -- mirrors ``rsl_rl.algorithms.ppo.PPO.construct_algorithm``,
    except the obs_groups are fixed (see ``_OBS_GROUPS`` above, not resolved
    from ``env.num_actions``) and the action dimension is this agent's own
    slice width, not the full 29-dim whole-body action.

    ``agent_cfg`` is shaped like an ``RslRlOnPolicyRunnerCfg`` converted to a
    dict (``actor``/``critic``/``algorithm`` sub-dicts, each with its own
    ``class_name``) -- the same shape ``ForceReactiveOnPolicyRunner``/
    ``PPO.construct_algorithm`` consume elsewhere in this project, so an
    existing single-agent runner cfg's ``actor``/``critic``/``algorithm``
    sections can be reused directly for either the ``lower`` or ``upper``
    sub-config.

    ``anchor_ckpt_path`` (2026-07-22, Phase 4 lower-actor behavior-
    preservation anchor): when given, constructs a SECOND actor instance
    of the exact same class/cfg resolved just below (guaranteeing
    architecture match by construction, not by the caller re-specifying
    cfg separately), loads ``anchor_ckpt_agent_key``'s
    ``actor_state_dict`` from that checkpoint, freezes it, and passes it
    to the algorithm class as ``anchor_actor`` (only meaningful for
    algorithm classes that accept that kwarg, i.e. ``DualAgentPPO``;
    ``anchor_coef`` itself travels through ``algorithm_cfg`` as a plain
    float, not here). ``None`` (default) is an exact no-op -- existing
    callers unaffected.
    """
    # Deep copy, not a shallow dict() -- actor_cfg["distribution_cfg"] is a
    # nested dict that resolve_callable/MLPModel.__init__ pop "class_name"
    # from destructively; a shallow copy shares that nested dict object with
    # the caller's original agent_cfg (and thus train_cfg), silently
    # corrupting it for any later re-use (e.g. constructing a second runner
    # from the same train_cfg dict for eval/comparison).
    actor_cfg = copy.deepcopy(agent_cfg["actor"])
    critic_cfg = copy.deepcopy(agent_cfg["critic"])
    algorithm_cfg = copy.deepcopy(agent_cfg["algorithm"])

    # Strip None-valued optional configs so MLPModel doesn't receive them --
    # same stripping MjlabOnPolicyRunner.__init__ does for the single-agent
    # runner (RslRlModelCfg always carries these keys, even when unused).
    for model_cfg in (actor_cfg, critic_cfg):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if model_cfg.get(opt) is None:
                model_cfg.pop(opt, None)
        if model_cfg.get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                model_cfg.pop(opt, None)

    actor_class: type[MLPModel] = resolve_callable(actor_cfg.pop("class_name"))
    critic_class: type[MLPModel] = resolve_callable(critic_cfg.pop("class_name"))
    alg_class: type[PPO] = resolve_callable(algorithm_cfg.pop("class_name"))
    # share_cnn_encoders is an RslRlPpoAlgorithmCfg field consumed by
    # PPO.construct_algorithm's CNN-sharing logic (not applicable here, no
    # CNN observations) -- PPO.__init__ itself doesn't accept it.
    algorithm_cfg.pop("share_cnn_encoders", None)

    # Snapshot a deep copy of actor_cfg BEFORE constructing the trainable
    # actor below -- MLPModel.__init__ destructively pops "class_name"
    # from the nested distribution_cfg dict, and since **actor_cfg passes
    # that nested dict BY REFERENCE (not a copy), the shared object would
    # already be missing "class_name" by the time the anchor actor (if
    # any) tries to construct from the same actor_cfg -- the same class
    # of shared-mutable-nested-dict bug this function's own module
    # docstring already warns about for agent_cfg itself.
    anchor_actor_cfg = copy.deepcopy(actor_cfg) if anchor_ckpt_path is not None else None

    actor = actor_class(obs, _OBS_GROUPS, "actor", output_dim, **actor_cfg).to(device)
    critic = critic_class(obs, _OBS_GROUPS, "critic", 1, **critic_cfg).to(device)
    storage = RolloutStorage("rl", num_envs, num_steps_per_env, obs, [output_dim], device)

    anchor_actor = None
    if anchor_ckpt_path is not None:
        anchor_actor = actor_class(obs, _OBS_GROUPS, "actor", output_dim, **anchor_actor_cfg).to(device)
        anchor_ckpt = torch.load(anchor_ckpt_path, map_location=device, weights_only=False)
        anchor_actor.load_state_dict(anchor_ckpt[anchor_ckpt_agent_key]["actor_state_dict"], strict=True)

    # Only passed when actually set -- avoids breaking any algorithm class
    # that doesn't accept an anchor_actor kwarg at all (this project's
    # dual-agent path always resolves to DualAgentPPO today, but this
    # function is generic over agent_cfg["algorithm"]["class_name"]).
    extra_kwargs = {"anchor_actor": anchor_actor} if anchor_actor is not None else {}
    alg: PPO = alg_class(actor, critic, storage, device=device, **algorithm_cfg, multi_gpu_cfg=None, **extra_kwargs)
    alg.compile(None)
    return alg


class MultiAgentOnPolicyRunner:
    """Owns two independent ``PPO`` instances (``lower``: legs+waist,
    ``upper``: arms) and drives the synchronized rollout/update loop between
    them. See module docstring and DUAL_AGENT_DESIGN.md section 9 for the
    coupling rationale.

    ``train_cfg`` shape (plain dict, not a dataclass -- this runner is not
    yet wired into mjlab's tyro CLI task registry; construct directly, the
    same way ``dualagent_phase0_gate.py`` constructed a runner class
    directly against a real env)::

        {
            "num_steps_per_env": int,
            "max_iterations": int,
            "save_interval": int,
            "logger": "wandb" | "tensorboard",
            "wandb_project": str,
            "run_name": str,
            "upload_model": bool,
            "check_for_nan": bool,   # optional, default True
            "lower": {"actor": {...}, "critic": {...}, "algorithm": {...}},
            "upper": {"actor": {...}, "critic": {...}, "algorithm": {...}},
        }
    """

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.env = env
        self.cfg = train_cfg
        self.device = device
        self.gpu_world_size = 1
        self.gpu_global_rank = 0
        self.is_distributed = False

        # Fail loud before constructing anything if the reward partition
        # itself is misconfigured (missing/duplicate/empty/misindexed terms).
        validate_reward_partition(env)

        total_action_dim = getattr(env, "num_actions", None)
        if total_action_dim is None:
            total_action_dim = env.unwrapped.action_manager.total_action_dim
        if total_action_dim != ACTION_DIM:
            raise ValueError(
                f"Env action dim {total_action_dim} != ACTION_DIM={ACTION_DIM} -- "
                "LEG_WAIST_SLICE/ARM_SLICE indexing assumes the standard G1 29-dim action space."
            )

        obs = self.env.get_observations()
        num_steps_per_env = train_cfg["num_steps_per_env"]
        # Lower-only behavior-preservation anchor (2026-07-22, Phase 4):
        # `train_cfg["lower_anchor_ckpt"]` (default None -- off) points at
        # a checkpoint whose "lower" actor is frozen and used as the
        # anchor target. Deliberately only threaded through `self.lower`'s
        # construction -- the upper agent never receives an anchor,
        # per explicit instruction.
        self.lower = _build_agent(
            obs,
            train_cfg["lower"],
            N_LOWER,
            env.num_envs,
            num_steps_per_env,
            device,
            anchor_ckpt_path=train_cfg.get("lower_anchor_ckpt"),
        )
        self.upper = _build_agent(obs, train_cfg["upper"], N_UPPER, env.num_envs, num_steps_per_env, device)

        logger_cfg = {
            "num_steps_per_env": num_steps_per_env,
            "algorithm": {"rnd_cfg": None},
            "logger": train_cfg.get("logger", "wandb"),
            "wandb_project": train_cfg.get("wandb_project", "mjlab"),
            "run_name": train_cfg.get("run_name", ""),
        }
        self.logger = Logger(
            log_dir=log_dir,
            cfg=logger_cfg,
            env_cfg=env.cfg,
            num_envs=env.num_envs,
            is_distributed=False,
            gpu_world_size=1,
            gpu_global_rank=0,
            device=device,
        )
        self.current_learning_iteration = 0

        # Run metadata that must never be lost to a silent default
        # (2026-07-22 frame-consistency fix, see PLAN_LOG.md): captured
        # once here, at construction, and merged into EVERY save() call
        # below -- not left to each caller to remember to pass -- so a
        # checkpoint can always answer "which frame was this trained
        # under" without needing the original launch command.
        base_env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        hand_pose_term = None
        if hasattr(base_env, "command_manager"):
            try:
                hand_pose_term = base_env.command_manager.get_term("hand_pose")
            except KeyError:
                hand_pose_term = None
        self._run_metadata = {
            "hand_tracking_frame": hand_pose_term.active_frame if hand_pose_term is not None else "unknown",
        }
        print(f"[INFO] Run metadata (serialized into every checkpoint): {self._run_metadata}")

        # Handle to the disturbance term for curriculum-state save/load
        # (2026-07-23 fix, Step 1 of the dwell-bug follow-up): previously
        # HandForceFieldCommand.curriculum_state_dict()/load_curriculum_
        # state_dict() existed but were never actually called anywhere in
        # this runner, so a checkpoint resume always restarted the
        # dwell/streak counters cold -- harmless for the deliberate
        # fresh-CLI-scale launches this project has used so far, but a
        # real gap for a genuine mid-training interruption/resume (which
        # could reproduce a variant of the same repeated-retreat bug via
        # a different path: streaks/dwell reset to 0 on resume, then
        # immediately re-triggering with no cooldown). Same lookup
        # pattern as hand_pose_term above.
        self._hand_disturbance_term = None
        if hasattr(base_env, "command_manager"):
            try:
                self._hand_disturbance_term = base_env.command_manager.get_term("hand_disturbance")
            except KeyError:
                self._hand_disturbance_term = None

        # Deterministic curriculum-eval gate, ported from
        # ForceEstimatorPPO._run_deterministic_curriculum_eval (2026-07-20
        # single-agent fix) to the dual-agent path (2026-07-21): confirmed
        # this session that HandForceFieldCommand's
        # _deterministic_fall_rate_ema never moves off its cold-start value
        # (0.175) for the dual-agent path at all, since nothing here ever
        # called term.report_deterministic_eval -- curriculum_use_
        # deterministic_eval has been a silent no-op gate for every
        # dual-agent run so far, always reading a frozen/stale value.
        # 0 = disabled (opt-in, matches this project's convention).
        self._curriculum_eval_interval_iters = int(train_cfg.get("curriculum_eval_interval_iters", 0))
        self._curriculum_eval_steps = int(train_cfg.get("curriculum_eval_steps", 200))
        self._iters_since_curriculum_eval = 0

    def _run_deterministic_curriculum_eval(self, obs):
        """Run a short deterministic rollout on the SAME env instances
        (both agents acting via their mean output, no sampling), measure
        the real noise-free fall rate, and feed it to the disturbance
        term's gate. Mirrors ForceEstimatorPPO's single-agent version:
        does not call process_env_step/compute_returns on either agent --
        these steps never enter either agent's PPO update, only the
        curriculum's own bookkeeping (which runs unconditionally inside
        every env.step() regardless, same as normal training steps).
        Returns the fresh post-eval observation, to be used as the
        current iteration's rollout starting obs (this runner owns its
        own `learn()` loop directly, so no stashed-override indirection
        is needed the way ForceEstimatorPPO.act() requires against the
        single-agent base runner's own loop).
        """
        base_env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        term = base_env.command_manager.get_term("hand_disturbance")
        tm = base_env.termination_manager

        lower_was_training = self.lower.actor.training
        upper_was_training = self.upper.actor.training
        self.lower.actor.eval()
        self.upper.actor.eval()

        # 2026-07-22 (Stage 4 spike investigation): accumulate vx/vy/yaw/
        # hand-left/hand-right error tensors over this SAME deterministic
        # rollout, alongside fall rate -- computed via the stateless
        # ``compute_det_eval_tracking_errors`` helper (force_field.py), NOT
        # the stochastic-EMA ``_observe_vel_xy_tracking``/
        # ``_observe_hand_tracking`` methods, so this evaluator never
        # mutates that EMA state (verified by
        # ``stage4_det_gate_hardgates.py`` gate E). Kept as separate
        # per-metric accumulators (never combined into one vel_xy/hand
        # scalar), per the explicit finding that a combined metric hides
        # which axis is actually drifting.
        from humanoid_carry_mjlab.mdp.force_field import compute_det_eval_tracking_errors

        n_end = 0
        n_fall = 0
        vx_sum = vy_sum = yaw_sum = hand_left_sum = hand_right_sum = 0.0
        n_metric_steps = 0
        with torch.inference_mode():
            for _ in range(self._curriculum_eval_steps):
                lower_action = self.lower.actor(obs, stochastic_output=False)
                upper_action = self.upper.actor(obs, stochastic_output=False)
                full_action = compose_action(lower_action, upper_action)
                obs, _, dones, _ = self.env.step(full_action.to(self.env.device))
                obs = obs.to(self.device)
                if bool(dones.any()):
                    # env.step() returns `dones` as int64 (0/1), not bool --
                    # fell[dones] with an int tensor is fancy/gather
                    # indexing, NOT a boolean mask (same bug this project
                    # already found and fixed once in a diagnostic script;
                    # avoided here from the start).
                    dones_mask = dones.bool()
                    fell = tm.get_term("fell_over")
                    n_end += int(dones_mask.sum().item())
                    n_fall += int(fell[dones_mask].sum().item())

                errs = compute_det_eval_tracking_errors(
                    base_env, term.cfg.velocity_command_name, term.cfg.hand_pose_command_name
                )
                vx_sum += errs["vx_err"].mean().item()
                vy_sum += errs["vy_err"].mean().item()
                yaw_sum += errs["yaw_err"].mean().item()
                hand_left_sum += errs["hand_left_err"].mean().item()
                hand_right_sum += errs["hand_right_err"].mean().item()
                n_metric_steps += 1

        if lower_was_training:
            self.lower.actor.train()
        if upper_was_training:
            self.upper.actor.train()

        fall_rate = n_fall / max(n_end, 1)
        term.report_deterministic_eval(fall_rate)
        n = max(n_metric_steps, 1)
        term.report_deterministic_eval_multi(
            {
                "fall_rate": fall_rate,
                "vx_err": vx_sum / n,
                "vy_err": vy_sum / n,
                "yaw_err": yaw_sum / n,
                "hand_left_err": hand_left_sum / n,
                "hand_right_err": hand_right_sum / n,
            }
        )
        return obs

    def warm_start_bc(
        self,
        demo_ckpt_path: str,
        num_steps: int = 2000,
        lr: float = 1e-3,
        log_interval: int = 100,
        history_length: int = 5,
    ) -> dict:
        """Supervised BC warm-start for BOTH actors before any RL update --
        DUAL_AGENT_DESIGN.md section 8. A standalone pre-training stage, not
        a per-update loss term folded into ``learn()`` (unlike
        ``bc_residual_ppo.py``'s IL+RL composite loss, which supervises a
        residual on top of an already-converged frozen base): here, both
        actors start from a fresh/random init and need their OWN mean
        output pulled toward the demo's action on that slice, with no RL
        signal involved yet.

        Neither actor is frozen by this or after it -- both keep their own
        independent optimizer for the rest of training (constructed
        separately in ``__init__``); this method uses SEPARATE, temporary
        Adam optimizers scoped to each actor's own parameters only, so it
        never touches the main PPO optimizer's Adam moment state before
        real training begins.

        States are generated by stepping the env with the DEMO's OWN
        composed action (not the fresh/random student's) -- the student
        starts from a random init and would immediately produce unstable
        behavior if allowed to drive the env itself; imitating the demo's
        actions on the demo's own visited states is the standard, safer
        warm-start recipe. Caller is responsible for building the env with
        the force curriculum pinned at (or near) zero
        (``curriculum_gate_mode="fixed"``, ``curriculum_start_scale=0.0``)
        -- this method does not silently reconfigure the env's force
        curriculum itself.
        """
        demo = DemonstrationPolicy(demo_ckpt_path, device=self.device)
        lower_opt = torch.optim.Adam(self.lower.actor.parameters(), lr=lr)
        upper_opt = torch.optim.Adam(self.upper.actor.parameters(), lr=lr)

        obs = self.env.get_observations().to(self.device)
        self.lower.train_mode()
        self.upper.train_mode()

        lower_loss_val = upper_loss_val = float("nan")
        for step in range(num_steps):
            with torch.no_grad():
                # obs["actor"] is history-stacked (H=history_length) -- must
                # extract the current-step Stage-1 slice, NOT a naive
                # obs[:, :104] (see current_step_stage1_slice's docstring
                # for why that silently reconstructs the wrong thing once
                # history stacking is enabled).
                stage1_obs = current_step_stage1_slice(obs["actor"], history_length)
                demo_action = demo.action(stage1_obs)  # (N, ACTION_DIM), deterministic

            self.lower.actor.update_normalization(obs)
            self.upper.actor.update_normalization(obs)

            self.lower.actor(obs, stochastic_output=True)
            lower_target = demo_action[:, LEG_WAIST_SLICE]
            lower_loss = (
                -Normal(self.lower.actor.output_mean, self.lower.actor.output_std)
                .log_prob(lower_target)
                .sum(dim=-1)
                .mean()
            )
            lower_opt.zero_grad()
            lower_loss.backward()
            lower_opt.step()

            self.upper.actor(obs, stochastic_output=True)
            upper_target = demo_action[:, ARM_SLICE]
            upper_loss = (
                -Normal(self.upper.actor.output_mean, self.upper.actor.output_std)
                .log_prob(upper_target)
                .sum(dim=-1)
                .mean()
            )
            upper_opt.zero_grad()
            upper_loss.backward()
            upper_opt.step()

            lower_loss_val, upper_loss_val = lower_loss.item(), upper_loss.item()
            if step % log_interval == 0 or step == num_steps - 1:
                print(
                    f"[BC warm-start step {step}/{num_steps}] lower_loss={lower_loss_val:.4f} upper_loss={upper_loss_val:.4f}"
                )

            with torch.inference_mode():
                full_action = compose_action(lower_target, upper_target)
                obs, _, dones, _ = self.env.step(full_action.to(self.env.device))
                obs = obs.to(self.device)

        return {"final_lower_bc_loss": lower_loss_val, "final_upper_bc_loss": upper_loss_val}

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.lower.train_mode()
        self.upper.train_mode()
        self.logger.init_logging_writer()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            if self._curriculum_eval_interval_iters > 0:
                self._iters_since_curriculum_eval += 1
                if self._iters_since_curriculum_eval >= self._curriculum_eval_interval_iters:
                    self._iters_since_curriculum_eval = 0
                    obs = self._run_deterministic_curriculum_eval(obs)

            start = time.time()
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    lower_action = self.lower.act(obs)
                    upper_action = self.upper.act(obs)
                    full_action = compose_action(lower_action, upper_action)

                    obs, combined_rewards, dones, extras = self.env.step(full_action.to(self.env.device))
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, combined_rewards, dones)
                    obs, dones = obs.to(self.device), dones.to(self.device)

                    # Single cached read of the per-step term breakdown, from
                    # the SAME reward_manager.compute() call env.step() just
                    # ran -- never two independent reward-function passes for
                    # the two streams (module docstring, reward_partition.py).
                    lower_reward, upper_reward = compute_partitioned_rewards(self.env)
                    lower_reward = lower_reward.to(self.device)
                    upper_reward = upper_reward.to(self.device)

                    self.lower.process_env_step(obs, lower_reward, dones, extras)
                    self.upper.process_env_step(obs, upper_reward, dones, extras)

                    # Display-only bookkeeping (episode length, Metrics/* from
                    # extras["log"], a combined-reward trend) -- never fed
                    # back into either agent's training.
                    combined_display_reward = (lower_reward + upper_reward).detach()
                    self.logger.process_env_step(combined_display_reward, dones, extras, None)

                stop = time.time()
                collect_time = stop - start
                start = stop

                # Both agents' returns/advantages computed from the SAME
                # final observation, off the same completed rollout -- no
                # mid-rollout update for either.
                self.lower.compute_returns(obs)
                self.upper.compute_returns(obs)

            lower_loss = self.lower.update()
            upper_loss = self.upper.update()

            # Hard std clamp (this project's established structural fix for
            # clipped-action entropy runaway, force_estimator_ppo.py's
            # clamp_actor_action_std -- plain rsl_rl PPO.update() has no
            # equivalent of its own): rsl_rl only clamps std when building
            # the Normal for sampling/entropy, never the raw Parameter
            # itself, so Adam can walk it outside distribution_cfg's
            # std_range with nothing to pull it back. Per-outer-iteration
            # here (not per-minibatch like ForceEstimatorPPO.update()) --
            # a coarser but still real backstop; the primary fix is using
            # entropy_coef=0.0 and a real std_range in the first place
            # (train_dual_agent.py), which removes the persistent upward
            # gradient pressure this mechanism exists to catch.
            lower_std = clamp_actor_action_std(self.lower.actor)
            upper_std = clamp_actor_action_std(self.upper.actor)

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            loss_dict = {f"lower_{k}": v for k, v in lower_loss.items()}
            loss_dict.update({f"upper_{k}": v for k, v in upper_loss.items()})
            if lower_std is not None:
                loss_dict["lower_action_std_mean"] = lower_std
            if upper_std is not None:
                loss_dict["upper_action_std_mean"] = upper_std
            action_std = torch.cat(
                [
                    self.lower.get_policy().output_std.reshape(-1),
                    self.upper.get_policy().output_std.reshape(-1),
                ]
            )
            self.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=collect_time,
                learn_time=learn_time,
                loss_dict=loss_dict,
                learning_rate=self.lower.learning_rate,
                action_std=action_std,
                rnd_weight=None,
            )
            # Lower-actor anchor per-joint deviation (2026-07-22, Phase 4)
            # -- a 15-dim vector, not a scalar, so logged directly rather
            # than through loss_dict's flat-scalar convention.
            # "lower_anchor_loss" (the scalar) already reaches the logger
            # above via loss_dict (self.lower.update()'s own return value).
            per_joint = getattr(self.lower, "last_anchor_deviation_per_joint", None)
            if per_joint is not None and self.logger.writer is not None:
                from humanoid_carry_mjlab.rl.residual_actor import LEG_WAIST_JOINT_NAMES

                for name, value in zip(LEG_WAIST_JOINT_NAMES, per_joint.tolist()):
                    self.logger.writer.add_scalar(f"Anchor/deviation_{name}", value, it)

            if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
            self.logger.stop_logging_writer()

    def save(self, path: str, infos: dict | None = None) -> None:
        merged_infos = dict(infos) if infos else {}
        merged_infos.setdefault("run_metadata", self._run_metadata)
        if self._hand_disturbance_term is not None:
            merged_infos.setdefault("curriculum_state", self._hand_disturbance_term.curriculum_state_dict())
        saved_dict = {
            "lower": self.lower.save(),
            "upper": self.upper.save(),
            "iter": self.current_learning_iteration,
            "infos": merged_infos,
        }
        torch.save(saved_dict, path)
        if self.cfg.get("upload_model", True):
            self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
        restore_curriculum_state: bool = False,
    ) -> dict | None:
        loaded = torch.load(path, map_location=map_location, weights_only=False)
        load_iteration = self.lower.load(loaded["lower"], load_cfg, strict)
        self.upper.load(loaded["upper"], load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded["iter"]

        # Curriculum-state restore (2026-07-23 fix, Step 1) -- explicit
        # opt-in, NOT automatic: every resume this project has done so far
        # is a deliberate NEW training phase with its own explicit
        # --curriculum-scale (e.g. zero-force -> low-force, or resuming a
        # fixed-scale checkpoint into a moving curriculum), which should
        # start the dwell/streak bookkeeping fresh, not inherit whatever
        # state the source checkpoint happened to end at. Only a genuine
        # same-phase continuation (an interrupted run resuming itself)
        # should set this True.
        if restore_curriculum_state and self._hand_disturbance_term is not None:
            loaded_infos_for_curriculum = loaded.get("infos") or {}
            curriculum_state = loaded_infos_for_curriculum.get("curriculum_state")
            if curriculum_state is not None:
                self._hand_disturbance_term.load_curriculum_state_dict(curriculum_state)
                print(
                    f"[INFO] Restored curriculum state from checkpoint: "
                    f"scale={curriculum_state.get('curriculum_scale_value')}, "
                    f"steps_since_change={curriculum_state.get('steps_since_curriculum_change')}"
                )
            else:
                print("[WARNING] --resume-curriculum-state requested but checkpoint has no saved curriculum_state.")

        # Frame mode cannot silently default to a different convention
        # (2026-07-22 fix, see PLAN_LOG.md): a resumed run's frame may
        # legitimately differ from the checkpoint's own (e.g. upgrading a
        # pre-fix checkpoint to torso-relative training) -- that's fine,
        # but it must never happen SILENTLY. Loud print, not a hard
        # failure, since a deliberate frame-convention change on resume
        # is exactly what Stage 2 of tonight's plan does.
        loaded_infos = loaded.get("infos") or {}
        loaded_frame = loaded_infos.get("run_metadata", {}).get("hand_tracking_frame", "unknown")
        current_frame = self._run_metadata.get("hand_tracking_frame", "unknown")
        if loaded_frame != current_frame:
            print(
                f"[WARNING] hand-tracking frame convention changed on resume: "
                f"checkpoint was '{loaded_frame}', this run is '{current_frame}'. "
                "If unintentional, fix --hand-tracking-torso-relative before continuing."
            )
        return loaded.get("infos")

    def get_lower_policy(self, device: str | None = None) -> MLPModel:
        self.lower.eval_mode()
        return self.lower.get_policy().to(device)

    def get_upper_policy(self, device: str | None = None) -> MLPModel:
        self.upper.eval_mode()
        return self.upper.get_policy().to(device)
