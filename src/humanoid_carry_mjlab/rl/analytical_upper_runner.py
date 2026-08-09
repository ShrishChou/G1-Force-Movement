"""Architecture B (Track C, 2026-07-24 user redirect): single-agent PPO
runner for the lower-body policy, trained against a FROZEN analytical
upper controller. Structurally much simpler than
``MultiAgentOnPolicyRunner`` (only ONE trainable actor/critic pair, no
reward partitioning -- ``FrozenAnalyticalUpperEnvWrapper`` already
exposes a normal 15-dim-action VecEnv whose own ``env.step()`` reward IS
exactly what the lower policy should train on, given
``env_cfg_archB.py``'s reward wiring already excludes anything arm-
specific). Reuses ``_build_agent``/``clamp_actor_action_std`` from the
dual-agent lineage directly rather than re-deriving construction logic
that's already tested.
"""
from __future__ import annotations

import os

import torch
from rsl_rl.utils import check_nan
from rsl_rl.utils.logger import Logger

from humanoid_carry_mjlab.mdp.force_field import compute_det_eval_tracking_errors
from humanoid_carry_mjlab.rl.force_estimator_ppo import clamp_actor_action_std
from humanoid_carry_mjlab.rl.multi_agent_runner import _build_agent
from humanoid_carry_mjlab.rl.residual_actor import LEG_WAIST_SLICE

N_LOWER = LEG_WAIST_SLICE.stop - LEG_WAIST_SLICE.start


class AnalyticalUpperOnPolicyRunner:
    """Owns one ``PPO`` instance (the lower-body agent) and drives the
    rollout/update loop against a ``FrozenAnalyticalUpperEnvWrapper`` env
    (15-dim action space; arms driven internally by the frozen
    controller). ``train_cfg`` shape mirrors ``MultiAgentOnPolicyRunner``'s
    own, but with a single ``"lower"`` sub-dict (no ``"upper"``)::

        {
            "num_steps_per_env": int, "max_iterations": int,
            "save_interval": int, "logger": "wandb" | "tensorboard",
            "wandb_project": str, "run_name": str, "upload_model": bool,
            "lower": {"actor": {...}, "critic": {...}, "algorithm": {...}},
        }
    """

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.env = env
        self.cfg = train_cfg
        self.device = device

        total_action_dim = getattr(env, "num_actions", None)
        if total_action_dim != N_LOWER:
            raise ValueError(
                f"Env action dim {total_action_dim} != N_LOWER={N_LOWER} -- "
                "AnalyticalUpperOnPolicyRunner expects a FrozenAnalyticalUpperEnvWrapper env."
            )

        obs = self.env.get_observations()
        num_steps_per_env = train_cfg["num_steps_per_env"]
        self.lower = _build_agent(
            obs, train_cfg["lower"], N_LOWER, env.num_envs, num_steps_per_env, device,
        )

        logger_cfg = {
            "num_steps_per_env": num_steps_per_env,
            "algorithm": {"rnd_cfg": None},
            "logger": train_cfg.get("logger", "wandb"),
            "wandb_project": train_cfg.get("wandb_project", "mjlab"),
            "run_name": train_cfg.get("run_name", ""),
        }
        self.logger = Logger(
            log_dir=log_dir, cfg=logger_cfg, env_cfg=env.cfg, num_envs=env.num_envs,
            is_distributed=False, gpu_world_size=1, gpu_global_rank=0, device=device,
        )
        self.current_learning_iteration = 0

        # Periodic deterministic curriculum eval (2026-07-27 fix). Ported
        # from ``MultiAgentOnPolicyRunner._run_deterministic_curriculum_eval``:
        # before this, NOTHING on the Architecture-B path ever called
        # ``HandForceFieldCommand.report_deterministic_eval`` /
        # ``report_deterministic_eval_multi``, so
        # ``deterministic_fall_rate_ema`` stayed pinned at its cold-start
        # value and all six ``det_eval_*`` metrics stayed identically 0.0
        # for entire runs (confirmed over 2999 iterations x 3 seeds).
        # ``curriculum_eval_interval_iters = 0`` disables it.
        self._curriculum_eval_interval_iters = int(train_cfg.get("curriculum_eval_interval_iters", 0))
        self._curriculum_eval_steps = int(train_cfg.get("curriculum_eval_steps", 200))
        self._iters_since_curriculum_eval = 0

    def _run_deterministic_curriculum_eval(self, obs):
        """Short DETERMINISTIC rollout (actor mean, no exploration noise) on
        the SAME env instances, feeding both
        ``report_deterministic_eval(fall_rate)`` and
        ``report_deterministic_eval_multi({...})`` so the curriculum gate and
        the seven ``Metrics/hand_disturbance/*`` deterministic channels
        actually move. Returns the fresh post-eval observation, which the
        caller MUST use as the next rollout's starting obs (this runner owns
        its own ``learn()`` loop, so no stashed-override indirection is
        needed the way ``ForceEstimatorPPO.act()`` requires).

        Single-actor adaptation of the dual-agent version: there is no upper
        actor and no ``compose_action`` here -- the frozen analytical
        controller supplies the arm slice inside
        ``FrozenAnalyticalUpperEnvWrapper.step()``, so this steps
        ``self.env`` (the WRAPPER, exactly as the training rollout does) with
        a 15-dim lower action. Stepping the raw env instead would silently
        leave the arms uncommanded and measure a different system.

        Non-interference with training (each point is structural, not
        incidental):

        * **On-policy buffer**: never calls ``self.lower.act()``,
          ``process_env_step()``, ``compute_returns()`` or
          ``logger.process_env_step()`` -- the actor module is invoked
          directly, so nothing is appended to rollout storage and no
          transition from these steps can enter a PPO update.
        * **RNG stream**: the CPU + all CUDA generator states are snapshotted
          before the eval and restored afterwards, so the sequence of random
          numbers training draws (command resampling, action sampling,
          domain randomization) is unchanged by whether an eval ran.
        * **Curriculum bookkeeping**: the disturbance term's full
          ``curriculum_state_dict()`` is snapshotted and restored, so the
          eval's extra ``env.step()`` calls cannot dilute the stochastic
          ``fall_rate_ema``, bump ``episode_end_count`` /
          ``steps_since_curriculum_change``, or move ``curriculum_scale``.
          The deterministic reports are issued AFTER the restore, so each
          eval event advances the deterministic EMA exactly once. (The
          dual-agent version documents this dilution as an accepted side
          effect; it is avoidable, so it is avoided here.)
        * **Actor mode**: ``.eval()``/``.train()`` is save/restored.

        What is NOT restored, stated plainly: the simulator's physical state
        and ``episode_length_buf`` do advance by ``curriculum_eval_steps``
        extra env steps, because the eval shares the training env (same as
        the dual-agent and estimator paths this is ported from). Training
        resumes from the true post-eval observation, so the rollout stays
        self-consistent and on-distribution -- but a run WITH evals does not
        visit a bit-identical env trajectory to one without. Restoring
        counters without restoring physics would be worse (inconsistent), and
        a second full env would roughly double sim memory. Set
        ``--curriculum-eval-interval-iters 0`` for a bit-exact-trajectory
        comparison run.
        """
        base_env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        cm = getattr(base_env, "command_manager", None)
        tm = getattr(base_env, "termination_manager", None)
        if cm is None or tm is None:
            return obs
        try:
            term = cm.get_term("hand_disturbance")
        except KeyError:
            return obs

        curriculum_snapshot = term.curriculum_state_dict()
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        was_training = self.lower.actor.training
        self.lower.actor.eval()

        n_end = 0
        n_fall = 0
        vx_sum = vy_sum = yaw_sum = hand_left_sum = hand_right_sum = 0.0
        n_metric_steps = 0
        # inference_mode, not just no_grad -- the training rollout steps the
        # env inside inference_mode, so the env's buffers are inference
        # tensors and stepping under plain no_grad() raises "Inplace update
        # to inference tensor outside InferenceMode".
        with torch.inference_mode():
            for _ in range(self._curriculum_eval_steps):
                lower_action = self.lower.actor(obs, stochastic_output=False)
                obs, _, dones, _ = self.env.step(lower_action.to(self.env.device))
                obs = obs.to(self.device)
                if bool(dones.any()):
                    # env.step() returns `dones` as int64 (0/1), not bool --
                    # fell[dones] with an int tensor is fancy/gather indexing,
                    # NOT a boolean mask. Cast explicitly.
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

        if was_training:
            self.lower.actor.train()

        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        term.load_curriculum_state_dict(curriculum_snapshot)

        if n_end == 0:
            # No episode ended during the whole eval window -- n_fall/n_end is
            # undefined, and reporting the reference implementation's
            # n_fall/max(n_end,1) == 0.0 would be a FABRICATED "zero falls"
            # reading that drags the gate's EMA down on no evidence. Skip the
            # whole event instead (and say so), rather than logging a number
            # that was never measured.
            print(
                f"[WARN] deterministic curriculum eval: 0 episode ends in "
                f"{self._curriculum_eval_steps} steps -- no fall-rate evidence, "
                "skipping this eval event (raise --curriculum-eval-steps)."
            )
            return obs

        fall_rate = n_fall / n_end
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

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False,
              milestone_iterations: tuple[int, ...] = ()) -> None:
        """`milestone_iterations`: exact iteration numbers to force-save a
        checkpoint at (in addition to the regular `save_interval` cadence),
        e.g. (0, 250, 500, 1000, 2000) for Stage-1 milestone evaluation --
        `save_interval` alone won't necessarily land on these exact
        numbers. The final iteration is always saved regardless (existing
        behavior, unchanged)."""
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.lower.train_mode()
        self.logger.init_logging_writer()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            import time

            if self._curriculum_eval_interval_iters > 0:
                self._iters_since_curriculum_eval += 1
                if self._iters_since_curriculum_eval >= self._curriculum_eval_interval_iters:
                    self._iters_since_curriculum_eval = 0
                    obs = self._run_deterministic_curriculum_eval(obs)

            start = time.time()
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    lower_action = self.lower.act(obs)
                    obs, reward, dones, extras = self.env.step(lower_action.to(self.env.device))
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, reward, dones)
                    obs, dones = obs.to(self.device), dones.to(self.device)
                    reward = reward.to(self.device)

                    self.lower.process_env_step(obs, reward, dones, extras)
                    self.logger.process_env_step(reward.detach(), dones, extras, None)

                stop = time.time()
                collect_time = stop - start
                start = stop

                self.lower.compute_returns(obs)

            lower_loss = self.lower.update()
            lower_std = clamp_actor_action_std(self.lower.actor)

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            # `anchor_loss` is dropped, not logged: the behavior-preservation
            # anchor is a dual-agent-only lever (DualAgentPPO applies it only
            # when BOTH anchor_actor is not None AND anchor_coef > 0), and
            # this path constructs the agent with neither -- so
            # Loss/lower_anchor_loss was a permanently-0.0 channel that read
            # as "anchor active, deviation zero" rather than "no anchor".
            loss_dict = {f"lower_{k}": v for k, v in lower_loss.items() if k != "anchor_loss"}
            if lower_std is not None:
                loss_dict["lower_action_std_mean"] = lower_std
            self.logger.log(
                it=it, start_it=start_it, total_it=total_it,
                collect_time=collect_time, learn_time=learn_time,
                loss_dict=loss_dict, learning_rate=self.lower.learning_rate,
                action_std=self.lower.get_policy().output_std.reshape(-1),
                rnd_weight=None,
            )
            if self.logger.writer is not None and (it % self.cfg["save_interval"] == 0 or it in milestone_iterations):
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
            self.logger.stop_logging_writer()

    def save(self, path: str, infos: dict | None = None) -> None:
        merged_infos = dict(infos) if infos else {}
        saved_dict = {"lower": self.lower.save(), "iter": self.current_learning_iteration, "infos": merged_infos}
        torch.save(saved_dict, path)
        if self.cfg.get("upload_model", True):
            self.logger.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None,
             lower_key: str = "lower") -> dict | None:
        """``lower_key``: which top-level key of the SOURCE checkpoint to
        load the lower actor/critic from. Defaults to "lower" (loading
        another AnalyticalUpperOnPolicyRunner checkpoint or resuming this
        run's own). For Architecture B branch B1 ("Initialize the lower
        actor from model_3200_locked_reference.pt"), the source is a
        DUAL-agent checkpoint whose lower agent is ALSO stored under the
        key "lower" (MultiAgentOnPolicyRunner.save()'s own convention) --
        so the default already matches; no special-casing needed."""
        loaded = torch.load(path, map_location=map_location, weights_only=False)
        load_iteration = self.lower.load(loaded[lower_key], load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded["iter"]
        return loaded.get("infos")

    def get_lower_policy(self, device: str | None = None):
        self.lower.eval_mode()
        return self.lower.get_policy().to(device)

    @staticmethod
    def _partial_load_wider_input(module, src_state_dict: dict, module_label: str) -> None:
        """Load `src_state_dict` into `module`, whose own first-layer
        input dimension may be WIDER (new observation terms appended at
        the end -- e.g. the ZMP/capture-point critic additions, or the
        Architecture-B-specific actor terms) than what `src_state_dict`
        was trained with. Copies matching-shape params directly; for the
        input-dependent params (`obs_normalizer._mean/_var/_std`,
        `mlp.0.weight`), copies the old values into the first `old_dim`
        columns and ZEROES the newly-added columns of `mlp.0.weight` --
        per explicit instruction ("Initialize newly added first-layer
        observation weights to zero... so B1 begins close to the
        original [model]"), applied identically to both actor and
        critic for consistency (no reason to prefer injecting random
        noise into the critic's new balance-observation columns either).
        With mlp.0.weight's new columns exactly zero, the new
        observation channels contribute NOTHING to the first hidden
        layer's pre-activation regardless of their value, so (combined
        with every deeper layer being an exact copy) this gives an EXACT
        identity at initialization for ANY value of the new
        observations, not merely zero-padded ones."""
        dst_state_dict = module.state_dict()
        new_sd = dict(dst_state_dict)
        input_dependent_keys = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std", "mlp.0.weight")
        for key, src_val in src_state_dict.items():
            if key not in dst_state_dict:
                raise RuntimeError(f"_partial_load_wider_input({module_label}): unexpected key '{key}' not present in fresh model.")
            dst_val = dst_state_dict[key]
            if src_val.shape == dst_val.shape:
                new_sd[key] = src_val
            elif key in input_dependent_keys:
                old_dim = src_val.shape[-1]
                new_val = dst_val.clone()
                new_val[..., :old_dim] = src_val
                if key == "mlp.0.weight":
                    new_val[..., old_dim:] = 0.0
                new_sd[key] = new_val
            else:
                raise RuntimeError(
                    f"_partial_load_wider_input({module_label}): unexpected shape mismatch for '{key}': "
                    f"checkpoint {tuple(src_val.shape)} vs fresh model {tuple(dst_val.shape)}."
                )
        module.load_state_dict(new_sd, strict=True)

    def load_partial_lower_actor(self, path: str, map_location: str | None = None, lower_key: str = "lower") -> None:
        """RETIRED 2026-07-27, NO LONGER CALLED -- do not reintroduce
        without re-establishing the prefix property below. The 2026-07-26
        lean actor contract (env_cfg_archB.py dropped the 145-dim `actions`
        term and replaced uniform-5 history with per-term strided-7 /
        short-1) changed the actor observation layout in the MIDDLE of the
        vector, so it is no longer a prefix-superset of any pre-lean
        checkpoint's. Worse, the old dual-agent widths still FIT inside the
        current ones (590 <= 810), so this would load silently and map every
        weight column onto the wrong observation rather than raising.
        `train_analytical_upper.py --init-branch b1` now hard-fails instead.

        Original contract (Track C, 2026-07-24): load model_3200's lower
        actor+critic into THIS run's (possibly wider) actor+critic, whose
        obs spaces extend model_3200's own with new Architecture-B-
        specific terms appended at the END (verified directly, not
        assumed -- see env_cfg_archB.py's comment: term lists share an
        identical byte-for-byte PREFIX in every configuration; new terms
        are always strictly appended). Both actor and critic go through
        `_partial_load_wider_input` -- a plain strict load works fine
        when a module's width happens to match exactly (e.g. B1's critic
        before the ZMP/capture-point observations existed), and the
        partial-load path is a no-op superset of that case (old_dim ==
        new_dim reduces to a normal copy), so there's no need to
        special-case "did this particular run add balance observations."
        """
        loaded = torch.load(path, map_location=map_location, weights_only=False)
        src = loaded[lower_key]
        actor = self.lower._raw_actor  # DualAgentPPO's own convention, mirrors .save()/.load() above
        critic = self.lower._raw_critic
        self._partial_load_wider_input(critic, src["critic_state_dict"], "critic")
        self._partial_load_wider_input(actor, src["actor_state_dict"], "actor")
