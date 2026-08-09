"""PPO with an auxiliary force-estimator MSE loss."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups
from tensordict import TensorDict

from humanoid_carry_mjlab.mdp.force_field import HandForceFieldCommand
from humanoid_carry_mjlab.rl.force_estimator import ForceEstimator, resolve_force_estimator_config
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE

# Must match agent_cfg.clip_actions (rl_cfg.py) -- the bound
# RslRlVecEnvWrapper actually clamps sampled actions to. Used only for the
# saturation-rate diagnostic below; never itself applied to any action.
_ACTION_CLIP_BOUND = 1.0


def clamp_actor_action_std(actor: MLPModel) -> float | None:
    """Hard-clamp learnable action std Parameter into the distribution's range.

    rsl_rl clamps std only when building ``Normal`` for sampling/entropy. Adam
    can still drive ``std_param`` outside that range; once outside, clamp
    blocks gradients and the Parameter wedges above the max while entropy is
    computed on the clipped value — exactly the failed-run failure mode.
    Returns mean std after clamping, or ``None`` if no learnable std.
    """
    dist = getattr(actor, "distribution", None)
    if dist is None:
        return None
    lo, hi = float(dist.std_range[0]), float(dist.std_range[1])
    if hasattr(dist, "std_param"):
        dist.std_param.data.clamp_(lo, hi)
        return float(dist.std_param.detach().mean().item())
    if hasattr(dist, "log_std_param"):
        log_lo, log_hi = float(dist.log_std_range[0]), float(dist.log_std_range[1])
        dist.log_std_param.data.clamp_(log_lo, log_hi)
        return float(torch.exp(dist.log_std_param.detach()).mean().item())
    return None


class ForceEstimatorPPO(PPO):
    """Extends PPO with supervised force estimation on actor observations."""

    _ESTIMATOR_MSE_KEYS = ("coupled", "single_left", "single_right")

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        estimator_cfg: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.estimator = ForceEstimator(device=self.device, **estimator_cfg) if estimator_cfg else None
        # Frozen-estimator mode (10-hour batch plan, 2026-07-17): offline
        # pretraining produced real disentanglement signal that never
        # appeared under joint PPO training (see PLAN_LOG.md). This flag
        # skips the estimator's own optimizer step entirely -- actor/critic
        # still train normally via PPO, the estimator's weights (loaded from
        # an offline-pretrained checkpoint) never change.
        self.freeze_estimator = os.environ.get("CARRY_FREEZE_ESTIMATOR", "0") == "1"
        if self.freeze_estimator and self.estimator is not None:
            for p in self.estimator.parameters():
                p.requires_grad_(False)
        self._env: VecEnv | None = None
        self._estimator_mse_accum = {k: (0.0, 0) for k in self._ESTIMATOR_MSE_KEYS}
        # Residual magnitude/saturation by body group (2026-07-20, per
        # explicit review request) -- only meaningful for actors exposing
        # _last_residual_delta/_last_combined_mean (RoleInvertedResidualActor);
        # duck-typed via hasattr in _accumulate_residual_stats, a no-op for
        # any other actor class.
        self._residual_stats_accum = {
            "arm_mag_sum": 0.0,
            "arm_sat_count": 0,
            "arm_n": 0,
            "leg_waist_mag_sum": 0.0,
            "leg_waist_sat_count": 0,
            "leg_waist_n": 0,
        }
        # Abort if mean action std sits near the clamp ceiling for too long.
        # Default 0.95 * std_max so a max of 0.6 trips around mean≥0.57.
        dist = getattr(self.actor, "distribution", None)
        std_max = float(dist.std_range[1]) if dist is not None else 0.6
        default_watch = 0.95 * std_max
        self._std_watchdog_max = float(os.environ.get("CARRY_ACTION_STD_WATCHDOG", str(default_watch)))
        self._std_watchdog_patience = int(os.environ.get("CARRY_ACTION_STD_WATCHDOG_PATIENCE", "50"))
        self._std_watchdog_hits = 0
        clamp_actor_action_std(self.actor)

        # Deterministic curriculum-eval gate (2026-07-20 fix, see
        # HandForceFieldCommandCfg.curriculum_use_deterministic_eval):
        # confirmed via roleinverted_trainmatched_fallrate.py that the raw
        # stochastic-rollout fall_rate_ema gates on exploration noise, not
        # real policy competence (84% fall rate sampled stochastically vs.
        # 0% deterministic, same checkpoint, same real push perturbations)
        # -- this is why curriculum_scale never advanced past 0 across a
        # full 25000-iteration run. 0 = disabled (opt-in, matches this
        # project's convention of new levers being off by default).
        self._curriculum_eval_interval_iters = int(os.environ.get("CARRY_CURRICULUM_EVAL_INTERVAL_ITERS", "0"))
        self._curriculum_eval_steps = int(os.environ.get("CARRY_CURRICULUM_EVAL_STEPS", "200"))
        self._iters_since_curriculum_eval = 0
        self._obs_override: TensorDict | None = None

    def _disturbance_term(self) -> HandForceFieldCommand | None:
        env = self._env
        if env is None:
            return None
        base = env.unwrapped if hasattr(env, "unwrapped") else env
        return base.command_manager.get_term("hand_disturbance")

    def act(self, obs: TensorDict) -> torch.Tensor:
        # After a deterministic curriculum eval, the runner's own `obs`
        # variable (its `learn()` loop only re-reads `obs` from env.step()'s
        # return value, never re-fetches it) is stale relative to the extra
        # env.step() calls _run_deterministic_curriculum_eval() just made --
        # swap in the real, fresh post-eval observation here instead of
        # letting the runner pass a step-old one into the next rollout.
        if self._obs_override is not None:
            obs = self._obs_override
            self._obs_override = None
        return super().act(obs)

    def _run_deterministic_curriculum_eval(self, obs: TensorDict) -> None:
        """Run a short deterministic rollout on the SAME env instances to
        measure the real (noise-free) fall rate, and feed it to the
        disturbance term's gate. Does not call process_env_step/add to
        rollout storage -- these steps never enter the PPO update, only the
        curriculum's own bookkeeping (which runs unconditionally inside
        every env.step() regardless, same as normal training steps).

        Minor, accepted side effect: since _observe_episode_outcomes() also
        runs on these steps, _fall_rate_ema (the stochastic-rollout number,
        kept only for logging/comparison now) picks up a small amount of
        these near-zero-fall deterministic steps too -- harmless for the
        gate (which reads _deterministic_fall_rate_ema instead), just makes
        the logged stochastic EMA a slightly-diluted comparison point.
        """
        term = self._disturbance_term()
        if term is None:
            return
        env = self._env
        base = env.unwrapped if hasattr(env, "unwrapped") else env
        tm = getattr(base, "termination_manager", None)
        if tm is None:
            return

        n_end = 0
        n_fall = 0
        was_training = self.actor.training
        self.actor.eval()
        # inference_mode, not just no_grad -- the runner's own rollout loop
        # (rsl_rl on_policy_runner.py) steps the env inside inference_mode,
        # so the env's internal buffers are inference tensors; stepping it
        # again under only no_grad() raises "Inplace update to inference
        # tensor outside InferenceMode" the first time env.step() tries to
        # write into one of those buffers.
        with torch.inference_mode():
            for _ in range(self._curriculum_eval_steps):
                actions = self.actor(obs, stochastic_output=False)
                obs, _, dones, _ = env.step(actions)
                if bool(dones.any()):
                    # env.step() returns `dones` as int64 (0/1), not bool --
                    # fell[dones] with an int tensor is fancy/gather indexing
                    # (picks fell[0] or fell[1] repeated per-env), NOT a
                    # boolean mask. Must cast explicitly.
                    dones_mask = dones.bool()
                    fell = tm.get_term("fell_over")
                    n_end += int(dones_mask.sum().item())
                    n_fall += int(fell[dones_mask].sum().item())
        if was_training:
            self.actor.train()

        fall_rate = n_fall / max(n_end, 1)
        term.report_deterministic_eval(fall_rate)
        self._obs_override = obs

    def _accumulate_estimator_rollout_mse(self, obs: TensorDict) -> None:
        if self.estimator is None:
            return
        term = self._disturbance_term()
        if term is None:
            return
        with torch.no_grad():
            pred = self.estimator.predict(obs)
            target = self.estimator.get_target(obs)
            per_env_mse = (pred - target).pow(2).mean(dim=-1)
            for key, mask in term.estimator_eval_masks().items():
                if not mask.any():
                    continue
                total, count = self._estimator_mse_accum[key]
                self._estimator_mse_accum[key] = (
                    total + per_env_mse[mask].sum().item(),
                    count + int(mask.sum().item()),
                )

    def _flush_estimator_rollout_mse(self, loss_dict: dict) -> None:
        single_vals: list[float] = []
        for key in self._ESTIMATOR_MSE_KEYS:
            total, count = self._estimator_mse_accum[key]
            loss_dict[f"estimator_mse_{key}_count"] = float(count)
            if count > 0:
                mean = total / count
                loss_dict[f"estimator_mse_{key}"] = mean
                if key.startswith("single_"):
                    single_vals.append(mean)
            else:
                # Keep a finite logged value so W&B charts don't drop to gaps.
                loss_dict[f"estimator_mse_{key}"] = float("nan")
            self._estimator_mse_accum[key] = (0.0, 0)
        if single_vals:
            loss_dict["estimator_mse_single_hand"] = sum(single_vals) / len(single_vals)
        else:
            loss_dict["estimator_mse_single_hand"] = float("nan")
        # Always log learning-rate so adaptive schedule is visible.
        loss_dict["learning_rate"] = float(self.learning_rate)

    def _accumulate_residual_stats(self) -> None:
        """Per-body-group residual magnitude + saturation rate, read off
        RoleInvertedResidualActor's last forward() call. No-op for any
        other actor class (duck-typed via hasattr, matching this
        codebase's existing convention for role-inversion-specific
        behavior, e.g. freeze_leg_waist_std_grad)."""
        delta = getattr(self.actor, "_last_residual_delta", None)
        combined = getattr(self.actor, "_last_combined_mean", None)
        if delta is None or combined is None:
            return
        acc = self._residual_stats_accum
        arm_delta = delta[..., ARM_SLICE].abs()
        leg_waist_delta = delta[..., LEG_WAIST_SLICE].abs()
        acc["arm_mag_sum"] += arm_delta.sum().item()
        acc["arm_n"] += arm_delta.numel()
        acc["leg_waist_mag_sum"] += leg_waist_delta.sum().item()
        acc["leg_waist_n"] += leg_waist_delta.numel()
        # Saturation proxy: fraction of the composed MEAN action (pre-
        # sample) at/beyond the actual clip bound RslRlVecEnvWrapper
        # applies to the sampled action. Computed on the mean, not a
        # stochastic sample, so this is a lower bound on true saturation
        # rate (sampling noise can only push more values into/past the
        # clip, never fewer) -- an honest, well-defined proxy, not an
        # exact count.
        acc["arm_sat_count"] += int((combined[..., ARM_SLICE].abs() >= _ACTION_CLIP_BOUND).sum().item())
        acc["leg_waist_sat_count"] += int((combined[..., LEG_WAIST_SLICE].abs() >= _ACTION_CLIP_BOUND).sum().item())

    def _flush_residual_stats(self, loss_dict: dict) -> None:
        acc = self._residual_stats_accum
        if acc["arm_n"] > 0:
            loss_dict["residual_mag_arm"] = acc["arm_mag_sum"] / acc["arm_n"]
            loss_dict["residual_sat_rate_arm"] = acc["arm_sat_count"] / acc["arm_n"]
        if acc["leg_waist_n"] > 0:
            loss_dict["residual_mag_leg_waist"] = acc["leg_waist_mag_sum"] / acc["leg_waist_n"]
            loss_dict["residual_sat_rate_leg_waist"] = acc["leg_waist_sat_count"] / acc["leg_waist_n"]
        for key in acc:
            acc[key] = 0.0 if "sum" in key else 0

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
    ) -> None:
        if self.estimator is not None:
            if not self.freeze_estimator:
                self.estimator.update_normalization(obs)
            self._accumulate_estimator_rollout_mse(obs)
        self._accumulate_residual_stats()
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict:
        # Placed before the estimator-mode early-return below so the
        # deterministic curriculum eval runs regardless of whether this
        # training run uses the in-algorithm estimator at all.
        if self._curriculum_eval_interval_iters > 0:
            self._iters_since_curriculum_eval += 1
            if self._iters_since_curriculum_eval >= self._curriculum_eval_interval_iters:
                self._iters_since_curriculum_eval = 0
                self._run_deterministic_curriculum_eval(self._env.get_observations())

        if self.estimator is None:
            return super().update()

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_estimator_loss = 0.0
        mean_kl = 0.0

        generator = (
            self.storage.recurrent_mini_batch_generator(self.num_learning_epochs, self.num_mini_batches)
            if self.actor.is_recurrent or self.critic.is_recurrent
            else self.storage.mini_batch_generator(self.num_learning_epochs, self.num_mini_batches)
        )

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Always compute KL for logging (schedule="fixed" runs otherwise
            # never touch this at all -- 2026-07-20, per explicit review:
            # optimization-instability diagnosis needs a KL trace regardless
            # of whether the adaptive LR schedule is in use). Monitoring
            # only when schedule != "adaptive" -- does not affect
            # self.learning_rate in that case.
            with torch.inference_mode():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                kl_mean = torch.mean(kl)
            mean_kl += kl_mean.item()

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            if self.symmetry and self.symmetry.use_mirror_loss:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            if self.freeze_estimator:
                # Monitoring only -- no graph, no contribution to the shared
                # loss, no optimizer step. Weights come from an offline-
                # pretrained checkpoint and never change during PPO.
                with torch.no_grad():
                    estimator_loss = self.estimator.compute_loss(batch.observations[:original_batch_size])
            else:
                estimator_loss = self.estimator.compute_loss(batch.observations[:original_batch_size])
                loss = loss + self.estimator.loss_coef * estimator_loss

            self.optimizer.zero_grad()
            if not self.freeze_estimator:
                self.estimator.optimizer.zero_grad()
            loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            # Role-inverted actor only (duck-typed, no effect on any other
            # actor class): the RL surrogate's log_prob spans all 29 dims,
            # so without this the frozen base's own leg/waist exploration
            # scale would drift under PPO despite being meant to stay
            # fully frozen -- see role_inverted_actor.py.
            if hasattr(self.actor, "freeze_leg_waist_std_grad"):
                self.actor.freeze_leg_waist_std_grad()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            if not self.freeze_estimator:
                nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if not self.freeze_estimator:
                self.estimator.optimizer.step()
            clamp_actor_action_std(self.actor)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_estimator_loss += estimator_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "estimator": mean_estimator_loss / num_updates,
            "kl": mean_kl / num_updates,
        }
        # Near-zero surrogate produced multi-million W&B spikes (display noise).
        # Floor the denominator and cap the logged ratio; leave MSE numerators alone.
        surrogate = max(float(loss_dict["surrogate"]), 1e-3)
        ratio = float(loss_dict["estimator"]) / surrogate
        loss_dict["estimator_loss_ratio"] = min(ratio, 100.0)
        if self.estimator is not None:
            self._flush_estimator_rollout_mse(loss_dict)
        self._flush_residual_stats(loss_dict)
        mean_std = clamp_actor_action_std(self.actor)
        if mean_std is not None:
            loss_dict["action_std_mean"] = mean_std
            self._check_std_watchdog(mean_std)
        self.storage.clear()
        return loss_dict

    def _check_std_watchdog(self, mean_std: float) -> None:
        """Stop training if action std saturates the hard clamp (entropy runaway)."""
        if mean_std < self._std_watchdog_max:
            self._std_watchdog_hits = 0
            return
        self._std_watchdog_hits += 1
        if self._std_watchdog_hits == 1 or self._std_watchdog_hits % 10 == 0:
            print(
                f"[WARN] Mean action std {mean_std:.3f} >= watchdog "
                f"{self._std_watchdog_max:.3f} ({self._std_watchdog_hits}/"
                f"{self._std_watchdog_patience} consecutive updates)."
            )
        if self._std_watchdog_hits >= self._std_watchdog_patience:
            raise RuntimeError(
                f"Action-std watchdog: mean std {mean_std:.3f} sat at the clamp "
                f"ceiling for {self._std_watchdog_patience} updates. Refusing to "
                "continue into the clipped-Gaussian entropy runaway that NaN'd "
                "force-reactive-v1. Lower entropy_coef or inspect rewards."
            )

    def train_mode(self) -> None:
        super().train_mode()
        if self.estimator:
            self.estimator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        if self.estimator:
            self.estimator.eval()

    def save(self) -> dict:
        saved = super().save()
        if self.estimator:
            saved["estimator_state_dict"] = self.estimator.state_dict()
            saved["estimator_optimizer_state_dict"] = self.estimator.optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if self.estimator and "estimator_state_dict" in loaded_dict:
            ckpt_sd = loaded_dict["estimator_state_dict"]
            cur_sd = self.estimator.state_dict()
            shape_mismatch = any(k in cur_sd and tuple(v.shape) != tuple(cur_sd[k].shape) for k, v in ckpt_sd.items())
            if shape_mismatch:
                # Growing the actor's observation (e.g. the frozen-estimator
                # output added as a new actor term) also grows this
                # in-algorithm estimator's own input size, since it reads
                # from the same obs group -- it isn't functionally used
                # when CARRY_FREEZE_ESTIMATOR=1 wires in a separate,
                # standalone frozen estimator instead, so a fresh
                # (randomly-initialized) start here is harmless. Crashing
                # on a plain strict=False load_state_dict would not be:
                # strict only tolerates missing/unexpected keys, not shape
                # mismatches on keys present in both.
                print(
                    "[INFO] In-algorithm estimator_state_dict shape mismatch "
                    "with the current model (observation growth) -- skipping "
                    "load, keeping fresh initialization. Harmless if a "
                    "separate frozen estimator is wired into the actor's "
                    "observation instead (CARRY_FROZEN_ESTIMATOR_CKPT)."
                )
            else:
                self.estimator.load_state_dict(ckpt_sd, strict=strict)
                if "estimator_optimizer_state_dict" in loaded_dict:
                    self.estimator.optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        return super().load(loaded_dict, load_cfg, strict)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> ForceEstimatorPPO:
        alg_class: type[ForceEstimatorPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))

        default_sets = ["actor", "critic", "estimator_state", "estimator_target"]
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        from rsl_rl.extensions import (  # noqa: PLC0415
            resolve_rnd_config,
            resolve_symmetry_config,
        )

        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)
        cfg["algorithm"] = resolve_force_estimator_config(cfg["algorithm"], obs, cfg["obs_groups"])

        estimator_cfg = cfg["algorithm"].pop("estimator_cfg", None)
        if estimator_cfg is None:
            estimator_cfg = cfg.pop("estimator_cfg", None)

        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        if cfg["algorithm"].pop("share_cnn_encoders", None):
            cfg["critic"]["cnns"] = actor.cnns
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)

        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        alg = alg_class(
            actor,
            critic,
            storage,
            device=device,
            estimator_cfg=estimator_cfg,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        alg._env = env  # noqa: SLF001 -- PPO attaches env for estimator GT access
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
