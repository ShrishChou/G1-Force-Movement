"""PPO augmented with a behavior-cloning loss against a frozen,
pre-force demonstration policy -- for the residual arm-delta architecture
(2026-07-18 IL+RL runbook, see PLAN.md/PLAN_LOG.md).

``L_total = alpha * L_BC + L_RL``. ``L_BC`` is the negative log-likelihood
of the demonstration policy's action under the student's OWN current
Gaussian distribution, scoped to the residual's own 14-dim arm/wrist
output only (the backbone is frozen -- a loss term over leg/waist
dimensions would be mathematically inert, zero gradient to any trainable
parameter, since the residual never touches those dims -- but would
pollute logged values and waste compute). Reuses ``torch.distributions.Normal``
directly (the same primitive ``GaussianDistribution`` itself wraps
internally) rather than reimplementing Gaussian log-prob math.

Alpha is calibrated ONCE, at the first call to ``update()``, via a
gradient-norm-matching procedure on that call's own first minibatch (the
only point real rollout data -- advantages, returns, old log-probs --
exists to compute a real ``L_RL`` from), then held fixed as literal
scalars for the rest of the run (except during Phase 3's decay, which
mutates ``self.bc_alpha`` directly from outside).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.distributions import Normal

from humanoid_carry_mjlab.rl.arm_fk import ArmFK
from humanoid_carry_mjlab.rl.demo_policy import DemonstrationPolicy
from humanoid_carry_mjlab.rl.force_estimator_ppo import ForceEstimatorPPO, clamp_actor_action_std
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE

# Per-joint BC weights (ARM_SLICE order: left shoulder_pitch/roll/yaw, elbow,
# wrist_roll/pitch/yaw, then the same 7 for right) -- derived directly from
# matched_state_target_distance.py's per-joint marginal check (2026-07-18):
# rolled Step4's own validated checkpoint under real disturbance, substituted
# ONE joint's demo value at a time into Step4's own action, and measured
# whether that moved closer to or further from the actual commanded target.
# Weight = max(0, frac_closer_to_target - 0.5), normalized to mean 1 across
# the 14 dims -- joints where the demo is closer to target more often than
# chance get weight proportional to that margin; joints at or below chance
# get zero (excluded, not inverted -- we don't train AWAY from the demo,
# just stop pulling toward it where it isn't reliably right). Result: the
# demo's positive contribution was concentrated in shoulder_pitch (both
# sides, frac_closer ~97-98%) while wrist_pitch was consistently WORSE
# (frac_closer ~1-2%) -- a uniform, unweighted loss was averaging a real
# signal against a real anti-signal, which is why alpha and warmup/floor
# tuning alone never helped (see PLAN_LOG.md, "DECISIVE" entry).
#
# HOWEVER: a follow-up check (re-running the same marginal analysis
# against the DRIFTED policy the weighted loss itself produced, not
# Step4's original states) found shoulder_pitch's advantage nearly
# evaporates once training moves the policy at all (98%/97% closer on
# Step4's original states -> 58%/64%, barely above chance, on the
# drifted policy's own visited states) -- while wrist_pitch stayed
# reliably bad in BOTH regimes. "Which joints are worth imitating" is a
# property of the CURRENT policy's relationship to the demo, not a fixed
# property of the demo -- a static weighting goes stale exactly as
# training makes progress away from the state it was computed on. This
# constant is now only the INITIAL seed value (used for the very first
# minibatch, before any real rollout under the residual exists);
# ``BCResidualPPO`` recomputes ``self.arm_joint_weights`` periodically
# (every ``CARRY_BC_REWEIGHT_INTERVAL`` iterations, hard recompute, no
# EMA -- see ``_recompute_arm_joint_weights``) against the training
# policy's OWN current rollout, not a one-time snapshot.
_DEFAULT_ARM_JOINT_WEIGHTS = "2.240,1.315,1.673,1.213,0.0,0.0,0.186," "2.182,0.976,1.770,0.767,1.283,0.0,0.394"

# hand_pose_cmd_left/right's exact slice within the actor observation --
# confirmed empirically (not assumed): obs[:, 98:104] matches
# hand_pose_term.hand_pose_b byte-for-byte at a live env's first step.
# Stable across all obs-dim variants (104/112/118) since these terms are
# the last two in Stage 1's own 104-dim prefix, and Stage 2 only ever
# appends further terms after it (term-insertion-order guarantee, see
# PLAN_LOG.md).
TARGET_OBS_SLICE = slice(98, 104)


def clamp_residual_arm_std(actor) -> float | None:
    """Tighter clamp scoped to the residual's own ARM_SLICE dims only.

    Tried and REJECTED as the fix for Phase 1's pure-IL instability (see
    PLAN_LOG.md): clamping sigma alone removed an accidental brake --
    NLL's mean gradient is (mu - a_demo)/sigma^2, so an uncapped sigma
    inflating in response to early residual/demo mismatch was
    unintentionally suppressing the mean's own gradient early in
    training. Clamping sigma without replacing that role made the
    100%-fall-rate collapse happen ~30x FASTER (~iteration 40 vs. ~1250
    uncapped), not slower -- and a subsequent bc_weight-ramp attempt, and
    a BC-only warm-start pretraining pass with force structurally absent,
    both failed the same way too (3 independent attempts total -- see
    PLAN_LOG.md). Superseded by retiring the literal-zero-RL-floor recipe
    entirely in favor of a permanent, non-trivial RL floor plus a
    floor-respecting calibrated BC alpha -- see ``BCResidualPPO``'s
    ``rl_floor_coef``/``bc_alpha``. Left here, OFF by default (only
    applied if ``CARRY_RESIDUAL_ARM_STD_MAX`` is explicitly set), so
    re-enabling it for some other purpose doesn't require re-deriving
    this history.
    """
    dist = getattr(actor, "distribution", None)
    if dist is None or not hasattr(dist, "std_param"):
        return None
    hi_raw = os.environ.get("CARRY_RESIDUAL_ARM_STD_MAX")
    if not hi_raw:
        return None
    lo = float(dist.std_range[0])
    dist.std_param.data[ARM_SLICE].clamp_(lo, float(hi_raw))
    return float(dist.std_param.data[ARM_SLICE].mean().item())


class BCResidualPPO(ForceEstimatorPPO):
    """Extends ``ForceEstimatorPPO`` with a BC loss against a frozen
    demonstration policy, scoped to the residual's own action dims."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        demo_ckpt = os.environ.get("CARRY_DEMO_CKPT")
        self.demo_policy: DemonstrationPolicy | None = None
        if demo_ckpt:
            self.demo_policy = DemonstrationPolicy(demo_ckpt, device=self.device)
        weights_raw = os.environ.get("CARRY_BC_ARM_JOINT_WEIGHTS", _DEFAULT_ARM_JOINT_WEIGHTS)
        arm_joint_weights = torch.tensor([float(w) for w in weights_raw.split(",")], device=self.device)
        if arm_joint_weights.numel() != (ARM_SLICE.stop - ARM_SLICE.start):
            raise ValueError(
                f"CARRY_BC_ARM_JOINT_WEIGHTS must have {ARM_SLICE.stop - ARM_SLICE.start} entries, "
                f"got {arm_joint_weights.numel()}"
            )
        self.arm_joint_weights = arm_joint_weights
        # Periodic hard recompute of arm_joint_weights against the training
        # policy's OWN current rollout (see module docstring / PLAN_LOG.md
        # for why a one-time static weighting goes stale). No EMA --
        # different regimes can be genuinely different profiles, not just
        # noisier versions of each other, so blending them risks a
        # weighting correct for neither.
        self.reweight_interval = int(os.environ.get("CARRY_BC_REWEIGHT_INTERVAL", "45"))
        self.reweight_sample_size = int(os.environ.get("CARRY_BC_REWEIGHT_SAMPLE_SIZE", "300"))
        self._arm_fk: ArmFK | None = None
        self._update_calls = 0
        # bc_alpha=0.0 means pure RL (alpha=0 anchor); calibrated on the
        # first update() call, then scaled by CARRY_BC_ALPHA_MULTIPLIER
        # (1.0=mid, 0.25=low, 4.0=high -- the sweep script picks which).
        #
        # CARRY_BC_PURE=1: Phase 1's canary recipe -- NOT literal pure IL.
        # The literal alpha=infinity/zero-RL-floor anchor was tried and
        # found structurally unviable after 3 independent, well-isolated
        # attempts (arm-std clamp; a weighted bc_weight ramp; a BC-only
        # warm-start pretraining pass with force structurally absent) all
        # collapsed to a 100% fall rate on the same ~25-40 iteration
        # timescale regardless of mechanism (see PLAN.md/PLAN_LOG.md,
        # "near-zero RL floor is structurally non-viable" finding). The
        # residual-on-frozen-backbone architecture has no inherent
        # postural self-correction of its own once perturbed -- it
        # depends entirely on RL reward for that grounding, even in small
        # amounts.
        #
        # Replacement recipe: a permanent, non-trivial RL floor
        # (rl_floor_coef, empirically validated stable at 0.1 with
        # bc_weight~0 -- self-recovering, not just non-collapsing) plus a
        # BC alpha calibrated relative to THAT floor-scaled RL gradient
        # specifically (rl_floor_coef * alpha_mid), not full-strength RL
        # -- so BC's pull is properly proportioned to what RL actually
        # contributes in this exact loss, rather than an arbitrary,
        # ungrounded raw weight (which is what the rejected bc_weight
        # ramp was, and why it failed at the same speed as no floor at
        # all despite "looking small").
        self.bc_alpha = 0.0
        self.bc_alpha_multiplier = float(os.environ.get("CARRY_BC_ALPHA_MULTIPLIER", "1.0"))
        self.bc_pure = os.environ.get("CARRY_BC_PURE", "0") == "1"
        self.rl_floor_coef = float(os.environ.get("CARRY_RL_STABILITY_FLOOR", "0.1"))
        self._alpha_calibrated = self.demo_policy is None
        self._last_bc_loss = 0.0
        self._last_calibration: dict | None = None

    def _residual_params(self):
        return [p for n, p in self.actor.named_parameters() if n.startswith("residual_mlp.")]

    def _recompute_arm_joint_weights(self) -> None:
        """Hard-recompute ``self.arm_joint_weights`` against the JUST-
        COLLECTED rollout's own observations -- i.e. the training policy's
        current visited states, not a one-time snapshot from wherever
        training started. Same methodology as the matched-state
        diagnostic that motivated this (PLAN_LOG.md): substitute one
        joint's demo value at a time into the current policy's own
        action, FK, and measure whether that lands closer to the
        commanded target (read directly off TARGET_OBS_SLICE, not a live
        env query, so it stays exactly time-aligned with each stored
        observation regardless of whether that env has since resampled).
        """
        if self._arm_fk is None:
            joint_names = list(self._env.unwrapped.scene["robot"].joint_names[:29])
            self._arm_fk = ArmFK(joint_names)

        with torch.no_grad():
            obs_actor = self.storage.observations["actor"].reshape(-1, self.storage.observations["actor"].shape[-1])
            current_action = self.actor({"actor": obs_actor}, stochastic_output=False)
            demo_action = self.demo_policy.action(obs_actor)
            target = obs_actor[:, TARGET_OBS_SLICE]

            frac_closer = self._arm_fk.per_joint_frac_closer(
                current_action, demo_action, target, max_samples=self.reweight_sample_size
            )

        deviations = {jn: max(0.0, frac_closer[jn] - 0.5) for jn in self._arm_fk.arm_joint_names}
        mean_dev = sum(deviations.values()) / len(deviations)
        if mean_dev > 1e-8:
            new_weights = [deviations[jn] / mean_dev for jn in self._arm_fk.arm_joint_names]
        else:
            new_weights = [0.0 for _ in self._arm_fk.arm_joint_names]
        self.arm_joint_weights = torch.tensor(new_weights, device=self.device)
        print(
            f"[BC reweight @ update {self._update_calls}] frac_closer="
            f"{ {jn: round(v, 3) for jn, v in frac_closer.items()} } -> "
            f"weights={ [round(w, 3) for w in new_weights] }"
        )

    def _bc_loss(self, actor_obs_raw: torch.Tensor) -> torch.Tensor:
        """Per-joint-weighted NLL of the demo action under the student's
        current distribution, scoped to the residual's own ARM_SLICE dims
        only. Assumes ``self.actor``'s distribution has already been
        ``.update()``'d for this batch (i.e. called after
        ``self.actor(..., stochastic_output=True)``).

        Weighted, not a uniform sum across dims, because the matched-state
        target-distance check (PLAN_LOG.md) found the demo's per-joint
        value is NOT uniformly good: shoulder_pitch is closer to the
        commanded target ~97-98% of the time (real signal), while
        wrist_pitch is closer only ~1-2% of the time (real anti-signal). A
        uniform loss averages the two together; ``self.arm_joint_weights``
        (see ``_DEFAULT_ARM_JOINT_WEIGHTS``) down-weights/zeroes the joints
        where the demo isn't a reliable target instead of following it
        blindly on every dim equally."""
        demo_action = self.demo_policy.action(actor_obs_raw)
        mu = self.actor.output_mean[:, ARM_SLICE]
        std = self.actor.output_std[:, ARM_SLICE]
        log_prob_per_dim = Normal(mu, std).log_prob(demo_action[:, ARM_SLICE])
        weighted_log_prob = (log_prob_per_dim * self.arm_joint_weights).sum(dim=-1)
        return -weighted_log_prob.mean()

    def _calibrate_alpha(self, batch) -> None:
        """One-time gradient-norm-matching calibration on this call's first
        minibatch. Computes ||grad L_RL|| and ||grad L_BC|| w.r.t. the
        residual's own trainable parameters only, sets
        bc_alpha_mid/low/high, and fixes self.bc_alpha = bc_alpha_mid
        (the sweep script overrides this afterward with the specific
        alpha_low/mid/high value it wants for that run)."""
        original_batch_size = batch.observations.batch_size[0]
        self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        actions_log_prob = self.actor.get_output_log_prob(batch.actions)
        ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
        advantages = torch.squeeze(batch.advantages)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        entropy = self.actor.output_entropy[:original_batch_size]
        l_rl = surrogate_loss - self.entropy_coef * entropy.mean()

        residual_params = self._residual_params()
        grad_rl = torch.autograd.grad(l_rl, residual_params, retain_graph=True, allow_unused=True)
        norm_rl = torch.sqrt(
            sum((g.pow(2).sum() for g in grad_rl if g is not None), torch.tensor(0.0, device=self.device))
        )

        l_bc = self._bc_loss(batch.observations["actor"][:original_batch_size])
        grad_bc = torch.autograd.grad(l_bc, residual_params, allow_unused=True)
        norm_bc = torch.sqrt(
            sum((g.pow(2).sum() for g in grad_bc if g is not None), torch.tensor(0.0, device=self.device))
        )

        norm_rl_v, norm_bc_v = norm_rl.item(), norm_bc.item()
        alpha_mid = norm_rl_v / max(norm_bc_v, 1e-12)
        self._last_calibration = {
            "grad_norm_rl": norm_rl_v,
            "grad_norm_bc": norm_bc_v,
            "alpha_mid": alpha_mid,
            "alpha_low": 0.25 * alpha_mid,
            "alpha_high": 4.0 * alpha_mid,
        }
        self.bc_alpha = alpha_mid * self.bc_alpha_multiplier
        print(
            f"[BC calibration] ||grad L_RL||={norm_rl_v:.6f} ||grad L_BC||={norm_bc_v:.6f} "
            f"alpha_mid={alpha_mid:.6f} alpha_low={0.25*alpha_mid:.6f} alpha_high={4.0*alpha_mid:.6f} "
            f"-- using multiplier={self.bc_alpha_multiplier} -> bc_alpha={self.bc_alpha:.6f}"
        )
        self.optimizer.zero_grad()
        self._alpha_calibrated = True

    def update(self) -> dict:
        if self.demo_policy is None or self.estimator is None:
            return super().update()

        if self._update_calls == 0 or self._update_calls % self.reweight_interval == 0:
            self._recompute_arm_joint_weights()
        self._update_calls += 1

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_estimator_loss = 0.0
        mean_bc_loss = 0.0

        generator = (
            self.storage.recurrent_mini_batch_generator(self.num_learning_epochs, self.num_mini_batches)
            if self.actor.is_recurrent or self.critic.is_recurrent
            else self.storage.mini_batch_generator(self.num_learning_epochs, self.num_mini_batches)
        )

        first_batch = True
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if not self._alpha_calibrated and first_batch:
                self._calibrate_alpha(batch)
            first_batch = False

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

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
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

            bc_loss = self._bc_loss(batch.observations["actor"][:original_batch_size])

            if self.bc_pure:
                # Phase 1 canary recipe (retired literal alpha=infinity --
                # see __init__ docstring / PLAN_LOG.md): a permanent RL
                # floor, plus BC weighted by self.bc_alpha (calibrated
                # against the FULL-strength rl_loss gradient, same
                # procedure as every other alpha) scaled down by the same
                # rl_floor_coef -- i.e. bc's gradient stays properly
                # proportioned to what RL actually contributes at this
                # floor, not to a full-strength RL gradient that isn't
                # actually present in this loss.
                rl_loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                loss = self.rl_floor_coef * (rl_loss + self.bc_alpha * bc_loss)
            else:
                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                loss = loss + self.bc_alpha * bc_loss

            if self.symmetry and self.symmetry.use_mirror_loss:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            if self.freeze_estimator:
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

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            if not self.freeze_estimator:
                nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if not self.freeze_estimator:
                self.estimator.optimizer.step()
            clamp_actor_action_std(self.actor)
            clamp_residual_arm_std(self.actor)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_estimator_loss += estimator_loss.item()
            mean_bc_loss += bc_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "estimator": mean_estimator_loss / num_updates,
            "bc": mean_bc_loss / num_updates,
            "bc_alpha": self.bc_alpha,
            "bc_alpha_floored": self.rl_floor_coef * self.bc_alpha if self.bc_pure else self.bc_alpha,
        }
        self._last_bc_loss = loss_dict["bc"]
        surrogate = max(float(loss_dict["surrogate"]), 1e-3)
        ratio = float(loss_dict["estimator"]) / surrogate
        loss_dict["estimator_loss_ratio"] = min(ratio, 100.0)
        if self.estimator is not None:
            self._flush_estimator_rollout_mse(loss_dict)
        mean_std = clamp_actor_action_std(self.actor)
        if mean_std is not None:
            loss_dict["action_std_mean"] = mean_std
            self._check_std_watchdog(mean_std)
        mean_std_arm = clamp_residual_arm_std(self.actor)
        if mean_std_arm is not None:
            loss_dict["action_std_mean_arm"] = mean_std_arm
        self.storage.clear()
        return loss_dict
