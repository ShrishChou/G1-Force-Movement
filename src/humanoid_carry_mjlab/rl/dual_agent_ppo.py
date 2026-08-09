"""Plain PPO extended with always-on KL divergence and gradient-norm
logging, for the dual-agent lower/upper agents.

Neither ``ForceEstimatorPPO`` (drags in the force estimator, the
deterministic-curriculum-eval hook, and residual-actor-specific
saturation stats -- none of which apply to a dual-agent lower/upper
`PPO` instance) nor plain ``rsl_rl.algorithms.ppo.PPO`` (only computes KL
when ``schedule == "adaptive"``, and never returns a gradient-norm value
at all) is the right fit. This class is a lean, dual-agent-appropriate
version of the same instrumentation fix ``ForceEstimatorPPO`` already
applies for the single-agent path (2026-07-20 note there: "optimization-
instability diagnosis needs a KL trace regardless of schedule").

Added per explicit request (2026-07-21, offline-evaluation review): the
zero-force smoke test's own training log had no KL or gradient-norm
trace to check against a "no sustained late-run spike" stability
criterion -- value loss/entropy/reward components were logged, but KL
and gradient norms were not. This closes that gap for the NEXT run
(the already-running smoke test predates this fix and cannot be
retroactively instrumented).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.utils import resolve_optimizer


class DualAgentPPO(PPO):
    """Plain PPO, plus: KL divergence always logged (not gated on
    ``schedule == "adaptive"``), pre-clip gradient norms for both actor
    and critic captured and logged every update, and (FALCON port #5,
    FALCON_PORT_ANALYSIS.md) separate actor/critic optimizers with
    independent learning rates and weight decay -- FALCON's own
    ``ppo_decoupled_wbc_ma.yaml`` uses two separate Adam optimizers
    (``actor_learning_rate=1e-4``, ``critic_learning_rate=1e-4``,
    ``weight_decay=1e-2``), not rsl_rl's single combined-parameter
    optimizer with no weight decay at all. Decoupling the optimizers also
    means the critic's (typically noisier, higher-magnitude) value-loss
    gradient can no longer perturb the actor's Adam moment estimates
    through a shared parameter group, and vice versa.
    """

    def __init__(
        self,
        actor,
        critic,
        storage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        actor_learning_rate: float = 1e-4,
        critic_learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        multi_gpu_cfg: dict | None = None,
        anchor_actor=None,
        anchor_coef: float = 0.0,
    ) -> None:
        super().__init__(
            actor,
            critic,
            storage,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            clip_param=clip_param,
            gamma=gamma,
            lam=lam,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
            # Placeholder -- super().__init__ builds a combined actor+critic
            # optimizer we immediately discard below in favor of two
            # separate ones. Passed through only because PPO.__init__
            # requires a value.
            learning_rate=actor_learning_rate,
            max_grad_norm=max_grad_norm,
            optimizer=optimizer,
            use_clipped_value_loss=use_clipped_value_loss,
            schedule=schedule,
            desired_kl=desired_kl,
            normalize_advantage_per_mini_batch=normalize_advantage_per_mini_batch,
            device=device,
            rnd_cfg=rnd_cfg,
            symmetry_cfg=symmetry_cfg,
            multi_gpu_cfg=multi_gpu_cfg,
        )
        optimizer_class = resolve_optimizer(optimizer)
        self.actor_optimizer = optimizer_class(
            self.actor.parameters(), lr=actor_learning_rate, weight_decay=weight_decay
        )
        self.critic_optimizer = optimizer_class(
            self.critic.parameters(), lr=critic_learning_rate, weight_decay=weight_decay
        )
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        # Deleted, not left aliased, so any code path that still expects a
        # single combined optimizer fails loudly (AttributeError) instead
        # of silently updating only half the parameters.
        del self.optimizer

        # Lower-only behavior-preservation anchor (2026-07-22, Phase 4 of
        # the post-Stage-4-spike investigation): a mean-action MSE
        # regularizer pulling THIS actor's mean output toward a frozen
        # reference actor's mean output on the same observations --
        # L_anchor = anchor_coef * ||mu(o) - mu_ref(o)||^2. The
        # deterministic multi-metric gate (Phase 1) can stop the
        # CURRICULUM from advancing into a regime where drift is
        # detected, but Stage 4's spike happened while force scale sat
        # FIXED at 0.275, so gating alone can't prevent the drift from
        # occurring in the first place -- this anchor is the direct
        # countermeasure, applied only to whichever agent this PPO
        # instance is constructed for (intended: lower only, per explicit
        # instruction -- this class has no opinion on which agent it is;
        # the caller simply never passes anchor_actor for the upper
        # instance). Touches ONLY the mean-action term: no coupling to
        # critic parameters, the distribution's std parameter, or
        # privileged critic-only observations. `anchor_actor` is frozen
        # (requires_grad_(False), eval()) here, not left to the caller, so
        # a caller can't forget to freeze it. Off by default
        # (`anchor_actor=None`) -- update() computes and adds the anchor
        # term only when both `anchor_actor is not None` and
        # `anchor_coef > 0`, an exact no-op otherwise (see update()).
        self.anchor_actor = anchor_actor
        self.anchor_coef = float(anchor_coef)
        if self.anchor_actor is not None:
            for p in self.anchor_actor.parameters():
                p.requires_grad_(False)
            self.anchor_actor.eval()
        # Populated once per update() call (mean over all minibatches),
        # for logging -- always present (zeros when the anchor is off),
        # matching this file's own loss_dict convention.
        self.last_anchor_loss = 0.0
        self.last_anchor_deviation_per_joint: torch.Tensor | None = None

    def save(self) -> dict:
        saved_dict = {
            "actor_state_dict": self._raw_actor.state_dict(),
            "critic_state_dict": self._raw_critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
        }
        if self.rnd:
            saved_dict["rnd_state_dict"] = self.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.rnd.optimizer.state_dict()
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if load_cfg is None:
            load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": True, "rnd": True}
        if load_cfg.get("actor"):
            self._raw_actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
        if load_cfg.get("critic"):
            self._raw_critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
        if load_cfg.get("rnd") and self.rnd:
            self.rnd.load_state_dict(loaded_dict["rnd_state_dict"], strict=strict)
            self.rnd.optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        return load_cfg.get("iteration", False)

    def update(self) -> dict:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_kl = 0.0
        mean_actor_grad_norm = 0.0
        mean_critic_grad_norm = 0.0
        mean_anchor_loss = 0.0
        anchor_deviation_sum: torch.Tensor | None = None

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

            # Always compute KL for logging, not just under schedule=="adaptive"
            # (same fix as ForceEstimatorPPO, applied here for the dual-agent path).
            with torch.inference_mode():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                kl_mean = torch.mean(kl)
            mean_kl += kl_mean.item()

            if self.desired_kl is not None and self.schedule == "adaptive":
                # Same desired_kl-based adjustment rule as plain PPO, applied
                # as a shared multiplicative factor to BOTH optimizers so
                # their independent base rates (actor_learning_rate/
                # critic_learning_rate) keep their configured ratio instead
                # of being pulled to a single shared value.
                with torch.inference_mode():
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.actor_learning_rate = max(1e-5, self.actor_learning_rate / 1.5)
                            self.critic_learning_rate = max(1e-5, self.critic_learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.actor_learning_rate = min(1e-2, self.actor_learning_rate * 1.5)
                            self.critic_learning_rate = min(1e-2, self.critic_learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(
                            [self.actor_learning_rate, self.critic_learning_rate], device=self.device
                        )
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.actor_learning_rate, self.critic_learning_rate = lr_tensor.tolist()
                    for param_group in self.actor_optimizer.param_groups:
                        param_group["lr"] = self.actor_learning_rate
                    for param_group in self.critic_optimizer.param_groups:
                        param_group["lr"] = self.critic_learning_rate
                    # Kept in sync for anything (e.g. MultiAgentOnPolicyRunner's
                    # logging call) still reading the single inherited
                    # self.learning_rate attribute as a proxy scalar.
                    self.learning_rate = self.actor_learning_rate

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

            if self.anchor_actor is not None and self.anchor_coef > 0.0:
                # Current actor's mean action: distribution_params[0] is
                # already the mean (GaussianDistribution.params returns
                # (mean, std)) from the stochastic forward pass just above
                # -- no second forward pass needed on the trainable side.
                current_mean = distribution_params[0]
                with torch.no_grad():
                    anchor_action = self.anchor_actor(
                        batch.observations,
                        masks=batch.masks,
                        hidden_state=batch.hidden_states[0],
                        stochastic_output=False,
                    )
                    anchor_mean = anchor_action[:original_batch_size]
                anchor_loss = self.anchor_coef * torch.mean((current_mean - anchor_mean) ** 2)
                loss = loss + anchor_loss
                mean_anchor_loss += anchor_loss.item()
                with torch.no_grad():
                    per_joint = (current_mean - anchor_mean).abs().mean(dim=0)
                anchor_deviation_sum = per_joint if anchor_deviation_sum is None else anchor_deviation_sum + per_joint

            if self.symmetry and self.symmetry.use_mirror_loss:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            # clip_grad_norm_ returns the PRE-clip total norm -- capture it
            # directly rather than adding a second, redundant norm computation.
            actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            mean_actor_grad_norm += float(actor_grad_norm)
            mean_critic_grad_norm += float(critic_grad_norm)

            self.actor_optimizer.step()
            self.critic_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.last_anchor_loss = mean_anchor_loss / num_updates
        self.last_anchor_deviation_per_joint = (
            (anchor_deviation_sum / num_updates).detach() if anchor_deviation_sum is not None else None
        )
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "kl": mean_kl / num_updates,
            "actor_grad_norm": mean_actor_grad_norm / num_updates,
            "critic_grad_norm": mean_critic_grad_norm / num_updates,
            "anchor_loss": self.last_anchor_loss,
        }
        self.storage.clear()
        return loss_dict
