"""Role-inverted residual actor -- Runbook (2026-07-19): invert which
policy is frozen, matching the validated published pattern (Ankile et
al. 2025, ResFiT) rather than the earlier composite-loss configuration
(RL-converged Step 4 frozen as base, BC composed as a loss term on top
-- landed in the noise floor across three distinct loss-shaping
mechanisms, confirmed via a matched RL-only offline baseline).

Frozen base = the already-verified, force-blind Stage-1 demonstration
checkpoint (precise reaching, zero compliance of its own), reused
directly -- not retrained, no separate BC-training step. Residual = a
freshly-initialized module, trained via PURE RL reward, no BC loss at
all. Since the base has zero exposure to force, ALL compliant/reactive
behavior must come from the residual -- base reaches, residual reacts.

Whole-body residual extension (2026-07-20, see PLAN_LOG.md's FALCON
comparison): the original design scoped the residual to ARM_SLICE only,
with a hard zero-gradient guarantee on legs/waist (matching
ResidualArmDeltaActor's structural argument). That guarantee is exactly
why a real force curriculum could never be passed once one was finally
enabled -- FALCON (arXiv 2505.06776, CMU)'s dual-agent design keeps its
*lower-body* locomotion agent live-trained specifically so it can react
to disturbance; a permanently frozen leg backbone has no analogous
pathway. `leg_waist_residual_scale` (default 0.0, exact prior behavior)
opt-in extends the residual to also output a small, independently-scaled
delta on LEG_WAIST_SLICE, with its own trainable (not base-inherited,
not gradient-masked) exploration std -- the base's leg/waist MEAN action
is still never retrained (avoids the catastrophic-forgetting risk a full
unfreeze would reintroduce), but the composed policy now has a genuine,
bounded mechanism for the legs to adapt under real force, closer to
FALCON's split without taking on a second independent PPO agent/value
function.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from humanoid_carry_mjlab.rl.demo_policy import DemonstrationPolicy
from humanoid_carry_mjlab.rl.residual_actor import ACTION_DIM, ARM_SLICE, LEG_WAIST_SLICE


class RoleInvertedResidualActor(MLPModel):
    """Composes a FROZEN demo-checkpoint base (owns the MEAN action for
    ALL 29 dims -- weights never retrained regardless of mode) with a
    trainable residual delta, trained via pure RL reward. Default
    (``leg_waist_residual_scale=0.0``) scopes the residual to arms only,
    with legs/waist exploration std inherited from the base and
    gradient-frozen; setting ``leg_waist_residual_scale > 0`` extends the
    residual (and a fresh, trainable std) to legs/waist too, see the
    module docstring's 2026-07-20 FALCON-comparison note.
    ``self.mlp``/``self.obs_normalizer`` (built by the parent
    ``MLPModel`` constructor) are NOT the frozen base this time -- they
    exist only so the parent class's ``get_latent()``/`_get_latent_dim()`
    machinery is correctly sized for ``self.residual_mlp`` to consume;
    they're frozen and never called in ``forward()``. The actual frozen
    base is ``self.demo_base``, a separate ``DemonstrationPolicy``
    (ungrown, 104-dim, its own saved normalizer -- same verified,
    byte-identical slicing pipeline from earlier tonight).
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        residual_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        residual_scale: float = 0.5,
        residual_init_std: float = 0.25,
        leg_waist_std_clamp: float = 0.15,
        leg_waist_residual_scale: float = 0.0,
        leg_waist_residual_init_std: float = 0.10,
    ) -> None:
        if output_dim != ACTION_DIM:
            raise ValueError(
                f"RoleInvertedResidualActor assumes the {ACTION_DIM}-dim G1 action space, got output_dim={output_dim}."
            )
        # Env-var override (same convention as CARRY_ROLEINVERTED_BASE_CKPT
        # below) so the whole-body-residual extension is a runtime toggle,
        # not a source edit, between otherwise-identical runs.
        leg_waist_residual_scale = float(
            os.environ.get("CARRY_ROLEINVERTED_LEG_WAIST_SCALE", str(leg_waist_residual_scale))
        )
        leg_waist_residual_init_std = float(
            os.environ.get("CARRY_ROLEINVERTED_LEG_WAIST_INIT_STD", str(leg_waist_residual_init_std))
        )

        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        # Parent-built mlp/obs_normalizer are dead weight -- frozen so an
        # accidental gradient path never trains them, but never called.
        for p in self.mlp.parameters():
            p.requires_grad_(False)
        if hasattr(self.obs_normalizer, "parameters"):
            for p in self.obs_normalizer.parameters():
                p.requires_grad_(False)

        self.residual_scale = residual_scale
        self.leg_waist_residual_scale = leg_waist_residual_scale
        # Residual always sized to the FULL action space (not just
        # ARM_SLICE) so the leg/waist extension is a pure opt-in: with
        # leg_waist_residual_scale=0.0 (default), the leg/waist slice of
        # residual_delta is multiplied by exactly zero every step --
        # mathematically identical to never having those outputs at all,
        # not merely "small". Per-dim scale buffer (not a second Python
        # scalar branch in forward()) keeps the composition a single
        # elementwise multiply, and is a real (non-Parameter) buffer so it
        # moves with .to(device) but is never touched by the optimizer.
        self.register_buffer("_residual_scale_vec", torch.zeros(ACTION_DIM))
        self._residual_scale_vec[ARM_SLICE] = residual_scale
        self._residual_scale_vec[LEG_WAIST_SLICE] = leg_waist_residual_scale
        self.residual_mlp = MLP(self._get_latent_dim(), ACTION_DIM, residual_hidden_dims, activation)
        # Zero-init: residual_delta == 0 exactly at construction, composed
        # output equals the frozen base's own raw output. Verified
        # numerically, not assumed (Phase 1 hard gate, checklist #3).
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

        base_ckpt = os.environ.get("CARRY_ROLEINVERTED_BASE_CKPT")
        if not base_ckpt:
            raise ValueError("RoleInvertedResidualActor requires CARRY_ROLEINVERTED_BASE_CKPT")
        device = str(next(self.parameters()).device)
        self.demo_base = DemonstrationPolicy(base_ckpt, device=device)
        for p in self.demo_base.parameters():
            p.requires_grad_(False)
        self._backbone_frozen = True

        # Arm dims: reduced, trainable exploration init (matches Step 4's
        # own convention).
        #
        # Leg/waist dims, when leg_waist_residual_scale == 0.0 (default,
        # exact prior behavior): seeded from the frozen base's OWN saved
        # std_param (its own validated walking-exploration scale) and then
        # held frozen every step via freeze_leg_waist_std_grad() -- a
        # single nn.Parameter can't have per-slice requires_grad, and the
        # RL surrogate's log_prob spans all 29 dims, so leaving this
        # unenforced would let leg/waist noise drift under PPO despite the
        # base being meant to be fully frozen (checklist #13).
        #
        # Fix (2026-07-19, applied after being diagnosed but not fixed
        # during the original Phase 2 smoke test): the base's OWN saved
        # std was oversized (mean 0.419, up to 0.57-0.62) -- inherited
        # verbatim, this was the traced cause of a stability plateau
        # (episode length flat ~220-280/1000 for 500 iterations). Clamped
        # to leg_waist_std_clamp (default 0.15) before use, not just
        # inherited as-is.
        #
        # Leg/waist dims, when leg_waist_residual_scale > 0.0 (whole-body
        # residual extension, 2026-07-20): std_param gets its OWN fresh,
        # trainable init (leg_waist_residual_init_std, deliberately smaller
        # than the arm's) instead of the base's inherited value, and
        # freeze_leg_waist_std_grad() becomes a no-op -- the whole point of
        # this mode is to let legs/waist actually explore and adapt.
        self._leg_waist_trainable = leg_waist_residual_scale > 0.0
        if self.distribution is not None and hasattr(self.distribution, "std_param"):
            with torch.no_grad():
                self.distribution.std_param[ARM_SLICE] = residual_init_std
                if self._leg_waist_trainable:
                    self.distribution.std_param[LEG_WAIST_SLICE] = leg_waist_residual_init_std
                else:
                    base_sd = torch.load(base_ckpt, map_location=device, weights_only=False)
                    base_sd = base_sd.get("actor_state_dict", base_sd)
                    if "distribution.std_param" in base_sd:
                        leg_waist_std = base_sd["distribution.std_param"][LEG_WAIST_SLICE].to(device)
                        self.distribution.std_param[LEG_WAIST_SLICE] = leg_waist_std.clamp(max=leg_waist_std_clamp)

    def freeze_leg_waist_std_grad(self) -> None:
        """Call after ``loss.backward()``, before ``optimizer.step()`` --
        zeroes the leg/waist slice of ``distribution.std_param``'s
        gradient. See __init__ docstring for why this is needed (the RL
        surrogate's log_prob is not scoped to ARM_SLICE the way the BC
        loss was in the composite-loss design). No-op when
        leg_waist_residual_scale > 0 -- that mode's whole point is letting
        leg/waist std train."""
        if self._leg_waist_trainable:
            return
        dist = getattr(self, "distribution", None)
        if dist is not None and hasattr(dist, "std_param") and dist.std_param.grad is not None:
            dist.std_param.grad[LEG_WAIST_SLICE] = 0.0

    def update_normalization(self, obs: TensorDict) -> None:
        """No-op: ``self.obs_normalizer`` is dead weight (see __init__);
        ``demo_base``'s own normalizer is the frozen base's, never
        updated -- same convention as ResidualArmDeltaActor."""

    def _raw_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        residual_delta = self.residual_mlp(latent)

        actor_obs_raw = self._raw_actor_obs(obs)
        with torch.no_grad():
            base_action = self.demo_base.action(actor_obs_raw)

        # _residual_scale_vec zeros the LEG_WAIST_SLICE contribution when
        # leg_waist_residual_scale=0.0 (default) -- mathematically
        # identical to the old ARM_SLICE-only composition in that mode,
        # not just "small".
        combined = base_action + self._residual_scale_vec * residual_delta
        # Exposed for ForceEstimatorPPO's per-body-group magnitude/
        # saturation logging (2026-07-20, per explicit review) -- read in
        # process_env_step(), duck-typed there via hasattr since only this
        # actor class has a residual to report on.
        self._last_residual_delta = residual_delta.detach()
        self._last_combined_mean = combined.detach()
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(combined)
                return self.distribution.sample()
            return self.distribution.deterministic_output(combined)
        return combined
