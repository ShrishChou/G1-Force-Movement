"""Residual arm-delta actor.

A frozen backbone (legs/waist/arms mean, pretrained via a standard
``MLPModel`` checkpoint -- the DAgger-confirmed separate-trunk-estimator
lineage) plus a small, separately trainable residual network whose output
is added ONLY to the arm/wrist action dimensions. See PLAN.md's "Residual
arm-delta architecture" design doc (2026-07-17) for the full rationale,
composition math, and verification plan.

Structural guarantee (not a reward-shaping discouragement): because the
frozen backbone's leg/waist output never depends on any trainable
parameter, and a diagonal Gaussian's log-prob/entropy decomposes
additively per output dimension, no trainable parameter in this composed
model can ever receive gradient causally connected to leg/waist action
values -- the torso-rotation shortcut this project has fought all session
is structurally unavailable, by construction, the same way freezing the
force estimator made PPO/estimator gradient competition structurally
unavailable earlier. Step 4's FK arm-share check is the direct runtime
confirmation of this guarantee, not just the algebraic argument.

Loaded once per process from ``CARRY_RESIDUAL_BACKBONE_CKPT`` (a standard
plain-``MLPModel`` actor checkpoint's ``actor_state_dict``) -- same
lazy-load-via-env-var convention already used by
``mdp/frozen_estimator_observations.py`` for the frozen force estimator.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

# Confirmed live against the compiled G1 model's actual joint order
# (mjlab.entity.Entity(...).joint_names -- the natural kinematic order used
# by JointPositionActionCfg's action term, NOT the actuator-declaration
# order in g1_constants.py, which is a different, interleaved ordering):
#   idx  0- 5  left leg  (6)
#   idx  6-11  right leg (6)
#   idx 12-14  waist     (3)
#   idx 15-21  left arm  (7)
#   idx 22-28  right arm (7)
LEG_WAIST_SLICE = slice(0, 15)
ARM_SLICE = slice(15, 29)
LEFT_ARM_SLICE = slice(15, 22)
RIGHT_ARM_SLICE = slice(22, 29)
ACTION_DIM = 29

# Canonical per-joint names for LEG_WAIST_SLICE's 15 dims, same kinematic
# order as above -- was previously duplicated ad hoc in every diagnostic
# script this session (matched_diagnostic.py, stage3/stage4 scratchpad
# scripts); given one home here so new code (the lower-actor anchor's
# per-joint deviation logging, 2026-07-22) doesn't re-duplicate it again.
LEG_WAIST_JOINT_NAMES = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
]


class ResidualArmDeltaActor(MLPModel):
    """``MLPModel`` subclass composing a frozen backbone with a trainable
    arm/wrist-only residual delta.

    ``self.mlp``/``self.obs_normalizer`` (built by the parent ``MLPModel``
    constructor) serve directly as the frozen backbone -- no separate
    nested model needed, since a plain ``MLPModel``'s own submodule
    structure already IS the backbone architecture we want to freeze.
    ``self.residual_mlp`` is the new, small, trainable network.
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
    ) -> None:
        if output_dim != ACTION_DIM:
            raise ValueError(
                f"ResidualArmDeltaActor assumes the {ACTION_DIM}-dim G1 action space, got output_dim={output_dim}."
            )

        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        self.residual_scale = residual_scale
        n_arm = ARM_SLICE.stop - ARM_SLICE.start

        self.residual_mlp = MLP(self._get_latent_dim(), n_arm, residual_hidden_dims, activation)
        # Zero-init the residual's final layer so residual_delta == 0 exactly
        # at construction -- composed output equals the frozen backbone's own
        # output. Step 3's hard gate verifies this numerically before any
        # training touches these weights.
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

        # Reduced exploration noise, scoped to arm dims only. std_param is a
        # genuine per-dimension vector (shape (output_dim,)) despite the
        # "scalar" std_type name -- confirmed directly against
        # rsl_rl/modules/distribution.py's GaussianDistribution.__init__
        # rather than assumed. Legs/waist keep whatever this constructor's
        # own distribution_cfg init produced until load_backbone_from_checkpoint
        # overwrites them with the lineage's own converged values.
        if self.distribution is not None and hasattr(self.distribution, "std_param"):
            with torch.no_grad():
                self.distribution.std_param[ARM_SLICE] = residual_init_std

        self._backbone_frozen = False
        backbone_ckpt = os.environ.get("CARRY_RESIDUAL_BACKBONE_CKPT")
        if backbone_ckpt:
            device = str(next(self.parameters()).device)
            self.load_backbone_from_checkpoint(backbone_ckpt, device)
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        """Freeze every parameter belonging to the backbone (``self.mlp``,
        ``self.obs_normalizer``) -- everything except ``self.residual_mlp``.
        Deliberately does NOT freeze ``distribution.std_param`` (including
        its leg/waist slice): std only controls exploration noise magnitude,
        not the backbone's MEAN action (the thing that actually determines
        the torso-rotation-shortcut behavior this architecture exists to
        remove) -- leaving std fully trainable lets PPO's existing
        std-clamp/watchdog machinery manage it project-wide as it already
        does, without adding a second, narrower mechanism for a secondary
        concern. Call this once, right after ``load_backbone_from_checkpoint``.
        """
        for name, p in self.named_parameters():
            if not (name.startswith("residual_mlp.") or name.startswith("distribution.")):
                p.requires_grad_(False)
        self._backbone_frozen = True

    def load_backbone_from_checkpoint(self, ckpt_path: str, device: str) -> None:
        """Load a PLAIN (non-residual) ``MLPModel`` actor checkpoint's
        weights into this model's backbone submodules (``self.mlp``,
        ``self.obs_normalizer``). The checkpoint's own ``distribution.*``
        keys belong to a DIFFERENT (already-converged, single-mean-network)
        actor and are intentionally NOT loaded wholesale into this model's
        own distribution -- only the leg/waist slice of its std is carried
        over (see below); arms get the new, reduced init from ``__init__``.
        """
        loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
        src_sd = loaded["actor_state_dict"] if "actor_state_dict" in loaded else loaded
        backbone_sd = {k: v for k, v in src_sd.items() if k.startswith("mlp.") or k.startswith("obs_normalizer.")}
        missing, unexpected = self.load_state_dict(backbone_sd, strict=False)
        # residual_mlp.*/distribution.* are expected to show up as "missing"
        # here since backbone_sd never contains those keys -- only check
        # that nothing we DID intend to load (mlp./obs_normalizer.) silently
        # failed to match, and that nothing we passed was rejected outright.
        bad_missing = [m for m in missing if m.startswith("mlp.") or m.startswith("obs_normalizer.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                "Backbone checkpoint load mismatch -- do not proceed silently. "
                f"bad_missing={bad_missing} unexpected={unexpected}"
            )
        if (
            "distribution.std_param" in src_sd
            and self.distribution is not None
            and hasattr(self.distribution, "std_param")
        ):
            with torch.no_grad():
                self.distribution.std_param[LEG_WAIST_SLICE] = src_sd["distribution.std_param"][LEG_WAIST_SLICE].to(
                    device
                )

    def update_normalization(self, obs: TensorDict) -> None:
        """No-op: the frozen backbone's obs_normalizer stats must stay
        exactly as loaded (drifting them would change the frozen backbone's
        effective behavior, defeating the point of freezing it)."""

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        backbone_mean = self.mlp(latent)
        residual_delta = self.residual_mlp(latent)
        combined = backbone_mean.clone()
        combined[..., ARM_SLICE] = backbone_mean[..., ARM_SLICE] + self.residual_scale * residual_delta
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(combined)
                return self.distribution.sample()
            return self.distribution.deterministic_output(combined)
        return combined
