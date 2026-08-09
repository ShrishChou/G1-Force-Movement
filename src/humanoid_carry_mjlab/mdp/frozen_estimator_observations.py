"""Frozen, offline-pretrained force estimator wired in as a fixed actor input.

10-hour batch plan (2026-07-17): offline supervised pretraining produced
real disentanglement signal that never appeared under joint PPO training
(see PLAN_LOG.md). Strategic pivot: pretrain offline, freeze, feed the
estimator's own prediction into the actor's observation as a fixed feature,
train only the policy/critic with PPO.

Loaded once per process from ``CARRY_FROZEN_ESTIMATOR_CKPT`` (a checkpoint
produced by the offline training pipeline, holding an ``estimator_state_dict``
in the architecture's own format, plus an ``architecture`` tag selecting
which estimator class to instantiate -- defaults to the original
``ForceEstimator`` for older checkpoints saved before this tag existed).
Each DAgger round re-launches the training process against an updated
checkpoint path rather than hot-swapping weights mid-process -- consistent
with how every other resume in this project already works.
"""

from __future__ import annotations

import os

import torch

from humanoid_carry_mjlab.rl.force_estimator import (
    ForceEstimator,
    SeparateTrunkForceEstimator,
    SharedTrunkRegularizedForceEstimator,
)

_ESTIMATOR_ARCHITECTURES = {
    "separate_trunk": SeparateTrunkForceEstimator,
    "shared_trunk_regularized": SharedTrunkRegularizedForceEstimator,
}

_CACHE: dict[str, ForceEstimator | SeparateTrunkForceEstimator] = {}


def _get_frozen_estimator(device: str) -> ForceEstimator | SeparateTrunkForceEstimator | None:
    ckpt_path = os.environ.get("CARRY_FROZEN_ESTIMATOR_CKPT")
    if not ckpt_path:
        return None
    key = f"{ckpt_path}:{device}"
    if key in _CACHE:
        return _CACHE[key]

    loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_states = int(loaded["num_states"])
    obs_groups = {"estimator_state": ["actor"], "estimator_target": ["estimator"]}
    estimator_cls = _ESTIMATOR_ARCHITECTURES.get(loaded.get("architecture"), ForceEstimator)
    estimator = estimator_cls(num_states=num_states, obs_groups=obs_groups, device=device)
    estimator.load_state_dict(loaded["estimator_state_dict"])
    estimator.eval()
    for p in estimator.parameters():
        p.requires_grad_(False)
    _CACHE[key] = estimator
    print(
        f"[INFO] Loaded frozen offline-pretrained force estimator from {ckpt_path} "
        f"(num_states={num_states}, history={loaded.get('history', '?')})."
    )
    return estimator


def hand_force_estimate(env) -> torch.Tensor:
    """Frozen estimator's live force prediction, fed to the actor as a fixed
    input. Reads its own input via the ``actor_base`` group -- a genuinely
    separate ObservationManager group holding a copy of the actor's
    pre-existing terms (see ``_add_frozen_estimator_observation`` in
    ``env_cfg_stage2.py``), NOT the ``actor`` group itself. mjlab's
    ``compute_group`` re-iterates every term in the named group with no
    cache short-circuit, so calling ``compute_group("actor")`` from a term
    that is part of the actor group would recurse infinitely -- confirmed by
    reading the ObservationManager source directly, not assumed.
    """
    estimator = _get_frozen_estimator(str(env.device))
    if estimator is None:
        raise RuntimeError("hand_force_estimate observation term requires CARRY_FROZEN_ESTIMATOR_CKPT to be set.")
    # ObservationManager._prepare_terms() calls every term's function once,
    # up front, purely to discover output shape -- at that point
    # env.observation_manager itself doesn't exist yet (still mid-
    # construction), only the returned tensor's .shape is used, the value
    # is discarded. Return a correctly-shaped dummy for that one call.
    obs_manager = getattr(env, "observation_manager", None)
    if obs_manager is None:
        return torch.zeros(env.num_envs, estimator.num_outputs, device=env.device)
    state = obs_manager.compute_group("actor_base")
    with torch.no_grad():
        prediction = estimator.predict_from_actor_obs(state)
    # Diagnostic-only ablation (2026-07-20, role-inversion Phase 3
    # force-utilization check): zeroes this channel at inference time so a
    # policy's behavior can be compared with vs. without real force
    # information, to check whether it's actually using this input rather
    # than ignoring it. No effect unless explicitly set; never touches
    # training (estimator training reads its own target via the separate
    # "estimator" observation group, not this actor-facing term).
    if os.environ.get("CARRY_FORCE_ESTIMATE_ABLATE", "0") == "1":
        return torch.zeros_like(prediction)
    return prediction
