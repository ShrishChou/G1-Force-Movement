"""RL runner configs for humanoid_carry_mjlab tasks."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg


def _default_estimator_cfg() -> dict[str, Any]:
    return {
        "hidden_dims": (256, 128),
        "activation": "elu",
        "state_normalization": True,
        "learning_rate": 1e-3,
        # MSE is in Newtons² (~O(100–1000)); keep small so it cannot dominate PPO.
        "loss_coef": float(os.environ.get("CARRY_ESTIMATOR_LOSS_COEF", "0.01")),
    }


@dataclass
class ForceEstimatorPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "humanoid_carry_mjlab.rl.force_estimator_ppo:ForceEstimatorPPO"
    estimator_cfg: dict[str, Any] = field(default_factory=_default_estimator_cfg)


@dataclass
class ForceReactiveRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "humanoid_carry_mjlab.rl.runner:ForceReactiveOnPolicyRunner"
    algorithm: ForceEstimatorPpoAlgorithmCfg = field(default_factory=ForceEstimatorPpoAlgorithmCfg)
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "actor": ("actor",),
            "critic": ("critic",),
            "estimator_state": ("actor",),
            "estimator_target": ("estimator",),
        }
    )


def humanoid_carry_stand_ppo_runner_cfg():
    return dataclasses.replace(
        unitree_g1_ppo_runner_cfg(),
        experiment_name="humanoid_carry_stand",
        max_iterations=10_000,
    )


def humanoid_bimanual_reach_ppo_runner_cfg():
    """Stage 1 — fine-tune from locomotion Stage-0 checkpoint."""
    return dataclasses.replace(
        unitree_g1_ppo_runner_cfg(),
        experiment_name="humanoid_bimanual_reach",
        max_iterations=15_000,
        save_interval=50,
    )


def humanoid_force_reactive_ppo_runner_cfg() -> ForceReactiveRunnerCfg:
    """Stage 2 — fine-tune from Stage-1 with force estimator head."""
    base = unitree_g1_ppo_runner_cfg()
    # Hard std clamp is the structural fix for clipped-action entropy runaway:
    # env clips actions after sampling, so unconstrained log_std gets a free
    # entropy bonus with no opposing gradient. rsl_rl clamps at update(); we
    # also clamp Parameter data after each optimizer step (see PPO subclass).
    # Tight ceiling matching Stage-1 / init_std. Wider max just let entropy pin
    # every dim against the clip under clip_actions=1.0 (v3 mean std→0.94).
    std_min = float(os.environ.get("CARRY_ACTION_STD_MIN", "0.1"))
    std_max = float(os.environ.get("CARRY_ACTION_STD_MAX", "0.6"))
    actor_class_name = base.actor.class_name
    if os.environ.get("CARRY_ROLE_INVERTED", "0") == "1":
        # Role-inverted runbook (2026-07-19): frozen base = the
        # force-blind Stage-1 demo checkpoint (CARRY_ROLEINVERTED_BASE_CKPT),
        # trainable residual = arm-only, trained via pure RL reward (no
        # BC loss) -- see role_inverted_actor.py. Takes precedence over
        # CARRY_RESIDUAL_ARCHITECTURE below (mutually exclusive designs).
        actor_class_name = "humanoid_carry_mjlab.rl.role_inverted_actor:RoleInvertedResidualActor"
    elif os.environ.get("CARRY_RESIDUAL_ARCHITECTURE", "0") == "1":
        # Step 4 (residual arm-delta architecture, 2026-07-18): frozen
        # backbone (loaded from CARRY_RESIDUAL_BACKBONE_CKPT) + small
        # trainable residual added only to arm/wrist action dims -- see
        # PLAN.md's design doc and src/humanoid_carry_mjlab/rl/residual_actor.py.
        actor_class_name = "humanoid_carry_mjlab.rl.residual_actor:ResidualArmDeltaActor"
    actor = dataclasses.replace(
        base.actor,
        class_name=actor_class_name,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
            "std_type": "scalar",
            "std_range": (std_min, std_max),
        },
    )
    algorithm_class_name = "humanoid_carry_mjlab.rl.force_estimator_ppo:ForceEstimatorPPO"
    if os.environ.get("CARRY_BC_RESIDUAL", "0") == "1":
        # IL+RL runbook (2026-07-18): BC loss against a frozen demo policy,
        # scoped to the residual's own action dims -- see
        # src/humanoid_carry_mjlab/rl/bc_residual_ppo.py.
        algorithm_class_name = "humanoid_carry_mjlab.rl.bc_residual_ppo:BCResidualPPO"
    algorithm = ForceEstimatorPpoAlgorithmCfg(
        class_name=algorithm_class_name,
        num_learning_epochs=base.algorithm.num_learning_epochs,
        num_mini_batches=base.algorithm.num_mini_batches,
        learning_rate=float(os.environ.get("CARRY_LR", "3e-4")),
        # CARRY_LR_SCHEDULE=adaptive (EXPERIMENT_LOG §8.3): the fixed-LR recipe lets the per-update KL creep up at
        # std ~0.15 until the policy collapses (uncapped run: KL 0.1 -> 78 by 15k it; s2w seed 2 collapsed at 1k)
        schedule=os.environ.get("CARRY_LR_SCHEDULE", "fixed"),
        gamma=base.algorithm.gamma,
        lam=base.algorithm.lam,
        # Zero entropy: under action clipping the entropy bonus free-lunches
        # std growth (~10× surrogate in v3). Clamp alone only caps the crash.
        entropy_coef=float(os.environ.get("CARRY_ENTROPY_COEF", "0.0")),
        desired_kl=float(os.environ.get("CARRY_DESIRED_KL", str(base.algorithm.desired_kl))),
        max_grad_norm=1.0,  # confirmed set; blocks explosion through grads
        value_loss_coef=base.algorithm.value_loss_coef,
        use_clipped_value_loss=True,
        clip_param=base.algorithm.clip_param,
        normalize_advantage_per_mini_batch=base.algorithm.normalize_advantage_per_mini_batch,
        optimizer=base.algorithm.optimizer,
        share_cnn_encoders=base.algorithm.share_cnn_encoders,
    )
    return ForceReactiveRunnerCfg(
        actor=actor,
        critic=base.critic,
        algorithm=algorithm,
        experiment_name="humanoid_force_reactive",
        # Long runway so fall-gated curriculum can reach full scale *and*
        # still train at difficulty=1 for a meaningful stretch.
        max_iterations=25_000,
        save_interval=50,
        num_steps_per_env=base.num_steps_per_env,
        seed=base.seed,
        # Hard action clip in the vecenv wrapper — without this, growing Gaussian
        # std produces enormous actions → action_rate penalty / physics NaNs.
        # CARRY_ARM_ACTION_CLIP=k (EXPERIMENT_LOG §15): arm joints may use +-k (palm_wrench clamps every other joint
        # back to +-1). At 1.0 each arm joint reaches only +-0.44 rad from default: no palm-up / -down / -forward grip.
        clip_actions=max(1.0, float(os.environ.get("CARRY_ARM_ACTION_CLIP", "1.0"))),
    )


def humanoid_arms_isolation_ppo_runner_cfg() -> ForceReactiveRunnerCfg:
    """Runbook (2026-07-19) Step 1 — torso+arms isolation test, legs fixed.

    Same monolithic actor/estimator/algorithm setup as
    ``humanoid_force_reactive_ppo_runner_cfg`` (deliberately -- this is a
    scoping test on the action-space/embodiment surface, not a new
    architecture), just a distinct ``experiment_name`` so checkpoints
    don't land in the same directory as the whole-body Stage-2 runs, and a
    smaller default ``max_iterations`` matching the intent that this test
    should be fast and cheap (no locomotion skill needs to be learned).
    """
    base = humanoid_force_reactive_ppo_runner_cfg()
    return dataclasses.replace(
        base,
        experiment_name="humanoid_arms_isolation",
        max_iterations=5_000,
    )


def humanoid_arms_isolation_leg_reflex_ppo_runner_cfg() -> ForceReactiveRunnerCfg:
    """Leg-reflex redesign (2026-07-19): same setup as
    ``humanoid_arms_isolation_ppo_runner_cfg``, distinct ``experiment_name``
    so checkpoints don't collide with the original (fully-rigid-legs,
    already-concluded) isolation test."""
    base = humanoid_force_reactive_ppo_runner_cfg()
    return dataclasses.replace(
        base,
        experiment_name="humanoid_arms_isolation_leg_reflex",
        max_iterations=5_000,
    )
