"""Local training entrypoint for humanoid bimanual loco-manipulation.

Examples::

    # Stage 1 smoke (4090-friendly)
    python train.py \\
        Humanoid-Bimanual-Reach-Flat-Unitree-G1 \\
        --env.scene.num-envs 512 --agent.max-iterations 500

    # Stage 1' torso-DR smoke (required before full 8-12k finetune)
    # Resume from validated bimanual-reach; watch Metrics/torso_disturbance/*
    # plus early movement in lin-vel / hand-track / mean reward (not flat).
    python train.py \\
        Humanoid-Bimanual-Reach-Flat-Unitree-G1 \\
        --env.scene.num-envs 1024 --agent.max-iterations 200 \\
        --agent.resume True \\
        --agent.load-run 2026-07-13_11-34-38_bimanual-reach-v2-valid \\
        --agent.load-checkpoint model_3999.pt \\
        --agent.seed 42 \\
        --agent.wandb-project humanoid-g1-carry \\
        --agent.run-name bimanual-reach-torso-dr-smoke

    # Stage 1' full (only if smoke shows a reachable reward signal)
    python train.py \\
        Humanoid-Bimanual-Reach-Flat-Unitree-G1 \\
        --env.scene.num-envs 1024 --agent.max-iterations 10000 \\
        --agent.resume True \\
        --agent.load-run 2026-07-13_11-34-38_bimanual-reach-v2-valid \\
        --agent.load-checkpoint model_3999.pt \\
        --agent.seed 42 \\
        --agent.wandb-project humanoid-g1-carry \\
        --agent.run-name bimanual-reach-torso-dr

    # Stage 2 smoke (H=1; stage the Stage-1' ckpt under humanoid_force_reactive/)
    CARRY_OBS_HISTORY=1 python train.py \\
        Humanoid-ForceReactive-Flat-Unitree-G1 \\
        --env.scene.num-envs 512 --agent.max-iterations 200 \\
        --agent.resume True \\
        --agent.load-run <stage1_prime_run> \\
        --agent.load-checkpoint model_XXXX.pt

    # Stage 2' full (fall-gated curriculum; START=0.0 like v6)
    CARRY_OBS_HISTORY=1 python train.py \\
        Humanoid-ForceReactive-Flat-Unitree-G1 \\
        --env.scene.num-envs 1024 --agent.max-iterations 25000 \\
        --agent.resume True \\
        --agent.load-run <stage1_prime_run> \\
        --agent.load-checkpoint model_XXXX.pt \\
        --agent.wandb-project humanoid-g1-carry \\
        --agent.run-name force-reactive-v7

    # Floor-probe retest (confirmatory -- after Stage 2'): force sustained retreat
    # toward ~0.6-0.7 and check whether vel tracking recovers. Pass = Stage-1'
    # disturbance margin was the missing ingredient.
    CARRY_OBS_HISTORY=1 \\
    CARRY_FORCE_CURRICULUM_START=1.0 \\
    CARRY_FORCE_CURRICULUM_MIN=0.40 \\
    CARRY_CURRICULUM_RETREAT_VEL_XY=1.0 \\
    CARRY_CURRICULUM_ADVANCE_VEL_XY=0.8 \\
    python train.py \\
        Humanoid-ForceReactive-Flat-Unitree-G1 \\
        --env.scene.num-envs 1024 --agent.max-iterations 8000 \\
        --agent.resume True \\
        --agent.load-run <stage2_prime_run> \\
        --agent.load-checkpoint model_XXXX.pt \\
        --agent.wandb-project humanoid-g1-carry \\
        --agent.run-name force-reactive-floor-probe-v2

Stage 1' success gate (must pass before Stage 2 transfer)
---------------------------------------------------------
Evaluate under **full** torso-DR scale (schedule_scale → 1), not mid-ramp:

* Stable gait: lin-vel / episode length **near** the pre-DR v2-valid baseline
  (not merely "not dead"); falls bounded.
* Hand tracking rewards hold under the same disturbance.
* Record how hard the pass was (margin vs v2-valid) -- if gate1 looked easy and
  Stage 2' floor-probe still fails, harden Stage 1' DR before blaming H=1.

Stage 1' torso DR (privileged physics only)
-------------------------------------------
Sustained torso/pelvis wrench + stronger impulsive ``push_robot`` / wider
``base_com``. **Not** in actor/critic obs (keeps 104-d Stage-1→2 prefix load).
``Fz`` is downward-only by design (carry/payload margin). Disabled in Stage 2
(hand forcefield owns sustained load). Kill-switch: ``CARRY_TORSO_DR=0``.

Metrics: ``Metrics/torso_disturbance/{force_mag,torque_mag,schedule_scale}``.

Env knobs (Stage 1' torso DR)
-----------------------------
* ``CARRY_TORSO_DR`` -- ``1`` on (default) / ``0`` off
* ``CARRY_TORSO_DR_START`` -- initial intensity (default 0.3)
* ``CARRY_TORSO_DR_STEPS`` -- env steps to reach full intensity (default 300000)
* ``CARRY_TORSO_FORCE_XY`` -- |Fx|,|Fy| half-range N (default 15)
* ``CARRY_TORSO_FORCE_Z_MIN`` / ``MAX`` -- downward Fz range (default -40 / -5)
* ``CARRY_TORSO_TORQUE_XY`` / ``Z`` -- torque half-ranges N.m (default 8 / 5)
* ``CARRY_VEL_CURRICULUM_STEP`` -- env-step threshold where g1_base's
  command-vel curriculum widens to the harder speed range (default 120000 ==
  iteration 5000). ``common_step_counter`` resets on every process launch, so
  this refires at the same iteration on every resume -- it can land mid-run on
  a short floor-probe/diagnostic and confound force-curriculum gating with an
  unrelated harder-velocity jump. Set to something beyond the run's
  ``max-iterations`` to pin the easy stage for a clean comparison.

Stage 2 checkpoint notes
------------------------
``--agent.resume`` looks for checkpoints under
``logs/rsl_rl/humanoid_force_reactive/<load-run>/``, not
``humanoid_bimanual_reach/``. Stage the Stage-1 ``model_*.pt`` with a real
directory + file symlink (directory symlinks are rejected by mjlab).

Actor grows from Stage-1 104-d → 112-d (H=1) by appending force/stiffness
commands. Use ``CARRY_OBS_HISTORY=1`` (default) so the partial load prefix
copy is correct. Raising history to 8+ later requires a second finetune --
term-major history stacking does not line up with a Stage-1 first layer.

Estimator W&B metrics (Stage 2)
-------------------------------
* ``Loss/estimator`` -- auxiliary MSE during PPO updates
* ``Loss/estimator_loss_ratio`` -- estimator / max(surrogate, 1e-3), capped at 100
* ``Loss/estimator_mse_coupled`` -- rollout MSE on both-hands-loaded envs
* ``Loss/estimator_mse_single_hand`` -- mean over synthetic single-hand eval envs
* ``Loss/estimator_mse_single_left`` / ``single_right`` -- per-hand baselines
* ``Loss/estimator_mse_*_count`` -- sample counts (sparse during force zero-gap)
* ``Metrics/hand_disturbance/frac_carry|push|coupled_load`` -- regime mix
* ``Metrics/hand_disturbance/force_*_mag`` -- applied wrench magnitudes
* ``Metrics/hand_wrench/error_force_*`` -- ||F_cmd - F_ext|| alignment

Env knobs (Stage 2)
-------------------
* ``CARRY_OBS_HISTORY`` -- proprio history length (default 1; later 8-32)
* ``CARRY_ESTIMATOR_LOSS_COEF`` -- auxiliary MSE scale (default 1.0)
* ``CARRY_BOX_MASS_MIN`` / ``MAX`` -- carry payload mass (default 2-8 kg)
* ``CARRY_REGIME_PROB`` -- carry vs push (default 0.7 carry)
* ``CARRY_PUSH_RESISTANCE`` -- push force scale vs v_x (default 30)
* ``CARRY_SPRING_FIELD_PROB`` -- PD spring disturbance fraction (default 0.15)
* ``CARRY_COUPLING_NOISE_SCALE`` -- per-hand noise on shared wrench (default 0.05)
* ``CARRY_SINGLE_HAND_EVAL_FRACTION`` -- one-hand-only estimator eval (default 0.1)
* ``CARRY_SINGLE_HAND_DISTURBANCE`` -- ``off`` / ``left`` / ``right``
* ``CARRY_FORCE_CURRICULUM_START`` -- initial disturbance intensity (default 0.0)
* ``CARRY_FORCE_CURRICULUM_MIN`` -- retreat floor (default 0.0; set below START
  when resuming at high scale so the gate can step down)
* ``CARRY_FORCE_CURRICULUM_MODE`` -- ``falls`` (default, competence-gated) or
  ``steps`` (legacy linear schedule)
* ``CARRY_FORCE_CURRICULUM_STEPS`` -- only when mode=``steps``: env.step() calls
  to reach full intensity (default 600000)
* ``CARRY_CURRICULUM_ADVANCE_FALL`` / ``RETREAT_FALL`` -- fall-rate EMA thresholds
  to raise / lower curriculum (defaults 0.10 / 0.25)
* ``CARRY_CURRICULUM_SCALE_STEP`` -- curriculum delta per gate update (default 0.025)
* ``CARRY_CURRICULUM_DWELL_STEPS`` -- min env steps between scale changes (default 7200)
* ``CARRY_CURRICULUM_BURNIN_STEPS`` -- after start/resume, freeze scale while
  fall-EMA warms up (default 7200 ≈ 300 iters)
* ``CARRY_CURRICULUM_RETREAT_VEL_XY`` / ``ADVANCE_VEL_XY`` -- optional secondary
  gates on planar vel tracking error EMA (0 = off; floor-probe uses ~1.0 / 0.8)
* ``CARRY_MAX_FORCE_N`` -- hard per-hand force cap (default 25)
* ``CARRY_CURRICULUM_USE_DETERMINISTIC_EVAL`` -- gate curriculum advancement
  on a periodic deterministic-policy eval instead of the raw stochastic-
  rollout fall-rate EMA (default off). See PLAN_LOG.md 2026-07-20 for why:
  the raw EMA can stay elevated for reasons unrelated to real policy
  competence. Only takes effect together with
  ``CARRY_CURRICULUM_EVAL_INTERVAL_ITERS`` > 0.
* ``CARRY_CURRICULUM_EVAL_INTERVAL_ITERS`` -- run a deterministic eval every
  N PPO iterations (default 0 = disabled). Feeds
  ``Metrics/hand_disturbance/deterministic_fall_rate_ema``, used by the gate
  only when ``CARRY_CURRICULUM_USE_DETERMINISTIC_EVAL=1``.
* ``CARRY_CURRICULUM_EVAL_STEPS`` -- env steps per deterministic eval
  (default 200)
* ``CARRY_BOX_HAND_SEPARATION`` -- soft spacing target (default 0.30 m)
* ``CARRY_STIFFNESS_MIN`` / ``MAX`` -- K_cmd log-uniform range (default 150-700)

Mid-curriculum checkpoints (``curriculum_scale`` ≪ 1) are useful for play /
vis and debugging under light load -- treat them as **interim**, not deploy
targets for full 2-8 kg payload.

Deferred (after Stage 1' / 2' stable)
-------------------------------------
Asymmetric L/R carry split + yaw-coupled push sampling; bimanual estimator
cross-talk validation; H=8/32 if floor-probe still fails after a hard gate1.
"""

import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
