"""Dual-agent (FALCON-style) training entrypoint -- staged schedule per
DUAL_AGENT_DESIGN.md section 8:

    1. BC warm-start both actors (zero force).
    2. Jointly fine-tune (independent PPO, synchronized rollout) at
       zero/very-low force until task metrics recover to near
       warm-start quality.
    3. Introduce the torque-aware force curriculum.
    4. Gradually relax any behavior-preservation constraint from step 2.

Not wired into mjlab's tyro CLI task registry (that would need a new
gym-registered task id, agent-cfg dataclass, and CLI plumbing for the
dual-agent train_cfg's lower/upper sub-config shape -- out of scope for
getting the first real training run started); constructs the env and
MultiAgentOnPolicyRunner directly, the same way every hard-gate script
this session already did, but as a permanent, resumable, W&B-logged
script rather than a throwaway scratchpad diagnostic.

Usage (zero-force smoke test, stage 1+2 only, per task #83)::

    python train_dual_agent.py \\
        --num-envs 1024 --bc-warmstart-steps 6000 --max-iterations 300 \\
        --run-name dualagent-zeroforce-smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from datetime import datetime
from pathlib import Path

import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
import torch
from humanoid_carry_mjlab.env_cfg_stage2 import (
    _add_dual_agent_observations,
    _add_dual_agent_rewards,
    unitree_g1_force_reactive_flat_env_cfg,
)
from humanoid_carry_mjlab.rl.multi_agent_runner import MultiAgentOnPolicyRunner
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

DEMO_CKPT_DEFAULT = (
    "logs/rsl_rl/humanoid_bimanual_reach/"
    "2026-07-13_11-34-38_bimanual-reach-v2-valid/model_3999.pt"
)
HISTORY_LENGTH = 5


def _agent_cfg_dict(
    base,
    init_std: float,
    std_min: float,
    std_max: float,
    actor_learning_rate: float,
    critic_learning_rate: float,
    weight_decay: float,
    entropy_coef: float,
    num_learning_epochs: int,
    num_mini_batches: int,
    anchor_coef: float = 0.0,
) -> dict:
    actor = dataclasses.replace(
        base.actor,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": init_std,
            "std_type": "scalar",
            # Explicit std_range, not rsl_rl's own (1e-6, 1e6) default --
            # this project's established structural fix for clipped-action
            # entropy runaway (rl_cfg.py's own comment: "env clips actions
            # after sampling, so unconstrained log_std gets a free entropy
            # bonus with no opposing gradient"). Caught missing here after
            # the first real zero-force smoke test showed action std
            # climbing steadily (0.06->0.14 over 300 iterations) with
            # entropy_coef left at rsl_rl's non-zero default (0.005) --
            # the exact combination this project already diagnosed as
            # unstable over a longer run (the single-agent Stage-2 path
            # zeros entropy_coef and sets std_range for exactly this
            # reason; the dual-agent path had inherited neither).
            "std_range": (std_min, std_max),
        },
    )
    algorithm = dataclasses.replace(
        base.algorithm,
        # DualAgentPPO: plain PPO + always-on KL/gradient-norm logging
        # (rl/dual_agent_ppo.py) -- neither is available from plain PPO
        # (KL only computed under schedule=="adaptive"; no grad-norm
        # logging at all), and needed for a real optimization-stability
        # check (2026-07-21 offline-evaluation review).
        class_name="humanoid_carry_mjlab.rl.dual_agent_ppo:DualAgentPPO",
        entropy_coef=entropy_coef,
        num_learning_epochs=num_learning_epochs,
        num_mini_batches=num_mini_batches,
    )
    algorithm_dict = dataclasses.asdict(algorithm)
    # DualAgentPPO's __init__ (FALCON port #5) takes actor_learning_rate/
    # critic_learning_rate/weight_decay instead of base.algorithm's single
    # learning_rate field -- drop the now-unused field rather than pass it
    # through as an unexpected kwarg.
    algorithm_dict.pop("learning_rate", None)
    algorithm_dict["actor_learning_rate"] = actor_learning_rate
    algorithm_dict["critic_learning_rate"] = critic_learning_rate
    algorithm_dict["weight_decay"] = weight_decay
    # Lower-only behavior-preservation anchor (2026-07-22, Phase 4) -- a
    # plain float, off by default (0.0). The frozen anchor MODEL itself
    # (not serializable here) is threaded through separately via
    # MultiAgentOnPolicyRunner's `lower_anchor_ckpt` train_cfg key.
    algorithm_dict["anchor_coef"] = anchor_coef
    return {
        "actor": dataclasses.asdict(actor),
        "critic": dataclasses.asdict(base.critic),
        "algorithm": algorithm_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--num-steps-per-env", type=int, default=24)
    parser.add_argument("--bc-warmstart-steps", type=int, default=6000)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--save-interval", type=int, default=50)
    # Separate actor/critic optimizers and LRs (FALCON port #5,
    # FALCON_PORT_ANALYSIS.md) -- FALCON's own ppo_decoupled_wbc_ma.yaml:
    # actor_learning_rate=1e-4, critic_learning_rate=1e-4 (both lower than
    # this project's own prior single shared 3e-4).
    parser.add_argument("--actor-learning-rate", type=float, default=1e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=1e-4)
    # weight_decay deliberately NOT ported at FALCON's own 1e-2 (2026-07-21
    # zero-force smoke test, task #93 investigation): with weight_decay=1e-2
    # and entropy_coef=0.0 (this project's established default), stochastic
    # fall_rate_ema under ZERO FORCE climbed from ~0.84 to ~0.97 over 300
    # iterations and episode length collapsed (384->293) -- a severe
    # regression the original pre-FALCON-port zero-force smoke test never
    # showed. A matched re-run with weight_decay=0.0 (otherwise identical)
    # instead IMPROVED steadily (fall_rate_ema 0.80->0.14, episode length
    # 440->934). FALCON tunes weight_decay=1e-2 for an actor trained fully
    # from scratch; this project's actor is BC-warmstarted first, and
    # broad L2 decay on every parameter (including the carefully
    # BC-fitted output layer) actively erodes that warm-started behavior
    # over the run. Confirmed via noweightdecay_diag.log; do not re-enable
    # without re-validating against this same zero-force regression.
    parser.add_argument("--weight-decay", type=float, default=0.0)
    # Per-agent init_noise_std (FALCON port #4, FALCON_PORT_ANALYSIS.md):
    # FALCON uses 0.8 for the lower-body (stability) agent and 0.6 for the
    # upper-body (EE tracking) agent -- lower gets more initial exploration
    # noise since it has to discover recovery behavior, upper starts closer
    # to the BC-warm-started tracking policy it shouldn't stray far from.
    # std_max defaults are likewise split: lower's ceiling is raised to 1.0
    # so its 0.8 init has real headroom in both directions (matching this
    # project's own std-discontinuity finding -- init above std_max would
    # otherwise get silently clamped down to std_max on iteration zero's
    # post-update clamp, defeating the point of porting FALCON's value at
    # all). Upper's ceiling stays at this project's own established 0.6
    # (the single-agent Stage-2 fix for clipped-action entropy runaway),
    # unchanged -- entropy_coef itself is NOT touched here (see #93).
    parser.add_argument("--init-std-lower", type=float, default=0.8)
    parser.add_argument("--init-std-upper", type=float, default=0.6)
    parser.add_argument("--std-min", type=float, default=0.1)
    parser.add_argument("--std-max-lower", type=float, default=1.0)
    parser.add_argument("--std-max-upper", type=float, default=0.6)
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.0,
        help="0.0 matches the single-agent Stage-2 fix for clipped-action entropy runaway.",
    )
    parser.add_argument("--demo-ckpt", type=str, default=DEMO_CKPT_DEFAULT)
    parser.add_argument("--run-name", type=str, default="dualagent-zeroforce-smoke")
    parser.add_argument("--experiment-name", type=str, default="humanoid_dual_agent")
    parser.add_argument("--wandb-project", type=str, default="humanoid-g1-carry")
    # Absolute, not "logs/rsl_rl" resolved against cwd -- matches where every
    # other run's checkpoints in this project already live (confirmed via
    # `find / -iname model_3999.pt`), regardless of which directory this
    # script happens to be invoked from.
    parser.add_argument("--log-root", type=str, default="logs/rsl_rl")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--curriculum-scale",
        type=float,
        default=0.0,
        help="Force curriculum scale, PINNED (curriculum_gate_mode=fixed). 0.0 = zero-force smoke test (stage 1+2).",
    )
    parser.add_argument(
        "--curriculum-gate-mode",
        type=str,
        default="fixed",
        help="'fixed' pins curriculum_scale; 'falls' enables real fall-gated advancement (only meaningful together with --curriculum-use-deterministic-eval).",
    )
    parser.add_argument(
        "--curriculum-use-deterministic-eval",
        action="store_true",
        help="Gate curriculum advancement on a periodic deterministic-policy eval (rl/multi_agent_runner.py's "
        "_run_deterministic_curriculum_eval) instead of the raw stochastic-rollout fall_rate_ema. Requires "
        "--curriculum-eval-interval-iters > 0 to actually produce a non-stale signal.",
    )
    parser.add_argument(
        "--curriculum-eval-interval-iters",
        type=int,
        default=0,
        help="Run a deterministic curriculum eval every N iterations (0 = disabled).",
    )
    parser.add_argument(
        "--curriculum-eval-steps", type=int, default=200, help="Steps per deterministic curriculum eval."
    )
    # Multi-metric advancement gate (design doc section 11, task #84) --
    # cfg fields already existed and default to 0.0 (disabled, fall-rate-only
    # gating) but had no CLI plumbing until Stage 4 (2026-07-22 overnight
    # plan) needed to actually turn them on: the whole point of this gate is
    # to catch a Case-4-style silent hand/velocity-tracking regression while
    # fall rate alone looks fine, which is exactly the situation found in
    # Stage 3 (see PLAN_LOG.md) -- leaving these at 0.0 for the first real
    # moving-curriculum run would let the same failure mode recur unchecked.
    parser.add_argument(
        "--curriculum-advance-vel-xy-error",
        type=float,
        default=0.0,
        help="Secondary advance gate: vel_xy_err_ema must be below this (0.0 = disabled).",
    )
    parser.add_argument(
        "--curriculum-retreat-vel-xy-error",
        type=float,
        default=0.0,
        help="Secondary retreat gate: vel_xy_err_ema above this forces retreat (0.0 = disabled).",
    )
    parser.add_argument(
        "--curriculum-advance-hand-error",
        type=float,
        default=0.0,
        help="Secondary advance gate: hand_err_ema must be below this (0.0 = disabled).",
    )
    parser.add_argument(
        "--curriculum-retreat-hand-error",
        type=float,
        default=0.0,
        help="Secondary retreat gate: hand_err_ema above this forces retreat (0.0 = disabled).",
    )
    # Deterministic multi-metric gate (2026-07-22, Stage 4 spike
    # investigation) -- replaces the stochastic vel_xy/hand EMA gates
    # above (found to overstate real degradation 5-8x) with 6 SEPARATELY
    # checked deterministic metrics, decided once per periodic eval event
    # rather than every env-step. Off by default; the flags above remain
    # available for the old EMA-based gate and continue to be logged as
    # health/debug signals regardless of this flag.
    parser.add_argument(
        "--curriculum-deterministic-multi-metric",
        action="store_true",
        help="Gate curriculum advance/retreat on 6 SEPARATE deterministic-eval metrics (fall rate, vx, vy, yaw, "
        "left hand, right hand) instead of the stochastic-rollout EMAs. Requires --curriculum-eval-interval-iters "
        "> 0. Each metric needs its own --curriculum-advance-*/--curriculum-retreat-* threshold below to be a "
        "real constraint (0.0 = that metric's check is disabled).",
    )
    parser.add_argument(
        "--curriculum-deterministic-consecutive-evals",
        type=int,
        default=2,
        help="Consecutive periodic eval EVENTS a metric must pass/fail before the multi-metric gate acts.",
    )
    parser.add_argument("--curriculum-advance-vx-error", type=float, default=0.0)
    parser.add_argument("--curriculum-retreat-vx-error", type=float, default=0.0)
    parser.add_argument("--curriculum-advance-vy-error", type=float, default=0.0)
    parser.add_argument("--curriculum-retreat-vy-error", type=float, default=0.0)
    parser.add_argument("--curriculum-advance-yaw-error", type=float, default=0.0)
    parser.add_argument("--curriculum-retreat-yaw-error", type=float, default=0.0)
    parser.add_argument("--curriculum-advance-hand-left-error", type=float, default=0.0)
    parser.add_argument("--curriculum-retreat-hand-left-error", type=float, default=0.0)
    parser.add_argument("--curriculum-advance-hand-right-error", type=float, default=0.0)
    parser.add_argument("--curriculum-retreat-hand-right-error", type=float, default=0.0)
    parser.add_argument(
        "--hand-tracking-torso-relative",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute hand-tracking error (actor observation, reward, and deterministic curriculum metric alike) "
        "relative to torso_link instead of the pelvis/root -- the 2026-07-22 frame-consistency fix (see "
        "PLAN_LOG.md). Defaults True: this is the validated fix, not a speculative lever. Pass "
        "--no-hand-tracking-torso-relative only for an explicit A/B comparison against the old pelvis-relative "
        "behavior.",
    )
    parser.add_argument(
        "--skip-warmstart",
        action="store_true",
        help="Skip BC warm-start (e.g. when resuming from a checkpoint that already has it).",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Load both agents' state from this checkpoint after construction (before any warm-start/training). Implies --skip-warmstart unless overridden.",
    )
    parser.add_argument(
        "--resume-curriculum-state",
        action="store_true",
        help="Also restore the disturbance term's curriculum scale/dwell/streak state from --resume-checkpoint (2026-07-23). Off by default -- most resumes are a deliberate NEW phase with their own --curriculum-scale, not a same-phase continuation.",
    )
    # Lower-only behavior-preservation anchor (2026-07-22, Phase 4 of the
    # post-Stage-4-spike investigation): a mean-action MSE regularizer
    # pulling the LOWER actor's mean output toward a frozen reference
    # actor's (loaded from --lower-anchor-ckpt) mean output on the same
    # observations. Off by default (coef 0.0 / ckpt None) -- upper actor,
    # both critics, action std, and privileged critic inputs are never
    # touched by this mechanism regardless of these flags.
    parser.add_argument(
        "--lower-anchor-ckpt",
        type=str,
        default=None,
        help="Checkpoint whose 'lower' actor is frozen and used as the behavior-preservation anchor target. None = anchor disabled.",
    )
    parser.add_argument(
        "--lower-anchor-coef",
        type=float,
        default=0.0,
        help="Anchor loss coefficient (lambda). 0.0 = disabled even if --lower-anchor-ckpt is set.",
    )
    # Phase 5 branch C (2026-07-22): a modest, CLI-driven override of the
    # existing track_linear_velocity weight (hardcoded to 0.5 in
    # env_cfg_stage2.py's _add_dual_agent_rewards) -- kept as an override
    # at the call site rather than editing that shared function, so every
    # other caller of _add_dual_agent_rewards is unaffected. None (default)
    # leaves the existing 0.5 untouched.
    parser.add_argument(
        "--vx-reward-weight",
        type=float,
        default=None,
        help="Override track_linear_velocity's reward weight (default in env_cfg_stage2.py is 0.5). None = no override.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="torch.manual_seed, set before env construction. None = no explicit seeding (prior default behavior).",
    )
    args = parser.parse_args()
    if args.resume_checkpoint and "--skip-warmstart" not in sys.argv:
        args.skip_warmstart = True

    print(f"[INFO] Args: {vars(args)}")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        print(f"[INFO] torch.manual_seed({args.seed})")

    cfg = unitree_g1_force_reactive_flat_env_cfg(play=False)
    cfg.scene.num_envs = args.num_envs
    _add_dual_agent_observations(cfg)
    _add_dual_agent_rewards(cfg)
    if args.vx_reward_weight is not None:
        cfg.rewards["track_linear_velocity"].weight = args.vx_reward_weight
        print(f"[INFO] Overrode track_linear_velocity weight to {args.vx_reward_weight}")
    dist_cfg = cfg.commands["hand_disturbance"]
    dist_cfg.curriculum_gate_mode = args.curriculum_gate_mode
    dist_cfg.curriculum_start_scale = args.curriculum_scale
    dist_cfg.curriculum_use_deterministic_eval = args.curriculum_use_deterministic_eval
    dist_cfg.curriculum_advance_vel_xy_error = args.curriculum_advance_vel_xy_error
    dist_cfg.curriculum_retreat_vel_xy_error = args.curriculum_retreat_vel_xy_error
    dist_cfg.curriculum_advance_hand_error = args.curriculum_advance_hand_error
    dist_cfg.curriculum_retreat_hand_error = args.curriculum_retreat_hand_error
    dist_cfg.curriculum_deterministic_multi_metric = args.curriculum_deterministic_multi_metric
    dist_cfg.curriculum_deterministic_consecutive_evals = args.curriculum_deterministic_consecutive_evals
    dist_cfg.curriculum_advance_vx_error = args.curriculum_advance_vx_error
    dist_cfg.curriculum_retreat_vx_error = args.curriculum_retreat_vx_error
    dist_cfg.curriculum_advance_vy_error = args.curriculum_advance_vy_error
    dist_cfg.curriculum_retreat_vy_error = args.curriculum_retreat_vy_error
    dist_cfg.curriculum_advance_yaw_error = args.curriculum_advance_yaw_error
    dist_cfg.curriculum_retreat_yaw_error = args.curriculum_retreat_yaw_error
    dist_cfg.curriculum_advance_hand_left_error = args.curriculum_advance_hand_left_error
    dist_cfg.curriculum_retreat_hand_left_error = args.curriculum_retreat_hand_left_error
    dist_cfg.curriculum_advance_hand_right_error = args.curriculum_advance_hand_right_error
    dist_cfg.curriculum_retreat_hand_right_error = args.curriculum_retreat_hand_right_error
    # Frame-consistency fix (2026-07-22, see PLAN_LOG.md): explicit,
    # logged cfg field -- not an ambient env var -- read by the actor
    # observation, reward, and deterministic curriculum metric alike via
    # BimanualHandPoseCommand.target_local. Scoped to the dual-agent path
    # only (train_dual_agent.py), not the shared Stage-1/Stage-2 default,
    # so existing single-agent runs are unaffected.
    cfg.commands["hand_pose"].torso_relative = args.hand_tracking_torso_relative
    print(
        f"[INFO] hand-tracking frame convention: {'torso-relative' if args.hand_tracking_torso_relative else 'pelvis-relative'}"
    )

    raw_env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)

    base = unitree_g1_ppo_runner_cfg()
    train_cfg = {
        "num_steps_per_env": args.num_steps_per_env,
        "max_iterations": args.max_iterations,
        "save_interval": args.save_interval,
        "logger": "wandb",
        "wandb_project": args.wandb_project,
        "run_name": args.run_name,
        "upload_model": True,
        "curriculum_eval_interval_iters": args.curriculum_eval_interval_iters,
        "curriculum_eval_steps": args.curriculum_eval_steps,
        "lower_anchor_ckpt": args.lower_anchor_ckpt,
        "lower": _agent_cfg_dict(
            base,
            args.init_std_lower,
            args.std_min,
            args.std_max_lower,
            args.actor_learning_rate,
            args.critic_learning_rate,
            args.weight_decay,
            args.entropy_coef,
            base.algorithm.num_learning_epochs,
            base.algorithm.num_mini_batches,
            anchor_coef=args.lower_anchor_coef,
        ),
        "upper": _agent_cfg_dict(
            base,
            args.init_std_upper,
            args.std_min,
            args.std_max_upper,
            args.actor_learning_rate,
            args.critic_learning_rate,
            args.weight_decay,
            args.entropy_coef,
            base.algorithm.num_learning_epochs,
            base.algorithm.num_mini_batches,
        ),
    }

    log_root_path = (Path(args.log_root) / args.experiment_name).resolve()
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args.run_name}"
    log_dir = log_root_path / log_dir_name
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    runner = MultiAgentOnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device=args.device)

    if args.resume_checkpoint:
        print(f"[INFO] Resuming both agents from checkpoint: {args.resume_checkpoint}")
        runner.load(
            args.resume_checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
            restore_curriculum_state=args.resume_curriculum_state,
        )
        # Iteration counter deliberately NOT restored (load_cfg above) --
        # this is a new training PHASE (e.g. zero-force -> low-force),
        # not a same-condition resume; starting iteration numbering at 0
        # keeps this run's own logged trajectory self-contained and
        # comparable to the zero-force run's own iteration axis.

    if not args.skip_warmstart:
        print(f"[INFO] Running BC warm-start ({args.bc_warmstart_steps} steps, demo={args.demo_ckpt}) ...")
        result = runner.warm_start_bc(
            args.demo_ckpt, num_steps=args.bc_warmstart_steps, lr=args.bc_lr, history_length=HISTORY_LENGTH
        )
        print(f"[INFO] BC warm-start done: {result}")
        os.makedirs(log_dir, exist_ok=True)
        runner.save(str(log_dir / "model_warmstart.pt"))
        print(f"[INFO] Saved post-warm-start checkpoint to {log_dir / 'model_warmstart.pt'}")

    print(
        f"[INFO] Starting PPO fine-tune: {args.max_iterations} iterations, curriculum_scale={args.curriculum_scale} (pinned)."
    )
    runner.learn(num_learning_iterations=args.max_iterations)
    print("[INFO] Training complete.")


if __name__ == "__main__":
    main()
