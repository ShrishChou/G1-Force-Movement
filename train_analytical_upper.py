"""Architecture B (Track C, 2026-07-24 user redirect) training entrypoint:
retrains the LOWER-body policy (legs+waist) against a FROZEN, deterministic
analytical upper controller (global-IK v2, native position-actuated arms)
-- NOT a second learned actor.

Init branches:
    B2: --init-branch b2
        Fresh/random init (no checkpoint load). The only working branch.
    B1: --init-branch b1 --lower-checkpoint <model_3200_locked_reference.pt>
        RETIRED, hard-fails since 2026-07-27. It initialized the lower
        actor/critic from a dual-agent checkpoint's "lower" agent via
        `load_partial_lower_actor`, whose entire correctness rested on the
        archB actor observation vector being a byte-for-byte PREFIX-superset
        of the source checkpoint's. The 2026-07-26 lean actor contract
        (env_cfg_archB.py: `actor.terms.pop("actions")`, uniform-5 history
        replaced by strided-7/short-1 per term) invalidated that: the layout
        changed in the MIDDLE, not just at the end. model_3200's 590 actor
        dims still fit inside archB's current 810, so the load does NOT
        raise -- it silently maps every weight column to the wrong
        observation. env_cfg_archB.py states this outright ("prefix-
        preserving checkpoint transfer is no longer available"). Failing
        loudly beats training on scrambled weights.

Curriculum stages (design doc, per user spec) are driven by
--curriculum-start-scale / --curriculum-gate-mode, matching this
project's established HandForceFieldCommandCfg curriculum fields
(env_cfg_stage2.py's _add_force_commands already reads these via env
vars CARRY_FORCE_CURRICULUM_*) -- Stage 1 (zero-force nominal adaptation)
is curriculum_start_scale=0.0, curriculum_gate_mode="fixed" (no force at
all until explicitly advanced); Stage 2 (near-distribution 0-15N) and
Stage 3 (20-40N extrapolation) are later, SEPARATE resumed runs from a
Stage-1 checkpoint, not automatic within one invocation -- matching the
project's own established "no auto-escalation within a single run,
resume explicitly" convention (see model_3200's own 3-branch
fixed-scale lineage).

Usage (smoke test, zero force):
    python train_analytical_upper.py \\
        --init-branch b2 \\
        --num-envs 256 --max-iterations 30 --run-name archB_b2_smoke
"""
from __future__ import annotations

import argparse
import os

import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
import torch
from humanoid_carry_mjlab.env_cfg_archB import build_analytical_upper_env_cfg
from humanoid_carry_mjlab.rl.analytical_upper_env import FrozenAnalyticalUpperEnvWrapper
from humanoid_carry_mjlab.rl.analytical_upper_runner import AnalyticalUpperOnPolicyRunner
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from train_dual_agent import _agent_cfg_dict  # project-root script, not a package module


def build_lower_agent_cfg_dict() -> dict:
    """Same architecture the dual-agent lineage's "lower" agent used
    (init_std=0.8, std_range=(0.1,1.0)) -- B1 loads model_3200's lower
    weights directly into this construction, so the architecture must
    match; B2 uses the identical architecture for a fair, matched
    comparison, just without the checkpoint load."""
    base = unitree_g1_ppo_runner_cfg()
    return _agent_cfg_dict(
        base, 0.8, 0.1, 1.0, 1e-4, 1e-4, 0.0, 0.0,
        base.algorithm.num_learning_epochs, base.algorithm.num_mini_batches,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-branch", choices=["b1", "b2"], required=True,
        help="'b2' = fresh init (the only working branch). 'b1' is RETIRED and hard-fails; it is "
             "still accepted as a choice purely so old commands get an explanation instead of an "
             "argparse 'invalid choice' -- see the module docstring.",
    )
    parser.add_argument(
        "--lower-checkpoint", default=None,
        help="Only ever consumed by the retired --init-branch b1, so it now has no effect. Kept "
             "so old command lines still parse and reach b1's explanatory error.",
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--num-steps-per-env", type=int, default=24)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--logger", choices=["wandb", "tensorboard"], default="tensorboard")
    # Both of these reach the env only through CARRY_FORCE_CURRICULUM_* env
    # vars (read at cfg-build time by env_cfg_stage2._add_force_commands).
    # `default=None` + the explicit-override branch below is deliberate: with
    # the previous `os.environ.setdefault(...)` an already-exported env var
    # SILENTLY beat the CLI flag. Now an explicitly-passed flag always wins,
    # while an unset flag still defers to the env var and only then to
    # Architecture B's own Stage-1 defaults (fixed / 0.0).
    parser.add_argument(
        "--curriculum-start-scale", type=float, default=None,
        help="Force-curriculum scale. Default (unset): CARRY_FORCE_CURRICULUM_START, else 0.0.",
    )
    parser.add_argument(
        "--curriculum-gate-mode", default=None,
        help="'fixed' pins the force curriculum at curriculum-start-scale (Stage 1); 'falls' "
             "enables the standard advancing gate (Stage 2+). Default (unset): "
             "CARRY_FORCE_CURRICULUM_MODE, else 'fixed'.",
    )
    parser.add_argument(
        "--curriculum-eval-interval-iters", type=int, default=50,
        help="Run a periodic DETERMINISTIC (mean-action) curriculum eval every N iterations. This "
             "is the only writer of Metrics/hand_disturbance/deterministic_fall_rate_ema and the "
             "six det_eval_* metrics -- with it disabled they stay frozen at their cold-start "
             "values, which is exactly the bug this default fixes. 0 disables it (use that for a "
             "bit-exact-env-trajectory comparison run).",
    )
    parser.add_argument(
        "--curriculum-eval-steps", type=int, default=200,
        help="Env steps per deterministic eval event. Must be long enough that episodes actually "
             "end (the fall rate is falls/episode-ends); the eval is skipped with a warning if "
             "zero episodes end. 200 steps x 256 envs is ~50 episode ends here.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--seed", type=int, default=0,
        help="torch.manual_seed only, set before env construction (this is what drives command "
             "resampling and PPO action sampling). NOT a full reseed: numpy/python-random/warp "
             "are left alone, because mjlab only reseeds those via ManagerBasedRlEnvCfg.seed, "
             "which this project deliberately leaves at None so the existing multi-seed "
             "Architecture-B results stay reproducible. Two runs with the same --seed are "
             "therefore matched but not bit-identical (mujoco_warp is not fully deterministic).",
    )
    parser.add_argument(
        "--include-balance-observations", action="store_true",
        help="ZMP/capture-point/CoM/momentum/contact critic-only observations. Required by every "
             "--balance-reward-mode other than no_balance_shaping.",
    )
    parser.add_argument(
        "--physical-arm-action", action="store_true",
        help="Track 1.1 fix: rescale the arm action slice to the physical joint range so the "
             "+-1 clamp coincides with real joint limits (eliminates the ~1/7 artificial clipping); "
             "the lower policy's `actions` observation is kept in the ORIGINAL normalization.",
    )
    parser.add_argument(
        "--posture-weight", type=float, default=None,
        help="Analytical IK posture regularizer weight. Production default 0.3 leaves ~0.11m "
             "Cartesian residual; ~0.03 is near-precise (Track 1.5). Requires retraining the "
             "lower policy, since precision relocates arm mass (~2.8cm arm-COM shift).",
    )
    parser.add_argument(
        "--arm-kp-mult", type=float, default=1.0,
        help="Scale PROXIMAL arm stiffness (shoulder_pitch + elbow only; wrists untouched). "
             "Phase 2A/2C measured e_tracking ~ Kp^-0.78 after the clipping fix; 2.0x cuts "
             "nominal hand error 0.0988 -> 0.0570 m and 11 N loaded 0.1845 -> 0.1115 m. "
             "Default 1.0 is an exact no-op.",
    )
    parser.add_argument(
        "--arm-kd-mult", type=float, default=1.0,
        help="Scale PROXIMAL arm damping. Phase 2C: at 2.0x Kp, Kd 1.0x and 1.414x drive arm "
             "actuators to FULL saturation (sat_max 1.000) under 13 N horizontal load; 2.0x Kd "
             "keeps it at 0.503. Default 1.0 is an exact no-op.",
    )
    parser.add_argument(
        "--balance-reward-mode",
        choices=["no_balance_shaping", "zmp_only", "zmp_cp_roll", "balance_gated_hand_priority"],
        default="no_balance_shaping",
        help="Balance reward shaping. 'no_balance_shaping' = no balance reward terms at all. "
             "'zmp_only' = ZMP-margin reward alone. 'zmp_cp_roll' = ZMP margin + capture-point "
             "margin + signed roll + foot-load symmetry. 'balance_gated_hand_priority' "
             "(2026-07-24 redesign) = balance as a constraint-style safety gate, bimanual hand "
             "tracking restored to a major objective. Requires --include-balance-observations "
             "for anything other than 'no_balance_shaping'. (These four were previously the "
             "opaque 'Ablation A/B', 'Ablation C', 'Ablation D' and 'combined' labels -- see "
             "DEPLOYMENT_CONTRACT.md for the historical mapping.)",
    )
    args = parser.parse_args()

    if args.init_branch == "b1":
        raise SystemExit(
            "--init-branch b1 is retired and cannot work.\n"
            "  b1 loaded a dual-agent 'lower' actor/critic into this run's actor via\n"
            "  load_partial_lower_actor, which is only valid while the archB actor observation\n"
            "  vector is a byte-for-byte PREFIX-superset of the source checkpoint's. The\n"
            "  2026-07-26 lean actor contract (env_cfg_archB.py dropped the 145-dim `actions`\n"
            "  term and replaced uniform-5 history with per-term strided-7 / short-1) changed\n"
            "  the layout in the MIDDLE of the vector, so that no longer holds -- and because\n"
            "  model_3200's 590 dims still FIT inside the current 810, the load would succeed\n"
            "  silently while mapping every weight column onto the wrong observation.\n"
            "  Use --init-branch b2 (fresh init). To resume an archB checkpoint instead, use\n"
            "  AnalyticalUpperOnPolicyRunner.load(), which is a strict same-layout load."
        )

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    if args.curriculum_gate_mode is not None:
        os.environ["CARRY_FORCE_CURRICULUM_MODE"] = args.curriculum_gate_mode
    else:
        os.environ.setdefault("CARRY_FORCE_CURRICULUM_MODE", "fixed")
    if args.curriculum_start_scale is not None:
        os.environ["CARRY_FORCE_CURRICULUM_START"] = str(args.curriculum_start_scale)
    else:
        os.environ.setdefault("CARRY_FORCE_CURRICULUM_START", "0.0")

    cfg = build_analytical_upper_env_cfg(
        play=False,
        include_balance_observations=args.include_balance_observations,
        balance_reward_mode=args.balance_reward_mode,
    )
    cfg.scene.num_envs = args.num_envs

    raw_env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)
    ctl_kwargs = {}
    if args.posture_weight is not None:
        ctl_kwargs["posture_weight"] = args.posture_weight
    wrapped = FrozenAnalyticalUpperEnvWrapper(
        env, physical_arm_action=args.physical_arm_action, **ctl_kwargs
    )
    # Proximal arm servo retune. Applied AFTER the wrapper is built, because the
    # controller caches stiffness from `build_joint_stiffness` (which reads the
    # robot CONFIG, not the live model gains) and derives its per-step joint
    # update clamp as max_dq = alpha * tau_max / Kp. Writing model gains without
    # refreshing that cache leaves the IK solver clamping against a stale
    # stiffness -- a silent desync. Same ordering as the verified Phase 2C path.
    if args.arm_kp_mult != 1.0 or args.arm_kd_mult != 1.0:
        import mujoco
        import warp as wp
        _PROX = ("shoulder_pitch", "elbow")
        _ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_roll", "wrist_pitch", "wrist_yaw")
        _sim = env.unwrapped.sim
        _mj = _sim.mj_model
        _idx = {}
        for _i in range(_mj.nu):
            _nm = mujoco.mj_id2name(_mj, mujoco.mjtObj.mjOBJ_ACTUATOR, _i) or ""
            _idx[_nm.replace("robot/", "")] = _i
        _gain = wp.to_torch(_sim.wp_model.actuator_gainprm)
        _bias = wp.to_torch(_sim.wp_model.actuator_biasprm)
        _touched = []
        for _nm, _i in _idx.items():
            if not ("left" in _nm or "right" in _nm):
                continue
            if not any(f"_{_k}_joint" in _nm for _k in _PROX):
                continue
            _gain[0, _i, 0] *= args.arm_kp_mult
            _bias[0, _i, 1] *= args.arm_kp_mult
            _bias[0, _i, 2] *= args.arm_kd_mult
            _touched.append(_nm)
        if len(_touched) != 4:
            raise RuntimeError(
                f"expected exactly 4 proximal arm actuators, scaled {_touched!r}")
        _ctl = wrapped.analytical
        for _side, _attr in (("left", "_left"), ("right", "_right")):
            _ids = [_idx[f"{_side}_{_j}_joint"] for _j in _ARM_J]
            _newk = torch.tensor([float(_gain[0, _i, 0]) for _i in _ids], device=device)
            setattr(_ctl, f"{_attr}_stiffness", _newk)
            _tau = getattr(_ctl, f"{_attr}_tau_max")
            setattr(_ctl, f"{_attr}_max_dq_torque", (0.8 * _tau) / _newk.clamp(min=1e-6))
        print(f"[INFO] arm servo: Kp x{args.arm_kp_mult} Kd x{args.arm_kd_mult} "
              f"on {_touched} (controller stiffness cache + dq clamp refreshed)")

    print(f"[INFO] upper controller: physical_arm_action={args.physical_arm_action} "
          f"posture_weight={wrapped.analytical.posture_weight}")

    run_name = args.run_name or f"archB_{args.init_branch}"
    train_cfg = {
        "num_steps_per_env": args.num_steps_per_env,
        "max_iterations": args.max_iterations,
        "save_interval": args.save_interval,
        "logger": args.logger,
        "wandb_project": "mjlab",
        "run_name": run_name,
        "upload_model": args.logger == "wandb",
        "curriculum_eval_interval_iters": args.curriculum_eval_interval_iters,
        "curriculum_eval_steps": args.curriculum_eval_steps,
        "lower": build_lower_agent_cfg_dict(),
    }

    log_dir = os.path.join("logs", "rsl_rl", "humanoid_carry_archB", run_name)
    os.makedirs(log_dir, exist_ok=True)
    runner = AnalyticalUpperOnPolicyRunner(wrapped, train_cfg, log_dir=log_dir, device=device)

    # Only b2 reaches here -- b1 exits during argument validation above.
    print("[INFO] B2: fresh/independent lower-agent init (no checkpoint load)")

    # Milestone eval "initialization" checkpoint -- saved BEFORE any
    # gradient update (unlike model_0.pt, which the training loop below
    # only saves AFTER iteration 0's own update -- a real, if subtle,
    # distinction for a true init-state baseline).
    init_ckpt_path = os.path.join(log_dir, "model_init.pt")
    runner.save(init_ckpt_path)
    print(f"[INFO] Saved pre-training milestone checkpoint: {init_ckpt_path}")

    runner.learn(args.max_iterations, milestone_iterations=(250, 500, 1000, 2000))


if __name__ == "__main__":
    main()
