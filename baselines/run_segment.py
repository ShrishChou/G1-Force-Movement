#!/usr/bin/env python
"""Run (or resume) one training stage of the baseline pipeline as segments.

Why segments: the carry runners reset the iteration counter and optimizer on load
(rl/runner.py: load_cfg iteration=False, optimizer=False), and step-based schedules
(velocity-command curriculum, Stage-1' torso-DR ramp) restart at every process launch.
A preempted/timed-out run is therefore continued as a new segment `<run>-r<k>` that
loads the newest checkpoint and has its step-based schedules shifted so they continue
where the previous segment stopped. The hand-disturbance curriculum is restored from the
Stage-2 checkpoint itself (ForceReactiveOnPolicyRunner.save/load).

Usage (from the repo root, venv active):
    python baselines/run_segment.py --stage s2 --seed 0 --run bl-s2-seed0 --total 25000 \
        --parent-dir logs/rsl_rl/humanoid_bimanual_reach/<s1p run dir> --parent-ckpt model_9999.pt

Prints a final line `SEGMENT_DONE total=<n>/<total>` or `ALREADY_COMPLETE`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "logs" / "rsl_rl"
STEPS_PER_ITER = 24  # num_steps_per_env for every task used here

STAGES = {
    # task id, experiment dir, num envs, fixed env vars (v7 recipe; see docs/EXPERIMENT_LOG.md)
    "s1": ("Humanoid-Bimanual-Reach-Flat-Unitree-G1", "humanoid_bimanual_reach", 4096,
           {"CARRY_TORSO_DR": "0"}),
    "s1p": ("Humanoid-Bimanual-Reach-Flat-Unitree-G1", "humanoid_bimanual_reach", 1024,
            {"CARRY_TORSO_DR": "1"}),
    "s2": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
           {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0"}),
    # uncapped carry walker (EXPERIMENT_LOG §6): gravity-compensated upper body, physical palm payloads + curriculum,
    # 0/20 ms action delay DR, 2 cm-sensitive tracking reward; warm start from the torso-load walker
    "s2u": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
            {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1"}),
    # oracle palm-wrench walker (EXPERIMENT_LOG §8): uncapped plant + palm forces in all directions with exact
    # -J^T F feedforward + oracle force observation; magnitude = fraction of the static whole-body limit; walking
    # command range pinned to the easy stage for the whole run; warm start from an uncapped walker that still walks
    "s2w": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
            {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1",
             "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_OBS": "1", "CARRY_VEL_CURRICULUM_STEP": "1000000000",
             "CARRY_LR_SCHEDULE": "adaptive", "CARRY_DESIRED_KL": "0.01",
             "CARRY_PALM_WRENCH_TABLE": str(Path(__file__).resolve().parents[1] / "analysis" / "results" /
                                            "wholebody_limits" / "limit_carry_double.npz")}),
    # second Stage-1 run (EXPERIMENT_LOG §8.6), warm start from the s2w walkers. s2w2c: per-direction curriculum with
    # an along-command speed gate + carried-mass episodes. s2w2: the same plus the balance model (extended-ZMP
    # observation, privileged balance critic inputs, force-aware capture-point reward, slip penalty at any command)
    "s2w2c": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024, {}),
    "s2w2": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024, {}),
    # H4/H5 finetunes from a Stage-2 checkpoint (same recipe + oracle actor input)
    "ft_ctrl": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
                {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_ORACLE_FORCE_OBS": ""}),
    "ft_true": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
                {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_ORACLE_FORCE_OBS": "true"}),
    "ft_expected": ("Humanoid-ForceReactive-Flat-Unitree-G1", "humanoid_force_reactive", 1024,
                    {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_ORACLE_FORCE_OBS": "expected"}),
}
VEL_CURRICULUM_STEP = 5000 * STEPS_PER_ITER          # env_cfg_stage1.py default
TORSO_DR_START, TORSO_DR_STEPS = 0.3, 300_000.0      # env_cfg_stage1.py defaults


STAGES["s2w2c"][3].update(STAGES["s2w"][3], CARRY_PALM_V2="1")
STAGES["s2w2"][3].update(STAGES["s2w2c"][3], CARRY_PALM_BALANCE="1")
# learning-rate tests (EXPERIMENT_LOG §8.6): the adaptive LR sat at 1-2e-5 with action std at its 0.10 floor.
# s2w2k: desired KL 0.03 (3x); s2w2f: fixed LR 1e-4 with the std floor raised to 0.15
STAGES["s2w2k"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2], dict(STAGES["s2w2"][3], CARRY_DESIRED_KL="0.03"))
STAGES["s2w2f"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2"][3], CARRY_LR_SCHEDULE="fixed", CARRY_LR="1e-4", CARRY_ACTION_STD_MIN="0.15"))
# bottleneck tests (EXPERIMENT_LOG §8.8), both on top of s2w2k (matched control: lrk-bal-*):
# s2w2r: absolute palm targets relaxed to the loose 15 cm term, tight 2 cm reward on the left-minus-right vector
# s2w2p: every default-posture tolerance x3 (standing 0.05 -> 0.15 rad)
STAGES["s2w2r"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2k"][3], CARRY_TIGHT_HAND_WEIGHT="0", CARRY_HAND_REL_WEIGHT="2.0",
                        CARRY_HAND_REL_STD="0.02"))
STAGES["s2w2p"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2k"][3], CARRY_POSE_STD_SCALE="3"))
# s2w2s (EXPERIMENT_LOG §9): loads come in at a rate (5-40 N/s per hand, so heavier = longer) and are then carried
# for 4-15 s; carried masses fade in at the same kind of rate from the start of the episode (on top of s2w2k)
STAGES["s2w2s"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2k"][3], CARRY_PALM_RATE="5,40", CARRY_PALM_HOLD="4,15"))
# ablations (EXPERIMENT_LOG §10): B0 = s2w2k (lrk-*), B1 = s2w2s (slow-*: load rate), B2 = s2w2st (stance: load-aware
# posture + stand-still, 2-6 s standing start), B3 = s2w2rs (rate + stance), B4 = s2w2o (B3 + orientation + torque)
STAGES["s2w2st"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                    dict(STAGES["s2w2k"][3], CARRY_START_STAND="2,6", CARRY_POSE_LOAD_AWARE="1"))
STAGES["s2w2rs"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                    dict(STAGES["s2w2s"][3], CARRY_START_STAND="2,6", CARRY_POSE_LOAD_AWARE="1"))
# s2w2o (EXPERIMENT_LOG §10): + a commanded palm orientation per hand (inward / up / down / forward, tilted up to 25
# deg) held under the palm wrench, + random palm torques up to 3 N m, + every episode starts standing for 2-6 s while
# the load comes on, + posture reward that counts any command > 0.1 as walking and lets a loaded robot leave its
# default stance (mdp/stance.py). Force fields only, no objects in training.
STAGES["s2w2o"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2s"][3], CARRY_HAND_ORIENT="1", CARRY_PALM_TORQUE_MAX="3",
                        CARRY_START_STAND="2,6", CARRY_POSE_LOAD_AWARE="1"))
# s2w2m (EXPERIMENT_LOG §11): B4 + randomized mechanical loads at the palms (mdp/mech_load.py: virtual rigid object,
# moving elastic anchor, virtual cart, pendulum; 30 % of cycles stay prescribed force fields). Still no objects.
STAGES["s2w2m"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2], dict(STAGES["s2w2o"][3], CARRY_MECH="1"))
# s2w2v (B5): B4 + velocity emphasis: both velocity trackers weight 2.0, std 0.5 -> 0.25 m/s
STAGES["s2w2v"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2],
                   dict(STAGES["s2w2o"][3], CARRY_VEL_WEIGHT="2.0", CARRY_VEL_STD="0.25"))
# C1: B5 + mechanical loads (2 x 2 with B4, B5, C)
STAGES["s2w2mv"] = (STAGES["s2w2"][0], STAGES["s2w2"][1], STAGES["s2w2"][2], dict(STAGES["s2w2v"][3], CARRY_MECH="1"))
# EXPERIMENT_LOG §12. T0 / T1: B5 / C1 with the waist + arm motors delivering PD + gravity + load compensation
# together, clamped at their rating. H0: T1 + 0.08-0.40 s interaction history (actor). N0: T1 with the actor's force
# and torque noisy (3 N), biased (5 N per episode) and delayed (0-80 ms). N1: T1 with no force / torque in the actor
# and no load feedforward (gravity compensation only).
_base = STAGES["s2w2"][:3]
STAGES["s2w2vt"] = (*_base, dict(STAGES["s2w2v"][3], CARRY_MOTOR_LIMIT="1"))
STAGES["s2w2mvt"] = (*_base, dict(STAGES["s2w2mv"][3], CARRY_MOTOR_LIMIT="1"))
STAGES["s2w2mvth"] = (*_base, dict(STAGES["s2w2mvt"][3], CARRY_INTERACTION_HISTORY="1"))
STAGES["s2w2mvtn0"] = (*_base, dict(STAGES["s2w2mvt"][3], CARRY_FORCE_OBS_NOISE="3,5,4"))
STAGES["s2w2mvtn1"] = (*_base, dict(STAGES["s2w2mvt"][3], CARRY_FORCE_OBS_ACTOR="0", CARRY_PALM_WRENCH_FF="0"))
# EXPERIMENT_LOG §13, all warm-started from T0 (t0-bal-seed*, model_2999): G0c T0 continued (matched budget);
# W1 + net external wrench observation; W2 + changing-load curriculum and walking commands every 2-5 s; W3 both;
# M1 + mechanical loads bounded by the curriculum budget (1.5x), 1000 N/m couplings, carts <= 30 kg
_t0 = STAGES["s2w2vt"][3]
STAGES["s2w2g0c"] = (*_base, dict(_t0))
STAGES["s2w2w1"] = (*_base, dict(_t0, CARRY_NET_WRENCH="1"))
STAGES["s2w2w2"] = (*_base, dict(_t0, CARRY_CHANGE="1", CARRY_TWIST_RESAMPLE="2:5"))
STAGES["s2w2w3"] = (*_base, dict(_t0, CARRY_NET_WRENCH="1", CARRY_CHANGE="1", CARRY_TWIST_RESAMPLE="2:5"))
STAGES["s2w2m1"] = (*_base, dict(_t0, CARRY_MECH="1", CARRY_MECH_BUDGET="1", CARRY_MECH_K="1000", CARRY_MECH_CART_MAX="30"))
# G2: multi-scale orientation reward (fine std 0.25 rad x 2.0 + coarse std 1.0 rad x 1.0); IK check: all grips reachable
STAGES["s2w2g2"] = (*_base, dict(_t0, CARRY_HAND_ORIENT_WEIGHT="2.0", CARRY_HAND_ORIENT_STD="0.25",
                                 CARRY_HAND_ORIENT_COARSE_WEIGHT="1.0"))
# EXPERIMENT_LOG §14: force information, cleanly from T0. N0t noisy / biased / delayed force in the actor; N1t no force
# in the actor and no load feedforward; N1at no force in the actor but the load feedforward kept (network vs
# analytical compensation separated)
STAGES["s2w2tn0"] = (*_base, dict(_t0, CARRY_FORCE_OBS_NOISE="3,5,4"))
STAGES["s2w2tn1"] = (*_base, dict(_t0, CARRY_FORCE_OBS_ACTOR="0", CARRY_PALM_WRENCH_FF="0"))
STAGES["s2w2tn1a"] = (*_base, dict(_t0, CARRY_FORCE_OBS_ACTOR="0"))
# EXPERIMENT_LOG §15, all warm-started from G0c (g0c-bal-seed*, model_2999), 3000 it: R0 G0c continued; R1 W1 net
# wrench + load coverage by capacity fraction; R2e / R2n actor sees base linear velocity exact / +-0.1 m/s noise;
# R3 arms by analytical IK to the palm pose (policy arm actions ignored); R4 IK + 0.25 x policy arm residual
STAGES["s2w2r0"] = (*_base, dict(_t0))
STAGES["s2w2r1"] = (*_base, dict(_t0, CARRY_NET_WRENCH="1", CARRY_LOAD_COVERAGE="1"))
STAGES["s2w2r2e"] = (*_base, dict(_t0, CARRY_ACTOR_LINVEL="exact"))
STAGES["s2w2r2n"] = (*_base, dict(_t0, CARRY_ACTOR_LINVEL="noisy"))
STAGES["s2w2r3"] = (*_base, dict(_t0, CARRY_ARM_IK="full"))
STAGES["s2w2r4"] = (*_base, dict(_t0, CARRY_ARM_IK="residual"))
# §15: arm joints were limited to +-0.44 rad from default by the +-1 raw-action clip; R6 widens it to +-4 (+-1.75 rad)
STAGES["s2w2r6"] = (*_base, dict(_t0, CARRY_ARM_ACTION_CLIP="4"))
STAGES["s2w2r6g"] = (*_base, dict(_t0, CARRY_ARM_ACTION_CLIP="4", CARRY_HAND_ORIENT_WEIGHT="2.0",
                                  CARRY_HAND_ORIENT_STD="0.25", CARRY_HAND_ORIENT_COARSE_WEIGHT="1.0"))
# EXPERIMENT_LOG §16, factorial on R3 (IK arms), all warm-started from r3-bal-seed0 model_2999, 3000 it, Adam reset in
# every variant (matched): R7a R3 continued; R7b + exact base velocity in the actor; R7c + predicted arm reaction wrench
# (mdp/arm_reaction.py, actor + critic); R7d both (velocity first, reaction appended after it).
_r7 = dict(_t0, CARRY_ARM_IK="full", CARRY_RESET_OPTIMIZER="1")
STAGES["s2w2r7a"] = (*_base, dict(_r7))
STAGES["s2w2r7b"] = (*_base, dict(_r7, CARRY_ACTOR_LINVEL="exact"))
STAGES["s2w2r7c"] = (*_base, dict(_r7, CARRY_ARM_REACTION_OBS="1"))
STAGES["s2w2r7d"] = (*_base, dict(_r7, CARRY_ACTOR_LINVEL="exact", CARRY_ARM_REACTION_OBS="1"))


def segments(exp: str, run: str) -> list[tuple[int, Path]]:
    """All segment dirs of `run`, ordered by segment index."""
    pat = re.compile(rf"^\d{{4}}-\d\d-\d\d_\d\d-\d\d-\d\d_{re.escape(run)}(?:-r(\d+))?$")
    out = []
    d = LOGS / exp
    if d.is_dir():
        for p in d.iterdir():
            m = pat.match(p.name)
            if m and p.is_dir():
                out.append((int(m.group(1) or 0), p))
    return sorted(out, key=lambda t: (t[0], t[1].name))


def last_ckpt(p: Path) -> int | None:
    its = [int(m.group(1)) for f in p.iterdir() if (m := re.match(r"^model_(\d+)\.pt$", f.name))]
    return max(its) if its else None


def ledger(exp: str, run: str) -> list[dict]:
    """Per-segment bookkeeping: local last checkpoint and global iteration offset."""
    rows, offset = [], 0
    for k, p in segments(exp, run):
        it = last_ckpt(p)
        if it is None:
            continue  # segment died before its first save; contributes nothing
        rows.append({"segment": k, "dir": p.name, "last_local": it, "offset": offset})
        offset += it + 1  # model_<it> is written after update `it` -> it+1 iterations done
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--total", type=int, required=True, help="total iterations across segments")
    ap.add_argument("--parent-dir", help="run dir (relative to repo or absolute) to warm-start from")
    ap.add_argument("--parent-ckpt", help="checkpoint filename inside --parent-dir")
    ap.add_argument("--save-interval", type=int, default=int(os.environ.get("SAVE_INTERVAL", "200")))
    ap.add_argument("--wandb-project", default="humanoid-g1-carry")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    task, exp, num_envs, fixed_env = STAGES[a.stage]
    rows = ledger(exp, a.run)
    done = rows[-1]["offset"] + rows[-1]["last_local"] + 1 if rows else 0
    if done >= a.total:
        print(f"ALREADY_COMPLETE {a.run} {done}/{a.total}")
        return 0

    env = dict(os.environ)
    env.update(fixed_env)
    if fixed_env.get("CARRY_UNCAPPED") == "1":
        env["CARRY_PAYLOAD_STATE_FILE"] = str(LOGS / exp / f"{a.run}.payload_state.json")
    if fixed_env.get("CARRY_PALM_WRENCH") == "1":
        env["CARRY_PALM_STATE_FILE"] = str(LOGS / exp / f"{a.run}.palm_state.json")
    args = [sys.executable, "train.py", task,
            "--env.scene.num-envs", str(num_envs),
            "--agent.max-iterations", str(a.total - done),
            "--agent.save-interval", str(a.save_interval),
            "--agent.seed", str(a.seed),
            "--agent.logger", "wandb", "--agent.wandb-project", a.wandb_project]

    if rows:  # resume from newest checkpoint of this run
        seg = rows[-1]
        k = max(r["segment"] for r in rows) + 1
        run_name = f"{a.run}-r{k}"
        load_dir, load_ckpt = seg["dir"], f"model_{seg['last_local']}.pt"
        # Shift launch-relative schedules so they continue instead of restarting.
        env_steps = done * STEPS_PER_ITER
        if "CARRY_VEL_CURRICULUM_STEP" not in fixed_env:      # a pinned schedule stays pinned
            env["CARRY_VEL_CURRICULUM_STEP"] = str(max(1, VEL_CURRICULUM_STEP - env_steps))
        if a.stage == "s1p":
            frac = min(1.0, env_steps / TORSO_DR_STEPS)
            env["CARRY_TORSO_DR_START"] = f"{TORSO_DR_START + (1 - TORSO_DR_START) * frac:.6f}"
            env["CARRY_TORSO_DR_STEPS"] = str(max(1.0, TORSO_DR_STEPS - env_steps))
    else:
        run_name = a.run
        load_dir = load_ckpt = None
        if a.parent_dir and a.parent_dir.startswith("run:"):
            # run:<experiment>/<run name> -> newest checkpoint of that (possibly segmented) run
            pexp, prun = a.parent_dir[4:].split("/", 1)
            prows = ledger(pexp, prun)
            if not prows:
                raise FileNotFoundError(f"no checkpoints for parent {a.parent_dir}")
            a.parent_dir = str(LOGS / pexp / prows[-1]["dir"])
            a.parent_ckpt = f"model_{prows[-1]['last_local']}.pt"
        if a.parent_dir:
            parent = Path(a.parent_dir)
            parent = parent if parent.is_absolute() else REPO / parent
            src = parent / a.parent_ckpt
            if not src.is_file():
                raise FileNotFoundError(src)
            if parent.parent.name == exp:
                load_dir = parent.name
            else:
                # mjlab resolves load-run under logs/rsl_rl/<this experiment>/ and rejects
                # directory symlinks: stage a real dir holding a file symlink.
                stage = LOGS / exp / f"2000-01-01_00-00-00_parent-of-{a.run}"
                stage.mkdir(parents=True, exist_ok=True)
                link = stage / a.parent_ckpt
                if not link.exists():
                    link.symlink_to(src)
                (stage / "PARENT.json").write_text(json.dumps({"src": str(src)}))
                load_dir = stage.name
            load_ckpt = a.parent_ckpt
    args += ["--agent.run-name", run_name]
    if load_dir:
        args += ["--agent.resume", "True",
                 "--agent.load-run", f"^{re.escape(load_dir)}$",
                 "--agent.load-checkpoint", f"^{re.escape(load_ckpt)}$"]

    shown = {k: env[k] for k in sorted(env) if k.startswith("CARRY_")}
    print(json.dumps({"run": a.run, "segment_run_name": run_name, "done": done, "total": a.total,
                      "load": [load_dir, load_ckpt], "env": shown, "argv": args[1:],
                      "ledger": rows}, indent=1))
    if a.dry_run:
        return 0
    t0 = time.time()
    rc = subprocess.call(args, cwd=REPO, env=env)
    rows = ledger(exp, a.run)
    done = rows[-1]["offset"] + rows[-1]["last_local"] + 1 if rows else 0
    print(f"SEGMENT_DONE rc={rc} wall_s={time.time() - t0:.0f} total={done}/{a.total}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
