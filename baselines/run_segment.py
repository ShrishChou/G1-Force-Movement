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
    ap.add_argument("--save-interval", type=int, default=500)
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
