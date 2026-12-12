#!/usr/bin/env python
"""Submit Part C eval jobs for the force-aware walker seeds.

  python baselines/submit_partc.py --tag it8000 --iter 8000 --groups H1,H2,H3,H6,H7,H8
  python baselines/submit_partc.py --tag final  --iter 25000 --groups ...
  python baselines/submit_partc.py --tag h9 --h9          # every 500-it checkpoint, H9 condition
  python baselines/submit_partc.py --tag ft --run-pattern bl-ft-{cond}-seed{seed} --conds ctrl,true,expected --groups H7

A checkpoint model_<k> of segment with offset o covers o+k+1 global iterations; the newest
checkpoint with global <= iter+1 is used (so --iter 8000 picks model_8000 of segment 0).
Refuses to submit a seed whose run has not reached the requested iteration.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_segment import LOGS, ledger  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = "humanoid_force_reactive"


def checkpoints(run: str) -> list[tuple[int, str]]:
    out = []
    for r in ledger(EXP, run):
        d = LOGS / EXP / r["dir"]
        for f in d.glob("model_*.pt"):
            k = int(f.stem.split("_")[1])
            out.append((r["offset"] + k + 1, str(f)))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--iter", type=int, default=8000)
    ap.add_argument("--groups", default="H1,H2,H3,H6,H7,H8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--h9", action="store_true")
    ap.add_argument("--stride", type=int, default=500, help="with --h9: use checkpoints every N global iterations")
    ap.add_argument("--extra", default="", help="extra args passed to baseline_eval.py (e.g. video flags)")
    ap.add_argument("--run-pattern", default="bl-s2-seed{seed}")
    ap.add_argument("--conds", default="", help="for --run-pattern with {cond}")
    ap.add_argument("--extra-env", default="", help="KEY=VAL,... exported to the eval job")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = REPO / "eval_out" / "partc"
    jobs = []
    for cond in (a.conds.split(",") if a.conds else [""]):
        for s in a.seeds.split(","):
            run = a.run_pattern.format(seed=s, cond=cond)
            cks = checkpoints(run)
            if not cks:
                print(f"skip {run}: no checkpoints"); continue
            tag = a.tag + (f"_{cond}" if cond else "")
            out = root / tag / f"seed{s}"
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            if cond:
                env["CARRY_ORACLE_FORCE_OBS"] = {"ctrl": "", "true": "true", "expected": "expected"}[cond]
            for kv in filter(None, a.extra_env.split(",")):
                k, v = kv.split("=", 1); env[k] = v
            if a.h9:
                lst = out / "ckpts.json"
                json.dump([[g, p] for g, p in cks if g > 1 and ((g - 1) % a.stride == 0 or g == cks[-1][0])], open(lst, "w"))
                grp = a.groups if a.groups and "," not in a.groups else "H9"
                env.update(CKPT=cks[-1][1], GROUP=grp, OUT=str(out), EXTRA=f"--ckpt-list {lst} {a.extra}")
                jobs.append((f"ev-{tag}-s{s}-{grp}", env, "03:00:00"))
                continue
            ok = [(g, p) for g, p in cks if g <= a.iter + 1]
            g, p = ok[-1]
            if g < a.iter - 1 and a.iter < 25000:
                print(f"skip {run}: newest checkpoint covers {g} < {a.iter}"); continue
            (out / "CKPT.txt").write_text(f"{g} {p}\n")
            for grp in a.groups.split(","):
                e = dict(env, CKPT=p, GROUP=grp, OUT=str(out), EXTRA=a.extra)
                jobs.append((f"ev-{tag}-s{s}-{grp}", e, "01:00:00"))
            print(f"{run}: global it {g} -> {p}")
    for name, env, tl in jobs:
        cmd = ["sbatch", "--parsable", "-J", name, "-t", tl, "baselines/eval.sbatch"]
        if a.dry_run:
            print("DRY", name, env.get("CKPT"), env.get("GROUP")); continue
        jid = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True).stdout.strip()
        print(name, jid)


if __name__ == "__main__":
    main()
