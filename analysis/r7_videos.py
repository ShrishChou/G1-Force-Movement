"""Matched videos for the R7 comparisons (EXPERIMENT_LOG §16).

Matrix / calib videos are written per walker and task (~/orcd/scratch/G1FM/tasks/{matrix,calib}/<W>/<task>/), not per
seed, so a file name (task_mode_path_level_e<env>_<outcome>) can come from any seed, and a later seed with the same
outcome overwrites an earlier one. This script attributes each file to its seed from the per-task command windows in
the evaluation job logs (baselines/slurm_logs/g1fm-{M,K}-<W>-<seed>-<job>.out), then builds matched sets: the same
object, mode, path, level and env index (identical initial conditions) for every walker of a comparison, copied to
~/orcd/scratch/G1FM/r7/matched/<comparison>/<case>/<walker>_s<seed>_<outcome>.mp4 with an index.md.

    python analysis/r7_videos.py
"""
import glob
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SCR = Path.home() / "orcd/scratch/G1FM"
OUT = SCR / "r7/matched"
WALKERS = ["G0c", "R2n", "R6", "R3", "R7a", "R7b", "R7c", "R7d"]
TS = re.compile(r"^\[(\w{3} \w{3} +\d+ [\d:]+) \w+ (\d{4})\] (>>>|FAILED|done|.*)")
NAME = re.compile(r"(?P<task>.+?)_(?P<mode>field|ff2|blind|uni)_(?P<path>[a-z0-9]+)_(?P<lvl>[\d.]+)_e(?P<env>\d+)"
                  r"(?:_(?P<out>[A-Z]+[\d.]*s?))?\.mp4$")


def windows():
    """(kind, walker, task) -> list of (t0, t1, seed) from the job logs."""
    W = defaultdict(list)
    for f in glob.glob("baselines/slurm_logs/g1fm-[MK]-*-*.out"):
        m = re.match(r"g1fm-([MK])-(\w+?)-(\d)(fix)?-\d+\.out", Path(f).name)
        if not m or m.group(2) not in WALKERS:
            continue
        kind, w, sd = {"M": "matrix", "K": "calib"}[m.group(1)], m.group(2), int(m.group(3))
        ev = []
        for line in open(f, errors="ignore"):
            if not line.startswith("["):
                continue
            mm = TS.match(line)
            if not mm:
                continue
            t = datetime.strptime(f"{mm.group(1)} {mm.group(2)}", "%a %b %d %H:%M:%S %Y").timestamp()
            task = re.search(r"--task (\S+)", line)
            ev.append((t, task.group(1) if (task and ">>>" in line) else None))
        ev.append((ev[-1][0] + 3600 if ev else 0, None))
        for (t0, task), (t1, _) in zip(ev, ev[1:]):
            if task:
                W[(kind, w, task)].append((t0, t1 + 120, sd))
    return W


def index():
    W = windows()
    V = defaultdict(dict)  # (kind, task, mode, path, lvl, env) -> {walker: [(seed, outcome, file)]}
    for kind in ("matrix", "calib"):
        for w in WALKERS:
            for f in glob.glob(str(SCR / f"tasks/{kind}/{w}/**/*.mp4"), recursive=True):
                m = NAME.match(Path(f).name)
                if not m:
                    continue
                mt = os.path.getmtime(f)
                sm = re.search(r"/seed(\d)/", f)
                if sm:
                    seeds = {int(sm.group(1))}
                else:
                    seeds = {sd for t0, t1, sd in W.get((kind, w, m["task"]), []) if t0 <= mt <= t1}
                seed = seeds.pop() if len(seeds) == 1 else None
                key = (kind, m["task"], m["mode"], m["path"], m["lvl"], int(m["env"]))
                V[key].setdefault(w, []).append((seed, m["out"] or "OK", f))
    return V


# comparisons: (name, kind, walkers, cases [(task, mode)], why)
CMPS = [
    ("arm_reaction_A", "matrix", ["R7a", "R7c"], [("sled", "ff2"), ("sidecart", "ff2"), ("trolley_swivel", "ff2")],
     "main effect of the predicted arm reaction (R7a vs R7c), uni objects with the largest gain"),
    ("velocity_V", "matrix", ["R7a", "R7b"], [("sled", "ff2"), ("trolley_swivel", "ff2")],
     "main effect of exact base velocity (R7a vs R7b)"),
    ("factorial_all", "matrix", ["R3", "R7a", "R7b", "R7c", "R7d"], [("pole", "ff2"), ("bucket", "ff2"),
                                                                     ("sidecart", "ff2")],
     "parent and all four R7 cells, same initial conditions"),
    ("best_R7_vs_refs", "matrix", ["G0c", "R2n", "R6", "R7d"], [("pole", "ff2"), ("sidecart", "ff2"), ("wheelbarrow", "ff2"),
                                                               ("box", "field"), ("collab", "field")],
     "best R7 cell against the independent references"),
    ("support_drop", "matrix", ["G0c", "R6", "R3", "R7c", "R7d"], [("box", "ff2"), ("tray", "ff2")],
     "supported objects: every walker drops them in uni"),
    ("calib_refs_vs_R7", "calib", ["G0c", "R2n", "R6", "R7a", "R7c", "R7d"], [("sled", "ff2"), ("sidecart", "ff2"),
                                                                            ("trolley", "ff2")],
     "calibrated benchmark, identical masses and frictionless casters"),
]


def main():
    V = index()
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# R7 matched videos", "", "Each case: identical object, mode, path, level and env index (same initial "
          "conditions) for every walker. File name: <walker>_s<seed>_<outcome>.mp4; seed '?' = could not be "
          "attributed (concurrent seeds). Seed 0 preferred. Source: analysis/r7_videos.py.", ""]
    for name, kind, ws, cases, why in CMPS:
        md += [f"## {name} ({kind})", "", why, ""]
        for task, mode in cases:
            keys = sorted(k for k in V if k[0] == kind and k[1] == task and k[2] == mode and all(w in V[k] for w in ws))
            if not keys:
                md.append(f"- {task} {mode}: no case filmed for all of {', '.join(ws)}")
                continue
            # prefer a case where the outcomes differ across walkers, then the heaviest level
            def score(k):
                outs = {min(V[k][w], key=lambda z: (z[0] != 0, z[0] is None))[1][:3] for w in ws}
                return (len(outs), float(k[4]))
            k = max(keys, key=score)
            case = f"{task}_{mode}_{k[3]}_lvl{k[4]}_e{k[5]}"
            d = OUT / name / case
            d.mkdir(parents=True, exist_ok=True)
            row = []
            for w in ws:
                sd, out, f = min(V[k][w], key=lambda z: (z[0] != 0, z[0] is None))
                dst = d / f"{w}_s{'?' if sd is None else sd}_{out}.mp4"
                if not dst.exists():
                    shutil.copy2(f, dst)
                row.append(f"{w} s{'?' if sd is None else sd}: {out}")
            md.append(f"- `{d.relative_to(SCR)}`: " + "; ".join(row))
        md.append("")
    (OUT / "index.md").write_text("\n".join(md) + "\n")
    Path("analysis/results/r7/videos.md").write_text("\n".join(md).replace("`r7/", "`~/orcd/scratch/G1FM/r7/") + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
