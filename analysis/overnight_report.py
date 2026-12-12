"""Consolidated report of the overnight evaluations (EXPERIMENT_LOG §12): A object matrix, B velocity tracking,
C feedforward ablation, D changing loads. Reads eval_out/overnight/{A,B,C,D}; writes
analysis/results/overnight/report.md (and prints it).

Success counts episodes that finished the path upright without dropping the object; numerical blow-ups (`nan`) are
excluded from the denominator and reported separately.
"""
import glob
import json
from pathlib import Path

import numpy as np

R = Path("eval_out/overnight")
OUT = Path("analysis/results/overnight/report.md")
WALK_A = ["orig", "B4", "B5", "C", "C1", "T1"]
TASKS = ["box", "tray", "pole", "trolley", "bucket", "sled"]
MODES = ["field", "known", "measured", "blind"]
md = ["# Overnight evaluation report", ""]


def rate(x, key, ok):
    a = np.array(x[key], float)[ok]
    return 100 * a.mean() if a.size else float("nan")


# ------------------------------------------------------------------ A
md += ["## A. Object matrix (development suite, 48 episodes per cell: 4 loads x 4 paths x 3 trials)", "",
       "Cell: success % (field / known / measured / blind). field = the object's static load prescribed at the palms "
       "(object parked away); known = real object, walker told its weight + smoothed measured remainder; measured = "
       "real object, smoothed measurement only; blind = real object, no force input. [n] = numerical blow-ups.", "",
       "| walker | " + " | ".join(TASKS) + " | mean known |", "|---|" + "---|" * (len(TASKS) + 1)]
A = {}
for w in WALK_A:
    row, kn = [], []
    for t in TASKS:
        f = R / "A" / w / f"tasks_{t}.json"
        if not f.exists():
            row.append("–"); continue
        res = json.load(open(f))["results"]
        cells, nans = [], 0
        for m in MODES:
            x = res.get(m)
            if x is None:
                cells.append("–"); continue
            nan = np.array(x["nan"], bool)
            nans += int(nan.sum())
            s = rate(x, "success", ~nan)
            cells.append(f"{s:.0f}")
            A[(w, t, m)] = x
            if m == "known":
                kn.append(s)
        row.append("/".join(cells) + (f" [{nans}]" if nans else ""))
    md.append(f"| {w} | " + " | ".join(row) + f" | {np.mean(kn):.0f} |")
md.append("")
md += ["### A2. Physical feasibility and hand metrics (known mode, mean over the six tasks)", "",
       "| walker | falls % | drops % | peak upper torque / rating (median) | time over rating % | peak joint speed / "
       "limit (max) | palm error cm | palm orientation error deg | object rocking rad/s |", "|---|---|---|---|---|---|---|---|---|"]
for w in WALK_A:
    xs = [A[(w, t, "known")] for t in TASKS if (w, t, "known") in A]
    if not xs:
        continue
    g = lambda k, f=np.mean: f(np.concatenate([np.array(x[k], float)[~np.array(x["nan"], bool)] for x in xs]))  # noqa: E731
    fell = 100 * np.mean(np.concatenate([~np.array(x["alive"], bool)[~np.array(x["nan"], bool)] for x in xs]))
    drop = 100 * np.mean(np.concatenate([np.array(x["dropped"], bool)[~np.array(x["nan"], bool)] for x in xs]))
    md.append(f"| {w} | {fell:.0f} | {drop:.0f} | {g('peak_tq_up', np.median):.2f} | {100 * g('frac_tq_upper_over'):.1f} | "
              f"{g('peak_vel', np.max):.2f} | {100 * g('mean_abs'):.1f} | {g('mean_palm_err'):.0f} | {g('mean_angvel'):.2f} |")
md.append("")

# ------------------------------------------------------------------ B
md += ["## B. Velocity tracking (8 headings x force directions; command speed v)", "",
       "Cell: achieved speed along the command, m/s (upright %), 0 N / 30 N per hand. Hand error at 0 N in "
       "brackets on the first line.", ""]
WALK_B = ["orig", "B4", "B5", "C1", "T0", "T1"]
SP = ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.7", "1.0"]
md += ["| walker | " + " | ".join(f"v={s}" for s in SP) + " |", "|---|" + "---|" * len(SP)]
for w in WALK_B:
    row = []
    for s in SP:
        fs = glob.glob(str(R / "B" / w / f"v{s}" / "*.json"))
        if not fs:
            row.append("–"); continue
        p = json.load(open(fs[0]))["per_env"]
        mag, up, vp = np.array(p["mag"]), np.array(p["upright"], bool), np.array(p["v_par"])
        c = []
        for m in (0, 30):
            k = mag == m
            c.append(f"{np.mean(vp[k & up]):.2f} ({100 * up[k].mean():.0f}%)")
        row.append(" / ".join(c))
    md.append(f"| {w} | " + " | ".join(row) + " |")
md.append("")

# ------------------------------------------------------------------ C
md += ["## C. Feedforward ablation (frozen walkers; same observation, different arm compensation)", "",
       "ff0 gravity only; ff1 + known static load; ff2/ff3/ff4 + 25/50/100 % of the measured dynamic remainder; ff5 + "
       "filtered (0.1 s) and capped (20 N) remainder. Cell: success % (median peak upper torque / rating).", ""]
FF = ["ff0", "ff1", "ff2", "ff3", "ff4", "ff5"]
md += ["| walker | task | " + " | ".join(FF) + " |", "|---|---|" + "---|" * len(FF)]
for w in ("orig", "B4"):
    for t in ("pole", "trolley", "bucket", "sled", "tray"):
        f = R / "C" / w / f"tasks_{t}.json"
        if not f.exists():
            continue
        res = json.load(open(f))["results"]
        row = []
        for m in FF:
            x = res.get(m)
            if x is None:
                row.append("–"); continue
            nan = np.array(x["nan"], bool)
            row.append(f"{rate(x, 'success', ~nan):.0f} ({np.median(np.array(x['peak_tq_up'])[~nan]):.2f})")
        md.append(f"| {w} | {t} | " + " | ".join(row) + " |")
md.append("")

# ------------------------------------------------------------------ D
md += ["## D. Changing loads while walking (change at t = 8 s; 2 directions x 4 trials per scenario)", "",
       "Cell: recovered % / median recovery s / fell after the change %.", ""]
WALK_D = ["orig", "B4", "B5", "C", "C1", "T0", "T1", "H0"]
D = {w: json.load(open(R / "D" / w / "change.json"))["per_env"] for w in WALK_D if (R / "D" / w / "change.json").exists()}
SC = list(dict.fromkeys(next(iter(D.values()))["scenario"])) if D else []
md += ["| scenario | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
for s in SC:
    row = []
    for w, p in D.items():
        m = np.array(p["scenario"]) == s
        rec = np.array(p["recovered"])[m]
        rt = np.array(p["recovery_s"])[m]
        fa = np.array(p["fell_after_event"])[m]
        row.append(f"{100 * rec.mean():.0f} / {np.median(rt[rt >= 0]) if (rt >= 0).any() else float('nan'):.1f} / "
                   f"{100 * fa.mean():.0f}")
    md.append(f"| {s} | " + " | ".join(row) + " |")
row = []
for w, p in D.items():
    rec = np.array(p["recovered"]); fa = np.array(p["fell_after_event"]); fl = np.array(p["fell"])
    row.append(f"{100 * rec.mean():.0f} / – / {100 * fa.mean():.0f} (pre {100 * (fl & ~fa).mean():.0f})")
md.append("| **all** | " + " | ".join(row) + " |")
md.append("")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(md) + "\n")
print("\n".join(md))
