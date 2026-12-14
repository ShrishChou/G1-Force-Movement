"""R7 2x2 factorial effects (EXPERIMENT_LOG §16): velocity observation (V) x predicted arm reaction (A).

R7a = neither, R7b = V, R7c = A, R7d = V + A; all warm-started from the same parent (r3-bal-seed0 model_2999),
3 training seeds each, so seeds are independent replicates (no blocking). For each metric:
  main effect V = mean(b, d) - mean(a, c);  main effect A = mean(c, d) - mean(a, b);
  interaction = ((d - c) - (b - a)) / 2;
SE from the pooled within-cell seed variance (12 runs, 8 dof): SE = s_p / sqrt(3) for every contrast.
|t| > 2.31 is p < 0.05 two-sided at 8 dof. Inputs: analysis/results/r7/r7.json (r7_report.py), eval_out/matrix and
eval_out/calib per-seed task JSONs.

Usage: python analysis/r7_factorial.py [--md analysis/results/r7/factorial.md]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--md", default="analysis/results/r7/factorial.md")
A = ap.parse_args()
R = json.load(open("analysis/results/r7/r7.json"))
CELLS = ["R7a", "R7b", "R7c", "R7d"]
TASKS = ["box", "water", "drop", "tray", "pole", "trolley", "trolley_swivel", "sled", "collab", "bucket", "wheelbarrow",
         "sidecart"]


def objmean(root, w, mode):
    out = []
    for sd in sorted(glob.glob(f"{root}/{w}/seed*")):
        v = []
        for t in TASKS:
            f = Path(sd) / f"tasks_{t}.json"
            if not f.is_file():
                continue
            x = json.load(open(f))["results"].get(mode)
            if x is None:
                continue
            nan = np.array(x["nan"], bool)
            ok = np.array(x["success"], bool)[~nan]
            if ok.size:
                v.append(ok.mean())
        if len(v) == len(TASKS):
            out.append(float(np.mean(v)))
    return out


METRICS = [  # (label, getter -> per-seed list, scale)
    ("cap fb 0 N: combined success (6-D full)", lambda w: R[w]["base_fb"]["0"]["success_6d_full"], 100),
    ("cap fb 10 N: combined success (6-D full)", lambda w: R[w]["base_fb"]["10"]["success_6d_full"], 100),
    ("cap fb 20 N: combined success (6-D full)", lambda w: R[w]["base_fb"]["20"]["success_6d_full"], 100),
    ("cap fb 0 N: hand position ok", lambda w: R[w]["base_fb"]["0"]["hand_ok"], 100),
    ("cap fb 10 N: hand position ok", lambda w: R[w]["base_fb"]["10"]["hand_ok"], 100),
    ("cap fb 10 N: speed ok", lambda w: R[w]["base_fb"]["10"]["speed_ok"], 100),
    ("cap fb 10 N: yaw ok", lambda w: R[w]["base_fb"]["10"]["yaw_ok"], 100),
    ("cap fb 20 N: upright", lambda w: R[w]["base_fb"]["20"]["upright"], 100),
    ("cap no-fb 0 N: combined success", lambda w: R[w]["base"]["0"]["success"], 100),
    ("cap no-fb 0 N: speed ok", lambda w: R[w]["base"]["0"]["speed_ok"], 100),
    ("cap no-fb 30 N: upright", lambda w: R[w]["base"]["30"]["upright"], 100),
    ("orient set: both axes ≤ 10° (mean of 4 grips)",
     lambda w: list(np.mean([R[w]["orient"][g]["ok"] for g in ("down", "forward", "inward", "up")], 0)), 100),
    ("B1 held at 10 N", lambda w: R[w]["B1"]["h10"], 100),
    ("B1 held at 20 N", lambda w: R[w]["B1"]["h20"], 100),
    ("B1 upright at 30 N", lambda w: R[w]["B1"]["u30"], 100),
    ("B2 recovered", lambda w: R[w]["B2"]["r"], 100),
    ("B2 fell", lambda w: R[w]["B2"]["f"], 100),
    ("B4 exact: held", lambda w: R[w]["B4"]["exact"]["h"], 100),
    ("B4 combined: held", lambda w: R[w]["B4"]["combined_tq01"]["h"], 100),
    ("B4 combined: pole + bucket uni",
     lambda w: list((np.array(R[w]["B4"]["combined_tq01"]["pole"]) + np.array(R[w]["B4"]["combined_tq01"]["bucket"])) / 2), 100),
    ("B3 matrix uni: mean of 12 objects", lambda w: objmean("eval_out/matrix", w, "uni"), 100),
    ("B3 matrix field: mean of 12 objects", lambda w: objmean("eval_out/matrix", w, "field"), 100),
    ("calibrated uni: mean of 12 objects", lambda w: objmean("eval_out/calib", w, "uni"), 100),
    ("calibrated field: mean of 12 objects", lambda w: objmean("eval_out/calib", w, "field"), 100),
]

T_CRIT = 2.306  # t(0.975, 8)
md = ["# R7 factorial effects: velocity observation (V) x predicted arm reaction (A)", "",
      "Cell means over 3 seeds (percentage points). Effects are differences of means of 6 runs each; ± is the standard "
      "error from the pooled within-cell seed spread (8 dof); * marks |t| > 2.31 (p < 0.05, two-sided). All 12 runs "
      "share one parent (r3-bal-seed0 model_2999) and a 3000-iteration budget.", "",
      "| metric | R7a | R7b (V) | R7c (A) | R7d (V+A) | effect V | effect A | V x A |", "|---|---|---|---|---|---|---|---|"]
rows = {}
for lab, get, sc in METRICS:
    try:
        cells = [np.array(get(w), float) * sc for w in CELLS]
    except (KeyError, TypeError):
        md.append(f"| {lab} | – | – | – | – | – | – | – |")
        continue
    if any(c.size < 2 for c in cells):
        md.append(f"| {lab} | " + " | ".join(f"{c.mean():.0f}" if c.size else "–" for c in cells) + " | – | – | – |")
        continue
    m = [c.mean() for c in cells]
    dof = sum(c.size - 1 for c in cells)
    sp = np.sqrt(sum(((c - c.mean()) ** 2).sum() for c in cells) / dof)
    n = min(c.size for c in cells)
    se = sp / np.sqrt(n)  # each contrast: (sum of 4 cell means with coefficients ±1/2) -> var = 4 * (1/4) * sp^2 / n
    eff = {"V": (m[1] + m[3] - m[0] - m[2]) / 2, "A": (m[2] + m[3] - m[0] - m[1]) / 2,
           "VxA": ((m[3] - m[2]) - (m[1] - m[0])) / 2}
    rows[lab] = {"cells": [c.tolist() for c in cells], "effects": eff, "se": se}
    f = lambda e: f"{e:+.1f} ± {se:.1f}" + (" *" if se > 0 and abs(e) / se > T_CRIT else "")
    md.append(f"| {lab} | " + " | ".join(f"{x:.0f}" for x in m) + f" | {f(eff['V'])} | {f(eff['A'])} | {f(eff['VxA'])} |")
Path(A.md).parent.mkdir(parents=True, exist_ok=True)
Path(A.md).write_text("\n".join(md) + "\n")
Path(A.md).with_suffix(".json").write_text(json.dumps(rows, indent=1))
print("\n".join(md))
