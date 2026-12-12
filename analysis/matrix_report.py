"""Object matrix report (benchmark 3, EXPERIMENT_LOG §13): every walker x all 12 objects, mean over the seeds that
have finished, modes field / uni / blind. Numerical blow-ups are excluded from the success denominator and counted
separately. Writes analysis/results/matrix/matrix.md.

    python analysis/matrix_report.py [--root eval_out/matrix]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="eval_out/matrix")
ap.add_argument("--md", default="analysis/results/matrix/matrix.md")
A = ap.parse_args()
TASKS = ["box", "water", "drop", "tray", "pole", "trolley", "trolley_swivel", "sled", "collab", "bucket", "wheelbarrow",
         "sidecart"]
SHORT = {"trolley_swivel": "swivel", "wheelbarrow": "wbarrow"}
ORDER = ["orig", "B4", "B5", "C", "C1", "T0", "T1", "H0", "N0", "N1", "G0c", "G2", "W1", "W2", "W3", "M1", "N0t", "N1t",
         "N1at"]
WALKERS = sorted({Path(p).parts[-2] for p in glob.glob(f"{A.root}/*/seed*")},
                 key=lambda w: ORDER.index(w) if w in ORDER else 99)


def cell(w, t, mode):
    vals, nans, n, seeds = [], 0, 0, 0
    for f in sorted(glob.glob(f"{A.root}/{w}/seed*/tasks_{t}.json")):
        x = json.load(open(f))["results"].get(mode)
        if x is None:
            continue
        nan = np.array(x["nan"], bool)
        nans += int(nan.sum())
        n += len(nan)
        ok = np.array(x["success"], bool)[~nan]
        if ok.size:
            vals.append(ok.mean())
        seeds += 1
    return (100 * np.mean(vals) if vals else np.nan), nans, n, seeds


md = ["# Object matrix (benchmark 3)", "",
      "Success %, mean over finished seeds (the number of seeds in brackets when not 2). field = the object's static "
      "load as a prescribed palm force (object parked away); uni = the real object, one universal compensation (static "
      "load + 25 % of the measured dynamic part); blind = the real object, no force input. Numerical blow-ups excluded "
      "(count after !).", ""]
for mode in ("uni", "field", "blind"):
    md += [f"## {mode}", "", "| walker | " + " | ".join(SHORT.get(t, t) for t in TASKS) + " | mean | worst |",
           "|---|" + "---|" * (len(TASKS) + 2)]
    for w in WALKERS:
        row, vs = [], []
        for t in TASKS:
            v, nans, n, seeds = cell(w, t, mode)
            if seeds == 0:
                row.append("–")
                continue
            vs.append((v, t))
            s = f"{v:.0f}" + (f" ({seeds})" if seeds != 2 else "") + (f" !{nans}" if nans else "")
            row.append(s)
        good = [v for v, _ in vs if not np.isnan(v)]
        worst = min(vs, key=lambda z: z[0] if not np.isnan(z[0]) else 1e9) if vs else (np.nan, "–")
        md.append(f"| {w} | " + " | ".join(row) + f" | {np.mean(good):.0f} | {SHORT.get(worst[1], worst[1])} {worst[0]:.0f} |"
                  if good else f"| {w} | " + " | ".join(row) + " | – | – |")
    md.append("")
# per-seed means and failure categories (uni)
md += ["## Per seed and failure categories (uni, all 12 objects)", "",
       "| walker | seed 0 mean | seed 2 mean | success % | fell % | dropped % | stalled % (upright, unfinished) | blow-ups |",
       "|---|---|---|---|---|---|---|---|"]
for w in WALKERS:
    sm, cats = {}, {"ok": 0, "fell": 0, "drop": 0, "stall": 0, "n": 0, "nan": 0}
    for sd in ("seed0", "seed2"):
        vals = []
        for t in TASKS:
            f = Path(A.root) / w / sd / f"tasks_{t}.json"
            if not f.exists():
                continue
            x = json.load(open(f))["results"].get("uni")
            if x is None:
                continue
            nan = np.array(x["nan"], bool)
            ok = np.array(x["success"], bool)[~nan]
            al = np.array(x["alive"], bool)[~nan]
            dr = np.array(x["dropped"], bool)[~nan]
            vals.append(ok.mean())
            cats["ok"] += int(ok.sum()); cats["fell"] += int((~al).sum()); cats["drop"] += int((al & dr).sum())
            cats["stall"] += int((al & ~dr & ~ok).sum()); cats["n"] += int(ok.size); cats["nan"] += int(nan.sum())
        sm[sd] = 100 * np.mean(vals) if vals else float("nan")
    n = max(cats["n"], 1)
    md.append(f"| {w} | {sm['seed0']:.0f} | {sm['seed2']:.0f} | {100 * cats['ok'] / n:.0f} | {100 * cats['fell'] / n:.0f} | "
              f"{100 * cats['drop'] / n:.0f} | {100 * cats['stall'] / n:.0f} | {cats['nan']} |")
md.append("")
Path(A.md).parent.mkdir(parents=True, exist_ok=True)
Path(A.md).write_text("\n".join(md) + "\n")
print("\n".join(md))
