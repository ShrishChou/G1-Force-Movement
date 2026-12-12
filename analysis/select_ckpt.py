#!/usr/bin/env python
"""Checkpoint selection on validation (H9 rule): per seed, every evaluated checkpoint gets the mean task-success
over the VAL conditions; the score is smoothed over the neighbouring checkpoints (±1 in the list) so a single
lucky checkpoint cannot win; ties broken by lower smoothed palm error, then by the later checkpoint.
Usage: python analysis/select_ckpt.py <val root> -> prints the table, writes <val root>/selected.json
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
sel = {}
for d in sorted(root.glob("seed*")):
    f = d / "VAL.json"
    if not f.exists():
        continue
    res = json.load(open(f))["results"]
    its = sorted({r["global_iter"] for r in res})
    ck = {r["global_iter"]: r["ckpt"] for r in res}
    succ, err = [], []
    for it in its:
        rs = [r for r in res if r["global_iter"] == it]
        succ.append(np.mean([r["success_rate"] for r in rs]))
        e = [np.nanmean([r.get("err_L_cm") or np.nan, r.get("err_R_cm") or np.nan]) for r in rs]
        err.append(np.nanmean(e) if np.isfinite(e).any() else 99.0)
    succ, err = np.array(succ), np.array(err)
    k = np.ones(3) / 3
    pad = lambda x: np.concatenate([[x[0]], x, [x[-1]]])
    ss, se = np.convolve(pad(succ), k, "valid"), np.convolve(pad(err), k, "valid")
    order = sorted(range(len(its)), key=lambda i: (-ss[i], se[i], -its[i]))
    best = order[0]
    sel[d.name] = {"global_iter": its[best], "ckpt": ck[its[best]], "val_success": float(succ[best]),
                   "val_success_smoothed": float(ss[best]), "val_err_cm": float(err[best]),
                   "neighbour_success": succ[max(0, best - 1):best + 2].round(3).tolist()}
    print(f"{d.name}: " + " ".join(f"{it//1000}k:{s:.2f}/{e:.1f}cm" for it, s, e in zip(its, succ, err)))
    print(f"   selected {its[best]} (smoothed success {ss[best]:.3f}, err {err[best]:.1f} cm)")
json.dump(sel, open(root / "selected.json", "w"), indent=1)
