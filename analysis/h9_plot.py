#!/usr/bin/env python
"""H9: checkpoint curves (every 500 it) on the 4 kg 50/50 condition, per seed.
Usage: python analysis/h9_plot.py eval_out/partc/h9  -> fig_H9_checkpoint_curves.png + h9_summary.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAT = ["#257de0", "#f47230", "#00b894"]
MK = ["o", "s", "^"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
root = Path(sys.argv[1])
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
summary = {}
for i, s in enumerate((0, 1, 2)):
    rs = json.load(open(root / f"seed{s}" / "H9.json"))["results"]
    for col, cond in enumerate(("m4_s50_v0.0", "m4_s50_v0.3")):
        pts = sorted((r["global_iter"], r["fall_rate"], r["hand_err_mean"]) for r in rs if r["cond"] == cond)
        it = np.array([p[0] for p in pts]); fr = np.array([p[1] for p in pts]); he = np.array([p[2] for p in pts])
        late = it >= 15000
        summary[f"seed{s}_{cond}"] = {
            "best_fall": float(fr.min()), "best_iter": int(it[fr.argmin()]), "final_fall": float(fr[-1]),
            "late_mean_fall": float(fr[late].mean()), "late_std_fall": float(fr[late].std()),
            "late_max_jump": float(np.abs(np.diff(fr[late])).max()),
            "late_hand_err_mean": float(np.nanmean(he[late]))}
        for row, (y, lab) in enumerate(((fr, "fall rate"), (he, "hand error vs command (m)"))):
            ax = axes[row, col]
            ax.plot(it / 1000, y, color=CAT[i], marker=MK[i], ms=4, lw=1.6, label=f"seed {s}")
            ax.set_ylabel(lab, color=TEXT)
            ax.set_title(f"4 kg 50/50, {'standing' if cond.endswith('0.0') else 'walking 0.3 m/s'}", color=TEXT, fontsize=10, loc="left")
for ax in axes.flat:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
for ax in axes[1]:
    ax.set_xlabel("force-aware training iteration (k)", color=TEXT)
axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
fig.suptitle("H9 — every 500-it checkpoint, 256 envs, deterministic policy", color=TEXT, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(root / "fig_H9_checkpoint_curves.png", dpi=130)
json.dump(summary, open(root / "h9_summary.json", "w"), indent=1)
for k, v in summary.items():
    print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
