#!/usr/bin/env python
"""Aggregate Part C evals across seeds -> markdown tables (mean ± std over seeds) + figures.

Layout read: <root>/<tag>/seed<k>/<GROUP>.json   (written by eval/baseline_eval.py)
Usage: python analysis/partc_aggregate.py <root> <tag> [--groups H1,H2,...]
Writes <root>/<tag>/summary_<GROUP>.md and figures under <root>/<tag>/fig_*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# reference palette (dataviz skill references/palette.md), fixed order, never cycled
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ_BLUE = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordinal: steps 250/400/550/700
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", "-", "--"]

SCALARS = ["fall_rate", "hand_err_mean", "hand_err_p95", "hand_err_peak_mean", "hand_err_vs_compliant_mean", "hand_err_z_mean",
           "q_arm_osc_rms", "q_arm_peak_hz", "act_arm_osc_rms", "act_arm_peak_hz", "arm_sat_frac",
           "wrist_pitch_util_mean", "arm_util_max_mean", "contact_switches_per_s", "base_h_mean",
           "vel_xy_err_mean", "applied_force_hand_mean", "force_delivery_err_max", "n_survivors"]


def load(root: Path, tag: str, group: str):
    per_seed = {}
    for d in sorted((root / tag).glob("seed*")):
        f = d / f"{group}.json"
        if f.exists():
            per_seed[d.name] = json.load(open(f))
    return per_seed


def table(per_seed: dict, metrics=SCALARS):
    conds = [r["cond"] for r in next(iter(per_seed.values()))["results"]]
    agg = {}
    for c in conds:
        agg[c] = {}
        for m in metrics:
            vals = [next(r for r in s["results"] if r["cond"] == c).get(m) for s in per_seed.values()]
            vals = np.array([np.nan if v is None else v for v in vals], float)
            agg[c][m] = (float(np.nanmean(vals)), float(np.nanstd(vals)), int(np.isfinite(vals).sum()))
    return conds, agg


def md(conds, agg, metrics, title):
    L = [f"### {title}", "", "| cond | n seeds | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for c in conds:
        n = max(agg[c][m][2] for m in metrics)
        L.append(f"| {c} | {n} | " + " | ".join(
            (f"{agg[c][m][0]:.3f} ± {agg[c][m][1]:.3f}" if np.isfinite(agg[c][m][0]) else "—") for m in metrics) + " |")
    return "\n".join(L)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def fig_h7(per_seed, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds, agg = table(per_seed)
    series = [("stand, 50/50", 0.0, 0.5), ("stand, 70/30", 0.0, 0.7), ("walk 0.3 m/s, 50/50", 0.3, 0.5),
              ("walk 0.3 m/s, 70/30", 0.3, 0.7)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (m, lab) in zip(axes, [("hand_err_mean", "hand error vs command (m)"), ("q_arm_osc_rms", "arm oscillation RMS >0.5 Hz (rad)"),
                                   ("fall_rate", "fall rate")]):
        for i, (name, vx, sp) in enumerate(series):
            xs, ys, es = [], [], []
            for kg in (0, 1, 2, 4, 6, 8):
                c = f"m{kg}_s{int((0.5 if kg == 0 else sp) * 100)}_v{vx}"
                if c in agg:
                    xs.append(kg); ys.append(agg[c][m][0]); es.append(agg[c][m][1])
            ax.errorbar(xs, ys, yerr=es, color=CAT[i], marker=MARKERS[i], ms=6, lw=2, ls=STYLES[i], capsize=3, label=name)
        ax.set_xlabel("total payload (kg, force field at wrist CoM)")
        ax.set_title(lab, color=TEXT, fontsize=10, loc="left")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle(f"H7 weight sweep — mean ± std over {len(per_seed)} seeds", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_h3(per_seed, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, d in enumerate((0, 1)):
        for row, key in enumerate(("q_arm", "act_arm")):
            ax = axes[row, col]
            for i, f in enumerate((0, 10, 20, 30)):
                c = f"F{f}_d{d}"
                specs = []
                for s in per_seed.values():
                    r = next(r for r in s["results"] if r["cond"] == c)
                    sp = r.get(f"{key}_spectrum")
                    if sp:
                        specs.append((np.array(sp["hz"]), np.array(sp["power"])))
                if not specs:
                    continue
                hz = specs[0][0]
                P = np.mean([p for _, p in specs], axis=0)
                ax.semilogy(hz[1:], P[1:], color=SEQ_BLUE[i], lw=2, label=f"{f} N/hand")
            ax.set_title(f"{'arm joint positions' if key == 'q_arm' else 'arm actions'} — action delay {20 * d} ms",
                         color=TEXT, fontsize=10, loc="left")
            ax.axvspan(1.29, 1.7, color="#efefef", zorder=0)
            ax.set_xlim(0, 25)
            _style(ax)
            if row == 1:
                ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("power (sum over 14 joints)")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("H3 spectra (standing, constant vertical hand load; shaded = arm PD shoulder modes 1.3–1.7 Hz, ζ≈0.3)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_h2(dec_json: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    agg = json.load(open(dec_json))
    levels = sorted(agg, key=float)
    comps = [("total", "total"), ("policy_target", "policy target posture"), ("waist", "waist / torso"),
             ("arm_sag", "arm PD sag")]
    x = np.arange(len(levels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (k, lab) in enumerate(comps):
        ax.bar(x + (i - 1.5) * w, [agg[l][k][0] for l in levels], w - 0.02, yerr=[agg[l][k][1] for l in levels],
               color=CAT[i], label=lab, capsize=2, edgecolor="white", linewidth=1)
    ax.set_xticks(x, [f"{l} N/hand" for l in levels])
    ax.set_ylabel("mean |error component| (m)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=2)
    ax.set_title("H2 hand-error decomposition (vector split; norms do not add)", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("tag")
    ap.add_argument("--groups", default="H1,H2,H3,H6,H7,H8")
    a = ap.parse_args()
    root = Path(a.root)
    for g in a.groups.split(","):
        ps = load(root, a.tag, g)
        if not ps:
            print(f"[{g}] no results"); continue
        conds, agg = table(ps)
        txt = md(conds, agg, SCALARS, f"{g} ({a.tag}; seeds: {', '.join(ps)})")
        (root / a.tag / f"summary_{g}.md").write_text(txt)
        print(txt, "\n")
        if g == "H7":
            fig_h7(ps, root / a.tag / "fig_H7_weight_sweep.png")
        if g == "H3":
            fig_h3(ps, root / a.tag / "fig_H3_spectra.png")
    dec = root / a.tag / "H2_decomposition.json"
    if dec.exists():
        fig_h2(dec, root / a.tag / "fig_H2_decomposition.png")


if __name__ == "__main__":
    main()
