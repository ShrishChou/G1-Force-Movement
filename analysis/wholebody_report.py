#!/usr/bin/env python
"""Report for analysis/wholebody_force_limits.py: limit tables, figures, and the direction -> limit table used by
the palm-wrench curriculum. Usage: python analysis/wholebody_report.py [--in limits.json]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "analysis" / "results" / "wholebody_limits"
FIG = REPO / "docs" / "figures" / "wholebody_limits"
SETS = ("tip", "balance", "legs", "body")
NAMED = [  # (label, az, el)  force ON the hands, heading frame
    ("down (box weight)", 0, -90), ("up (lift / push up)", 0, 90),
    ("forward (pulled toward a trolley / door)", 0, 0), ("backward (pushing a trolley)", 180, 0),
    ("left", 90, 0), ("right", 270, 0),
    ("forward-down 45", 0, -45), ("backward-down 45", 180, -45), ("forward-up 45", 0, 45),
    ("backward-up 45", 180, 45), ("forward-left 45", 45, 0), ("backward-left 45", 135, 0),
]


def load(path):
    J = json.load(open(path))
    rows = {}
    for r in J["results"]:
        hand, az, el = r["key"].split("|")
        rows[(r["posture"], r["stance"], r["set"], hand, float(az), float(el))] = r
    return J["meta"], rows


def grid(meta):
    els = np.arange(-90, 90.1, meta["el_step"])
    azs = np.arange(0, 360, meta["az_step"])
    return azs, els


def value(rows, posture, stance, cset, hand, az, el):
    """Limit for one cell; 'walk' = worst foot (right-foot stance = left-foot stance mirrored, az -> -az)."""
    if abs(abs(el) - 90) < 1e-6:
        az = 0.0
    if stance == "stagger":   # either foot may lead: the better of the stance and its mirror image (az -> -az)
        a = rows.get((posture, "stagger", cset, hand, az, el))
        b = rows.get((posture, "stagger", cset, hand, (-az) % 360 if abs(abs(el) - 90) > 1e-6 else 0.0, el))
        if a is None or b is None:
            return np.nan, None
        return (a["s"], a) if a["s"] >= b["s"] else (b["s"], b)
    if stance == "walk":
        if hand == "both":
            a = rows.get((posture, "left", cset, hand, az, el))
            b = rows.get((posture, "left", cset, hand, (-az) % 360 if abs(abs(el) - 90) > 1e-6 else 0.0, el))
        else:
            a = rows.get((posture, "left", cset, hand, az, el))
            b = rows.get((posture, "right", cset, hand, az, el))
        if a is None or b is None:
            return np.nan, None
        return (a["s"], a) if a["s"] <= b["s"] else (b["s"], b)
    r = rows.get((posture, stance, cset, hand, az, el))
    return (np.nan, None) if r is None else (r["s"], r)


def table(rows, meta, posture, stance, cset, hand="both"):
    azs, els = grid(meta)
    L = np.full((len(els), len(azs)), np.nan)
    for i, el in enumerate(els):
        for j, az in enumerate(azs):
            L[i, j] = value(rows, posture, stance, cset, hand, float(az), float(el))[0]
    return azs, els, L


def reason(rows, posture, stance, az, el, hand="both"):
    s = {c: value(rows, posture, stance, c, hand, az, el)[0] for c in SETS}
    _, r = value(rows, posture, stance, "body", hand, az, el)
    body = s["body"]
    if r is None or not np.isfinite(body):
        return "n/a", s, r
    tol = 0.05 * max(abs(body), 5.0)
    if abs(s["tip"] - body) <= tol:
        why = "tipping (CoP at the foot edge)"
    elif abs(s["balance"] - body) <= tol:
        why = "foot slipping (friction 0.6)"
    elif abs(s["legs"] - body) <= tol:
        parts = {p: r.get(f"util_{p}", 0) for p in ("hip", "knee", "ankle")}
        p = max(parts, key=parts.get)
        why = f"leg torque ({r.get(f'worst_{p}', p)})"
    else:
        why = f"waist torque ({r.get('worst_waist', 'waist')})"
    return why, s, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(RES / "limits.json"))
    a = ap.parse_args()
    meta, rows = load(a.inp)
    global NAMED
    step = meta["az_step"]
    NAMED = [(lab if (round(az / step) * step) % 360 == az else f"{lab.split(' 45')[0]} {(round(az / step) * step) % 360:g}° az",
              (round(az / step) * step) % 360, el) for lab, az, el in NAMED]
    FIG.mkdir(parents=True, exist_ok=True)
    postures = sorted({k[0] for k in rows}, key=lambda p: ["carry", "low", "reach"].index(p))

    # ---- direction -> limit tables for the curriculum (walking = worst single-support foot, whole robot)
    for posture in postures:
        for stance in ("double", "walk"):
            azs, els, L = table(rows, meta, posture, stance, "body")
            if not np.isfinite(L).all():
                print(f"NOT writing limit_{posture}_{stance}.npz: {int((~np.isfinite(L)).sum())} missing cells")
                continue
            np.savez(RES / f"limit_{posture}_{stance}.npz", az=azs, el=els, limit=np.maximum(L, 0.0))

    # ---- summary markdown
    md = ["# Whole-body static hand-force limits (both hands, same force; N per hand)", "",
          f"μ = {meta['mu']}, torque limit = 100 % of the motor rating, arms not limiting (reported). "
          "Balance posture optimised per direction (pelvis shift/height/lean, feet planted). "
          "'stand' = double support; 'walk' = single support on the worse foot (static bound for the worst "
          "instant of a step).", ""]
    for posture in postures:
        md += [f"## Posture `{posture}` (hand target {json.dumps(meta['postures'][posture])} m, pelvis frame)", "",
               "| force on the hands | stand: limit | limited by | stand, staggered feet | walk: limit | limited by | walk: tip / slip / legs / +waist | "
               "CoM shift (walk, cm fwd / left) | pelvis pitch / roll (walk, deg) | arm torque needed (× rating, walk) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for label, az, el in NAMED:
            w1, s1, r1 = reason(rows, posture, "double", float(az), float(el))
            w2, s2, r2 = reason(rows, posture, "walk", float(az), float(el))
            if r2 is None:
                continue
            com = r2.get("com", [np.nan] * 3)
            x = r2["x"]
            stg = value(rows, posture, "stagger", "body", "both", float(az), float(el))[0]
            md.append(f"| {label} | {s1['body']:.0f} | {w1} | {stg:.0f} | **{s2['body']:.0f}** | {w2} | "
                      f"{s2['tip']:.0f} / {s2['balance']:.0f} / {s2['legs']:.0f} / {s2['body']:.0f} | "
                      f"{100 * com[0]:.1f} / {100 * com[1]:.1f} | {np.degrees(x[3]):.0f} / {np.degrees(x[4]):.0f} | "
                      f"{r2.get('util_arm', np.nan):.1f} ({r2.get('worst_arm', '')}) |")
        for stance in ("double", "walk"):
            azs, els, L = table(rows, meta, posture, stance, "body")
            i, j = np.unravel_index(np.nanargmin(L), L.shape)
            md.append("")
            md.append(f"- {stance}: weakest direction az {azs[j]:.0f}°, el {els[i]:.0f}° → {L[i, j]:.0f} N/hand; "
                      f"median over the sphere {np.nanmedian(L):.0f} N/hand; "
                      f"{100 * np.nanmean(L >= 20):.0f} % of directions ≥ 20 N, {100 * np.nanmean(L >= 40):.0f} % ≥ 40 N")
        md.append("")
    # one hand
    if any(k[3] == "right" for k in rows):
        md += ["## One hand only (right), posture `carry`, whole robot", "",
               "| force on the right hand | stand | walk (worse foot) |", "|---|---|---|"]
        for label, az, el in NAMED:
            s1 = value(rows, "carry", "double", "body", "right", float(az), float(el))[0]
            sl = value(rows, "carry", "left", "body", "right", float(az), float(el))[0]
            sr = value(rows, "carry", "right", "body", "right", float(az), float(el))[0]
            md.append(f"| {label} | {s1:.0f} | {min(sl, sr):.0f} |")
        md.append("")
    (RES / "summary.md").write_text("\n".join(md))
    print("\n".join(md))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vmax = 120
    fig, axs = plt.subplots(len(postures), 2, figsize=(12, 3.3 * len(postures)), squeeze=False)
    for i, posture in enumerate(postures):
        for j, stance in enumerate(("double", "walk")):
            azs, els, L = table(rows, meta, posture, stance, "body")
            ax = axs[i, j]
            A = np.concatenate([azs, [360]]); Lc = np.concatenate([L, L[:, :1]], axis=1)
            im = ax.pcolormesh(A, els, np.clip(Lc, 0, vmax), shading="gouraud", cmap="viridis", vmin=0, vmax=vmax)
            cs = ax.contour(A, els, Lc, levels=[10, 20, 40, 80], colors="w", linewidths=0.8)
            ax.clabel(cs, fmt="%d N", fontsize=7)
            for lab, az, el in [("box", 0, -90), ("push trolley", 180, 0), ("pull", 0, 0), ("lift", 0, 90)]:
                ax.plot(az, el, "o", mfc="none", mec="r"); ax.annotate(lab, (az, el), xytext=(4, 4),
                                                                       textcoords="offset points", color="r", fontsize=7)
            ax.set_title(f"{posture} — {'standing' if stance == 'double' else 'walking (single support, worse foot)'}",
                         fontsize=9)
            ax.set_xlabel("azimuth of the force on the hands (0 = forward, 90 = left, 180 = backward)", fontsize=8)
            ax.set_ylabel("elevation (−90 = down)", fontsize=8)
            ax.set_xticks(range(0, 361, 45)); ax.set_yticks(range(-90, 91, 30))
            fig.colorbar(im, ax=ax, label="N per hand")
    fig.suptitle("Largest force per hand the whole robot can hold (both hands, same force; best balance posture)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_limit_maps.png", dpi=140)
    plt.close(fig)

    # polar slices: horizontal plane and sagittal plane, carry posture, by constraint set
    fig = plt.figure(figsize=(12, 5.5))
    for k, stance in enumerate(("double", "walk")):
        ax = fig.add_subplot(1, 4, 2 * k + 1, projection="polar")
        azs, els, _ = table(rows, meta, "carry", stance, "body")
        for cset, col in zip(SETS, ("C0", "C1", "C2", "k")):
            v = [value(rows, "carry", stance, cset, "both", float(az), 0.0)[0] for az in azs]
            ax.plot(np.radians(np.r_[azs, azs[0]]), np.clip(np.r_[v, v[0]], 0, 300), color=col, label=cset)
        ax.set_title(f"horizontal plane, {('stand' if stance == 'double' else 'walk')}", fontsize=9)
        ax.set_theta_zero_location("N"); ax.set_theta_direction(1)
        ax.set_rlim(0, 300)
        if k == 0:
            ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.3, -0.25))
        ax = fig.add_subplot(1, 4, 2 * k + 2, projection="polar")
        for cset, col in zip(SETS, ("C0", "C1", "C2", "k")):
            th, v = [], []
            for el in els:                                   # forward half: az 0, el -90..90
                th.append(np.radians(el)); v.append(value(rows, "carry", stance, cset, "both", 0.0, float(el))[0])
            for el in els[::-1]:                             # backward half: az 180
                th.append(np.radians(180 - el)); v.append(value(rows, "carry", stance, cset, "both", 180.0, float(el))[0])
            ax.plot(th + th[:1], np.clip(v + v[:1], 0, 300), color=col)
        ax.set_title(f"vertical fwd/back plane, {('stand' if stance == 'double' else 'walk')}\n(0° = forward, 90° = up)",
                     fontsize=9)
        ax.set_rlim(0, 300)
    fig.suptitle("carry posture: limit per hand (N) by what is allowed to limit it — tip only / +friction / +leg "
                 "torque / +waist torque (whole robot)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_limit_slices.png", dpi=140)
    plt.close(fig)

    # bars: named directions, carry posture, per constraint set, stand vs walk
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, stance in zip(axs, ("double", "walk")):
        labels = [n[0].split(" (")[0] for n in NAMED]
        X = np.arange(len(NAMED))
        for k, cset in enumerate(SETS):
            v = [value(rows, "carry", stance, cset, "both", float(az), float(el))[0] for _, az, el in NAMED]
            ax.bar(X + (k - 1.5) * 0.2, np.clip(v, 0, 400), 0.2, label=cset)
        ax.set_xticks(X); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_title("standing" if stance == "double" else "walking (single support, worse foot)", fontsize=9)
        ax.axhline(20, color="grey", lw=0.6, ls=":")
        ax.set_ylabel("N per hand")
    axs[0].legend(fontsize=8)
    fig.suptitle("carry posture: which part of the body limits each task direction (bars = limit when only that "
                 "set of constraints applies; 'body' = whole robot)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_limit_parts.png", dpi=140)
    plt.close(fig)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
