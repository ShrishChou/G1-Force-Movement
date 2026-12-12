#!/usr/bin/env python
"""Report for the full-sphere ramp-to-failure maps (eval/sphere_sweep.py; EXPERIMENT_LOG §8.7).

Questions answered, per policy (all seeds x trials pooled as replicates):
  1. Capacity per walking condition (stand, 8 walking directions): fall force, hand-error forces, stall force,
     against the whole-body static limit (stand = double support, walk = single support).
  2. Where it fails: are the weak directions isolated (discrete) or connected regions (continuous)?
     - weak cell = mean fall capacity below --weak N; connected components on the sphere grid neighbour graph;
     - isolated dip = cell more than max(10 N, 3 standard errors) below the median of its neighbours;
     - smoothness = Moran's I of the capacity field and the neighbour-contrast variance against the replicate noise;
     - reproducibility = fraction of replicates in which each weak cell is weak.
  3. Walking direction: main effect of the walking direction, and whether the remaining (interaction) pattern is
     organised by the force direction relative to the walking direction.
  4. Hand constraint: at 10-40 N, absolute (each palm) vs common-mode (midpoint) vs relative (left minus right)
     vs separation error, and the force at which each criterion first fails.

Usage: python analysis/sphere_report.py --run NAME=glob [--run ...] --out-md <file> [--fig-dir <dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LIM = REPO / "analysis" / "results" / "wholebody_limits"
WALK_NAMES = {-1.0: "stand", 0.0: "fwd", 45.0: "fwd-left", 90.0: "left", 135.0: "back-left", 180.0: "back",
              225.0: "back-right", 270.0: "right", 315.0: "fwd-right"}


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def static_limit(az, el, kind):
    d = np.load(LIM / f"limit_carry_{kind}.npz")
    A, E, L = d["az"], d["el"], d["limit"]                       # (13 el, 12 az), az 0..330
    A2 = np.concatenate([A, [360.0]])
    L2 = np.concatenate([L, L[:, :1]], 1)
    az = np.mod(az, 360.0)
    i = np.clip(np.searchsorted(E, el) - 1, 0, len(E) - 2)
    j = np.clip(np.searchsorted(A2, az) - 1, 0, len(A2) - 2)
    te = (el - E[i]) / (E[i + 1] - E[i])
    ta = (az - A2[j]) / (A2[j + 1] - A2[j])
    return ((1 - te) * ((1 - ta) * L2[i, j] + ta * L2[i, j + 1]) + te * ((1 - ta) * L2[i + 1, j] + ta * L2[i + 1, j + 1]))


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    D = [json.load(open(f)) for f in files]
    c = D[0]["cells"]
    for d in D[1:]:
        assert d["cells"] == c, "grids differ between files"
    first = {k: np.concatenate([np.array(d["first"][k]) for d in D], 0) for k in D[0]["first"]}   # (R, N)
    snap = {k: np.concatenate([np.array(d["snap"][k]) for d in D], 0) for k in D[0]["snap"]}       # (R, N, S)
    return {"az": np.array(c["az"]), "el": np.array(c["el"]), "walk": np.array(c["walk"]), "first": first,
            "snap": snap, "snaps": D[0]["meta"]["snaps"], "big": D[0]["meta"]["big"], "files": len(files),
            "R": first["fall"].shape[0], "fmax": D[0]["meta"]["fmax"]}


def neighbours(az, el, step):
    u = unit(az, el)
    ang = np.degrees(np.arccos(np.clip(u @ u.T, -1, 1)))
    nb = (ang < 1.6 * step) & (ang > 1e-6)
    return nb


def components(mask, nb):
    idx = np.where(mask)[0]
    seen, comps = set(), []
    for s in idx:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in np.where(nb[v] & mask)[0]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        comps.append(comp)
    return sorted(comps, key=len, reverse=True)


def morans_i(x, nb):
    z = x - x.mean()
    W = nb.astype(float)
    return len(x) / W.sum() * (z @ W @ z) / (z @ z + 1e-12)


def fmt_dir(az, el):
    if el <= -89:
        return "down"
    if el >= 89:
        return "up"
    return f"az {az:.0f}°, el {el:+.0f}°"


def describe_comp(comp, az, el, area):
    u = unit(az[comp], el[comp]).mean(0)
    u /= np.linalg.norm(u) + 1e-12
    caz, cel = np.degrees(np.arctan2(u[1], u[0])) % 360, np.degrees(np.arcsin(np.clip(u[2], -1, 1)))
    return f"{len(comp)} cells ({100 * area * len(comp):.0f} % of the sphere), centred {fmt_dir(caz, cel)}"


def analyse(name, X, weak, lines, fig_dir):
    az, el, walk, F, R = X["az"], X["el"], X["walk"], X["first"], X["R"]
    big = X["big"]
    walks = sorted(set(walk.tolist()))
    dirs_mask = walk == walks[0]
    nd = int(dirs_mask.sum())
    step = 15.0
    nb = neighbours(az[dirs_mask], el[dirs_mask], step)
    area = 1.0 / nd
    cap = {k: np.where(v >= big, X["fmax"], v) for k, v in F.items()}  # censor "never" at fmax
    mean = {k: v.mean(0) for k, v in cap.items()}
    se = {k: v.std(0, ddof=1) / np.sqrt(R) if R > 1 else np.zeros(v.shape[1]) for k, v in cap.items()}
    lines.append(f"## {name} ({X['files']} files, {R} replicates per cell, {nd} force directions x {len(walks)} "
                 f"walking conditions)\n")
    # 1. capacity per walking condition
    lines.append("### 1. Capacity per walking condition (N per hand, median over force directions)\n")
    lines.append("| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | "
                 "stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    per_walk = {}
    for w in walks:
        m = walk == w
        kind = "double" if w < 0 else "walk"
        sl = static_limit(az[m], el[m], kind)
        fall = mean["fall"][m]
        per_walk[w] = fall
        st = "–" if w < 0 else f"{np.median(mean['stall'][m]):.0f}"
        lines.append(f"| {WALK_NAMES.get(w, w)} | {np.median(fall):.0f} | {np.median(mean['abs2'][m]):.0f} | "
                     f"{np.median(mean['abs5'][m]):.0f} | {np.median(mean['sep1'][m]):.0f} | "
                     f"{np.median(mean['com5'][m]):.0f} | {st} | {np.median(sl):.0f} | "
                     f"{np.median(fall / np.maximum(sl, 1)):.2f} | "
                     f"{100 * (fall >= 20).mean():.0f} / {100 * (fall >= 30).mean():.0f} / {100 * (fall >= 40).mean():.0f} % |")
    lines.append("")
    # 2. discrete vs continuous
    lines.append(f"### 2. Where it fails: weak = mean fall capacity < {weak:.0f} N\n")
    lines.append("| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | "
                 "neighbour contrast / noise | weak in ≥ 75 % of replicates |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for w in walks:
        m = np.where(walk == w)[0]
        x, s = mean["fall"][m], se["fall"][m]
        wk = x < weak
        comps = components(wk, nb)
        nbmed = np.array([np.median(x[nb[i]]) for i in range(nd)])
        dips = np.where(x < nbmed - np.maximum(10.0, 3 * s))[0]
        contrast = x - np.array([x[nb[i]].mean() for i in range(nd)])
        noise = np.mean(s ** 2) * (1 + 1 / max(nb.sum(1).mean(), 1))
        ratio = np.var(contrast) / max(noise, 1e-9) if R > 1 else float("nan")
        rep = (cap["fall"][:, m] < weak).mean(0)
        stable = (rep[wk] >= 0.75).mean() if wk.any() else float("nan")
        reg = "; ".join(describe_comp(c, az[m], el[m], area) for c in comps[:3]) or "none"
        if len(comps) > 3:
            reg += f"; +{len(comps) - 3} more"
        lines.append(f"| {WALK_NAMES.get(w, w)} | {wk.sum()} ({100 * wk.mean():.0f} %) | {reg} | "
                     f"{sum(len(c) == 1 for c in comps)} | {len(dips)}"
                     f"{' (' + ', '.join(fmt_dir(az[m][i], el[m][i]) for i in dips[:4]) + ')' if len(dips) else ''} | "
                     f"{morans_i(x, nb):.2f} | {ratio:.1f} | {100 * stable:.0f} % |")
    lines.append("")
    lines.append("Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. "
                 "Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone "
                 "would give; ≫ 1 means real sharp features.\n")
    # 3. walking direction
    walk_dirs = [w for w in walks if w >= 0]
    if len(walk_dirs) >= 2:
        lines.append("### 3. Walking direction\n")
        Cm = np.stack([mean["fall"][walk == w] for w in walk_dirs], 1)          # (nd, nw)
        azd, eld = az[walk == walk_dirs[0]], el[walk == walk_dirs[0]]
        g = Cm.mean()
        body = Cm.mean(1, keepdims=True) - g
        wk_eff = Cm.mean(0, keepdims=True) - g
        resid = Cm - g - body - wk_eff
        tot = ((Cm - g) ** 2).sum()
        lines.append("| walking | mean fall capacity over all force directions | vs average |")
        lines.append("|---|---|---|")
        for j, w in enumerate(walk_dirs):
            lines.append(f"| {WALK_NAMES.get(w, w)} | {Cm[:, j].mean():.1f} | {wk_eff[0, j]:+.1f} |")
        lines.append("")
        # interaction organised by force direction relative to the walking direction?
        rel_az = np.mod(azd[:, None] - np.array(walk_dirs)[None], 360)
        bins = (np.round(rel_az / 45) % 8).astype(int) * 100 + np.round((eld[:, None] + 90) / 30).astype(int)
        bins = np.broadcast_to(bins, resid.shape)
        ss_rel = sum(resid[bins == b].mean() ** 2 * (bins == b).sum() for b in np.unique(bins))
        lines.append(f"- Variance of the fall capacity over (force direction x walking direction): force direction "
                     f"(body frame) {100 * (body ** 2).sum() * len(walk_dirs) / tot:.0f} %, walking direction "
                     f"{100 * (wk_eff ** 2).sum() * nd / tot:.0f} %, interaction {100 * (resid ** 2).sum() / tot:.0f} %, "
                     f"of which {100 * ss_rel / max((resid ** 2).sum(), 1e-9):.0f} % is explained by the force "
                     f"direction relative to the walking direction (45° x 30° bins).")
        # mean interaction by relative horizontal direction, near-horizontal forces only
        hz = np.abs(eld) <= 30
        rows = []
        for r8 in range(8):
            sel = (np.round(rel_az / 45) % 8 == r8) & hz[:, None]
            rows.append(f"{r8 * 45}°: {Cm[sel].mean():.1f}")
        lines.append("- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the "
                     "walking direction (0° = force pulls the hands along the walking direction, 180° = against it): "
                     + ", ".join(rows) + ".")
        worst = np.unravel_index(np.argsort(Cm, axis=None)[:5], Cm.shape)
        lines.append("- Lowest cells: " + "; ".join(
            f"walk {WALK_NAMES.get(walk_dirs[j], walk_dirs[j])} + force {fmt_dir(azd[i], eld[i])} → {Cm[i, j]:.0f} N"
            for i, j in zip(*worst)) + ".\n")
    # 4. hand constraint
    lines.append("### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)\n")
    sn = X["snaps"]
    lines.append("| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | "
                 "separation change | common-mode share of the error |")
    lines.append("|---|---|---|---|---|---|---|")
    S = X["snap"]
    for j, f in enumerate(sn):
        a = S["abs"][:, :, j]
        ok = np.isfinite(a)
        if not ok.any():
            continue
        cm, rl, sp = S["com"][:, :, j][ok], S["rel"][:, :, j][ok], S["sep"][:, :, j][ok]
        lines.append(f"| {f:.0f} N | {100 * ok.mean():.0f} % | {100 * np.median(a[ok]):.1f} cm "
                     f"(p90 {100 * np.percentile(a[ok], 90):.1f}) | {100 * np.median(cm):.1f} cm | "
                     f"{100 * np.median(rl):.1f} cm (p90 {100 * np.percentile(rl, 90):.1f}) | "
                     f"{100 * np.median(sp):.1f} cm (p90 {100 * np.percentile(sp, 90):.1f}) | "
                     f"{100 * np.median(cm / np.maximum(a[ok], 1e-6)):.0f} % |")
    lines.append("")
    gain_sep = np.median(mean["sep1"] - mean["abs2"])
    lines.append(f"- First failure, median over all cells: palm error > 2 cm at {np.median(mean['abs2']):.0f} N, "
                 f"> 5 cm at {np.median(mean['abs5']):.0f} N; separation change > 1 cm at "
                 f"{np.median(mean['sep1']):.0f} N, > 2 cm at {np.median(mean['sep2']):.0f} N; left−right vector "
                 f"> 2 cm at {np.median(mean['rel2']):.0f} N; midpoint > 5 cm at {np.median(mean['com5']):.0f} N; "
                 f"fall at {np.median(mean['fall']):.0f} N.")
    lines.append(f"- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until "
                 f"later: {100 * (mean['sep1'] > mean['abs2'] + 2).mean():.0f} % (median extra force {gain_sep:.0f} N). "
                 f"Cells where the fall comes before the palm error passes 2 cm: "
                 f"{100 * (mean['fall'] <= mean['abs2'] + 1e-6).mean():.0f} %.\n")
    if fig_dir:
        figure(name, X, mean["fall"], walks, fig_dir, "fall", "fall capacity, N per hand")
        rat = mean["fall"].copy()
        for w in walks:
            m = walk == w
            rat[m] = mean["fall"][m] / np.maximum(static_limit(az[m], el[m], "double" if w < 0 else "walk"), 1)
        figure(name, X, np.minimum(rat, 1.5), walks, fig_dir, "ratio", "fall capacity / static limit")


def figure(name, X, val, walks, fig_dir, tag, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    order = [-1.0, 135.0, 90.0, 45.0, 180.0, 0.0, 225.0, 270.0, 315.0]     # stand centre-left; compass-like layout
    pos = {135.0: (0, 0), 90.0: (0, 1), 45.0: (0, 2), 180.0: (1, 0), -1.0: (1, 1), 0.0: (1, 2),
           225.0: (2, 0), 270.0: (2, 1), 315.0: (2, 2)}
    fig, ax = plt.subplots(3, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    vmax = np.nanpercentile(val, 98)
    for w in order:
        if w not in walks:
            continue
        a = ax[pos[w]]
        m = X["walk"] == w
        sc = a.scatter(np.mod(X["az"][m] + 180, 360) - 180, X["el"][m], c=val[m], cmap=cmap, vmin=0, vmax=vmax,
                       s=70, marker="s", linewidths=0)
        a.set_title(f"walk {WALK_NAMES[w]}" if w >= 0 else "stand", fontsize=10, color="#333333")
        a.set_xticks([-180, -90, 0, 90, 180])
        a.set_yticks([-90, -45, 0, 45, 90])
        a.tick_params(colors="#666666", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#cccccc")
        a.grid(color="#eeeeee", lw=0.6)
        a.set_axisbelow(True)
    for i in range(3):
        ax[i, 0].set_ylabel("force elevation (°)", fontsize=9, color="#333333")
        ax[2, i].set_xlabel("force azimuth (°, 0 fwd, 90 left)", fontsize=9, color="#333333")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label(label, color="#333333")
    fig.suptitle(f"{name}: {label} by force direction, per walking condition (heading frame)", color="#333333")
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    p = Path(fig_dir) / f"sphere_{name}_{tag}.png"
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=glob of sphere.json files")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--fig-dir", default="")
    ap.add_argument("--weak", type=float, default=20.0)
    A = ap.parse_args()
    lines = ["# Full-sphere force capacity (ramp to failure)\n",
             "Both palms get the same force (heading frame, force ON the hand), ramped from 0 at "
             "2 N/s per hand while the robot stands or walks at 0.3 m/s in one of 8 directions; hand targets fixed "
             "(carry). Capacity = per-hand force when the failure first happens; never = censored at the ramp "
             "maximum. Static limit = whole-body static limit (analysis/wholebody_force_limits.py, carry posture; "
             "stand = double support, walk = single support).\n"]
    for spec in A.run:
        name, pat = spec.split("=", 1)
        X = load(pat)
        if X is None:
            lines.append(f"## {name}: no files\n")
            continue
        analyse(name, X, A.weak, lines, A.fig_dir)
    Path(A.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out_md).write_text("\n".join(lines))
    print(f"wrote {A.out_md}")


if __name__ == "__main__":
    main()
