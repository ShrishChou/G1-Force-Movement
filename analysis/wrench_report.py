#!/usr/bin/env python
"""Aggregate eval/wrench_sweep.py outputs (several seeds / policies) and compare with the static limits.

Usage: python analysis/wrench_report.py --run NAME=glob_of_jsons [--run ...] --out-md path --fig-prefix name
A direction's "held" limit = the largest tested magnitude at which, pooled over seeds and trials, >= 90 % stay
upright AND the mean palm error over the hold is <= 2 cm AND (walk) mean forward speed >= 0.2 m/s; "upright" limit
= largest magnitude with >= 90 % upright. Magnitudes above a failure count as failures (monotone envelope).
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "docs" / "figures" / "wholebody_limits"
RES = REPO / "analysis" / "results" / "wholebody_limits"
NAMED = [("down", 0, -90), ("up", 0, 90), ("forward", 0, 0), ("backward", 180, 0), ("left", 90, 0),
         ("right", 270, 0), ("fwd-down 30", 0, -30), ("back-down 30", 180, -30), ("back-up 30", 180, 30),
         ("fwd-up 30", 0, 30), ("fwd-left", 45, 0), ("back-left", 135, 0)]


def pool(files):
    cells = defaultdict(lambda: defaultdict(list))
    mode = None
    for f in files:
        J = json.load(open(f))
        mode = J["meta"]["mode"]
        P = J["per_env"]
        for i in range(len(P["az"])):
            key = (P["az"][i] % 360 if abs(abs(P["el"][i]) - 90) > 1e-6 else 0.0, P["el"][i], P["mag"][i])
            for k in ("upright", "err_mean_cm", "err_p95_cm", "t_in_2cm", "osc_std_cm", "osc_vel_cms", "onset_peak_cm",
                      "vx", "pitch_deg", "roll_deg", "dcom_x_cm", "dcom_y_cm", "ff_util"):
                cells[key][k].append(P[k][i])
    agg = {}
    for key, d in cells.items():
        up = np.array(d["upright"], bool)
        a = {"n": len(up), "upright": float(up.mean())}
        for k, v in d.items():
            if k == "upright":
                continue
            v = np.array(v, float)
            a[k] = float(np.nanmean(v[up])) if up.any() else float("nan")
        agg[key] = a
    return mode, agg


def limits(agg, mode):
    dirs = sorted({(k[0], k[1]) for k in agg})
    out = {}
    for dz in dirs:
        mags = sorted(k[2] for k in agg if (k[0], k[1]) == dz)
        held = upr = 0.0
        ok_h = ok_u = True
        for m in mags:
            a = agg[(dz[0], dz[1], m)]
            ok_u = ok_u and a["upright"] >= 0.9
            ok_h = ok_h and ok_u and a["err_mean_cm"] <= 2.0 and (mode == "stand" or a["vx"] >= 0.2)
            if ok_u:
                upr = m
            if ok_h:
                held = m
        out[dz] = (held, upr, mags[-1])
    return out


def static_lookup(mode, posture="carry"):
    p = RES / f"limit_{posture}_{'walk' if mode == 'walk' else 'double'}.npz"
    if not p.exists():
        return None
    z = np.load(p)

    def f(az, el):
        i = int(np.argmin(np.abs(z["el"] - el)))
        j = int(np.argmin(np.abs(((z["az"] - az) + 180) % 360 - 180)))
        return float(z["limit"][i, j])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=glob")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--fig-prefix", default="fig_sweep")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    runs = []
    for r in a.run:
        name, g = r.split("=", 1)
        files = sorted(glob.glob(g))
        if not files:
            print("no files for", r)
            continue
        mode, agg = pool(files)
        runs.append((name, mode, agg, limits(agg, mode), len(files)))
    md = ["# Palm-force sweep: what the walker holds, by direction", "",
          "Force per hand, both hands the same vector (heading frame, force ON the hand), ramped in over 1 s and held "
          "9 s. 'held' = ≥ 90 % upright, mean palm error ≤ 2 cm" + " and ≥ 0.2 m/s forward (walk)" +
          "; 'upright' = ≥ 90 % upright. Static = the whole-robot static limit for the same direction "
          "(analysis/wholebody_force_limits.py; walk = single support).", ""]
    for name, mode, agg, lim, nf in runs:
        st = static_lookup(mode)
        md += [f"## {name} ({mode}, {nf} seed files)", "",
               "| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |",
               "|---|---|---|---|---|---|"]
        for lab, az, el in NAMED:
            k = (float(az) % 360 if abs(el) != 90 else 0.0, float(el))
            if k not in lim:
                continue
            h, u, top = lim[k]

            def cell(m):
                c = agg.get((k[0], k[1], float(m)))
                if c is None:
                    return "–"
                return (f"{c['upright']:.0%} up, {c['err_mean_cm']:.1f} cm / {c['osc_std_cm']:.1f} cm / "
                        f"{c['vx']:+.2f} / {c['pitch_deg']:+.0f}° / {c['dcom_x_cm']:+.1f} cm")
            sl = f"{st(k[0], k[1]):.0f}" if st else "–"
            md.append(f"| {lab} | {h:g}{'+' if h == top else ''} | {u:g}{'+' if u == top else ''} | {sl} | {cell(30)} | {cell(60)} |")
        H = np.array([v[0] for v in lim.values()]); U = np.array([v[1] for v in lim.values()])
        md += ["", f"- over all {len(lim)} directions: held median {np.median(H):g} N (min {H.min():g}), "
               f"upright median {np.median(U):g} N (min {U.min():g})", ""]
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_md).write_text("\n".join(md))
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # curves vs magnitude for named directions, one column per run
    keys = ("upright", "err_mean_cm", "osc_std_cm", "vx")
    ylab = ("fraction upright", "palm error (cm)", "palm oscillation std (cm)", "forward speed (m/s)")
    fig, axs = plt.subplots(len(keys), len(runs), figsize=(4.6 * len(runs), 11), squeeze=False)
    for j, (name, mode, agg, lim, nf) in enumerate(runs):
        for i, k in enumerate(keys):
            ax = axs[i, j]
            for lab, az, el in NAMED[:8]:
                kk = (float(az) % 360 if abs(el) != 90 else 0.0, float(el))
                ms = sorted(m for (x, y, m) in agg if (x, y) == kk)
                if not ms:
                    continue
                ax.plot(ms, [agg[(kk[0], kk[1], m)][k] for m in ms], "o-", ms=3, label=lab)
            ax.set_ylabel(ylab[i], fontsize=8)
            if i == 0:
                ax.set_title(f"{name} ({mode})", fontsize=9)
            if i == len(keys) - 1:
                ax.set_xlabel("force per hand (N)")
            if k == "err_mean_cm":
                ax.axhline(2, color="grey", ls=":", lw=0.7); ax.set_ylim(0, 10)
            if k == "osc_std_cm":
                ax.set_ylim(0, 5)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"{a.fig_prefix}_curves.png", dpi=130)
    plt.close(fig)
    # held / upright / static maps
    fig, axs = plt.subplots(len(runs), 3, figsize=(15, 3.2 * len(runs)), squeeze=False)
    for j, (name, mode, agg, lim, nf) in enumerate(runs):
        azs = sorted({d[0] for d in lim if abs(d[1]) != 90}); els = sorted({d[1] for d in lim})
        st = static_lookup(mode)
        for c, (title, f) in enumerate((("held (upright, ≤2 cm, walking)", lambda d: lim[d][0]),
                                        ("upright only", lambda d: lim[d][1]),
                                        ("static whole-body limit", (lambda d: st(*d)) if st else None))):
            ax = axs[j, c]
            if f is None:
                continue
            M = np.full((len(els), len(azs)), np.nan)
            for ii, el in enumerate(els):
                for jj, az in enumerate(azs):
                    d = (0.0, el) if abs(el) == 90 else (az, el)
                    if d in lim:
                        M[ii, jj] = f(d)
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100,
                           extent=[-0.5 * (azs[1] - azs[0]), azs[-1] + 0.5 * (azs[1] - azs[0]), els[0] - 15, els[-1] + 15])
            for ii, el in enumerate(els):
                for jj, az in enumerate(azs):
                    if np.isfinite(M[ii, jj]):
                        ax.text(az, el, f"{M[ii, jj]:.0f}", ha="center", va="center", fontsize=6, color="w")
            ax.set_title(f"{name}: {title}", fontsize=8)
            ax.set_xlabel("azimuth (0 fwd, 90 left, 180 back)", fontsize=7); ax.set_ylabel("elevation (−90 down)", fontsize=7)
            fig.colorbar(im, ax=ax, label="N per hand")
    fig.tight_layout()
    fig.savefig(FIG / f"{a.fig_prefix}_maps.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
