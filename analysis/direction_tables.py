"""Per-direction accuracy tables from the all-headings force sweeps (eval/wrench_sweep.py, 8 walking headings).

Pools seeds. For each walker: walking direction x force magnitude, force direction x magnitude, and walking direction x
force direction at one magnitude. Cells: upright %, along-command speed of upright envs (command 0.3 m/s), palm error
(mean over the hold window, cm), palm oscillation (std about the window mean, cm), sideways drift |v_perp|.

Conventions (heading frame): walking 0 = forward, 90 = left; force az 0 = forward (pulls the hands forward),
90 = left, el +90 = up (lifts the hands), -90 = down (a carried weight). Both hands get the same force.

    python analysis/direction_tables.py --runs wr3_bal_omni wr3_ctl_omni --md analysis/results/directions/directions.md
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["wr3_bal_omni", "wr3_ctl_omni"])
ap.add_argument("--md", default="analysis/results/directions/directions.md")
ap.add_argument("--mag", type=float, default=30.0)
A = ap.parse_args()

WALK = {0: "forward", 45: "fwd-left", 90: "left", 135: "back-left", 180: "back", 225: "back-right", 270: "right",
        315: "fwd-right"}
FAZ = {0: "fwd", 45: "fwd-left", 90: "left", 135: "back-left", 180: "back", 225: "back-right", 270: "right",
       315: "fwd-right"}


def load(run):
    fs = sorted(glob.glob(f"eval_out/wrench/{run}/seed*/wrench_walk_ff1_obs1_d0.json"))
    P = {}
    for f in fs:
        p = json.load(open(f))["per_env"]
        for k, v in p.items():
            P.setdefault(k, []).extend(v)
    return {k: np.array(v, float) for k, v in P.items()}, len(fs)


def fdir(az, el):
    if el == 90:
        return "up"
    if el == -90:
        return "down"
    pre = {30: "up-", -30: "down-", 0: ""}[int(el)]
    return pre + FAZ[int(az)]


def cell(P, m):
    n = int(m.sum())
    if n == 0:
        return "–"
    up = P["upright"][m].astype(bool)
    s = f"{100 * up.mean():.0f} %"
    if up.any():
        s += f" / {np.nanmean(P['v_par'][m][up]):.2f}"
    return s


def stats(P, m):
    up = P["upright"][m].astype(bool)
    if not up.any():
        return dict(n=int(m.sum()), up=0.0, v=np.nan, perp=np.nan, err=np.nan, osc=np.nan, p95=np.nan)
    return dict(n=int(m.sum()), up=100 * up.mean(), v=np.nanmean(P["v_par"][m][up]),
                perp=np.nanmean(np.abs(P["v_perp"][m][up])), err=np.nanmean(P["err_mean_cm"][m][up]),
                osc=np.nanmean(P["osc_std_cm"][m][up]), p95=np.nanmean(P["err_p95_cm"][m][up]))


out = ["# Per-direction accuracy (all-headings force sweeps)", "",
       "Fixed command 0.3 m/s in each walking direction; force per hand (both hands the same) held 5–13 s, "
       "metrics over that window. 'upright %' over all trials; speed, palm error and oscillation over the upright "
       "trials only. Heading frame: walking 0° = forward, 90° = left; a force 'left' pulls the hands to the "
       "robot's left; 'down' is a carried weight. Seeds pooled.", ""]
for run in A.runs:
    P, ns = load(run)
    if ns == 0:
        continue
    mags = sorted(set(P["mag"].tolist()))
    walks = sorted(set(P["cmd_dir"].tolist()))
    out += [f"## {run} ({ns} seeds, {len(P['mag'])} trials)", ""]
    # 1. walking direction x magnitude, all force directions pooled
    out += ["### Walking direction × force magnitude (all force directions pooled)", "",
            "Cell: upright % / along-command speed (m/s; command 0.3) · palm error mean (cm) · oscillation std (cm) · "
            "sideways drift (m/s)", "",
            "| walking | " + " | ".join(f"{m:g} N" for m in mags) + " |", "|---|" + "---|" * len(mags)]
    for w in walks:
        row = []
        for m in mags:
            s = stats(P, (P["cmd_dir"] == w) & (P["mag"] == m))
            row.append(f"{s['up']:.0f} % / {s['v']:.2f} · {s['err']:.1f} · {s['osc']:.1f} · {s['perp']:.2f}")
        out.append(f"| {WALK[int(w)]} | " + " | ".join(row) + " |")
    out.append("")
    # 2. force direction x magnitude, all walking directions pooled
    out += ["### Force direction × magnitude (all 8 walking directions pooled)", "",
            "Cell: upright % / along-command speed (m/s) · palm error (cm)", "",
            "| force on hands | " + " | ".join(f"{m:g} N" for m in mags if m > 0) + " |",
            "|---|" + "---|" * (len(mags) - 1)]
    dirs = sorted(set(zip(P["az"].tolist(), P["el"].tolist())), key=lambda x: (-x[1], x[0]))
    seen = set()
    for az, el in dirs:
        name = fdir(az, el)
        if name in seen:
            continue
        seen.add(name)
        row = []
        for m in mags:
            if m == 0:
                continue
            s = stats(P, (P["az"] == az) & (P["el"] == el) & (P["mag"] == m))
            row.append(f"{s['up']:.0f} % / {s['v']:.2f} · {s['err']:.1f}" if s["up"] > 0 else "0 %")
        out.append(f"| {name} | " + " | ".join(row) + " |")
    out.append("")
    # 3. walking direction x force direction at A.mag (upright %)
    hor = [(az, 0.0) for az in range(0, 360, 45)]
    cols = [(0.0, -90.0)] + [(az, -30.0) for az in (0, 90, 180, 270)] + hor + [(az, 30.0) for az in (0, 90, 180, 270)] + [(0.0, 90.0)]
    out += [f"### Walking direction × force direction at {A.mag:g} N per hand (upright %)", "",
            "| walking \\ force | " + " | ".join(fdir(a, e) for a, e in cols) + " |", "|---|" + "---|" * len(cols)]
    for w in walks:
        row = []
        for az, el in cols:
            m = (P["cmd_dir"] == w) & (P["mag"] == A.mag) & (P["el"] == el) & ((P["az"] == az) | (abs(el) == 90))
            s = stats(P, m)
            row.append(f"{s['up']:.0f}")
        out.append(f"| {WALK[int(w)]} | " + " | ".join(row) + " |")
    out.append("")
Path(A.md).parent.mkdir(parents=True, exist_ok=True)
Path(A.md).write_text("\n".join(out) + "\n")
print("\n".join(out))
