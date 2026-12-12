#!/usr/bin/env python
"""Fall hazard by condition (EXPERIMENT_LOG §8.4), from eval/fall_diag.py windows.

Conditions are read 0.5 s before the fall (index -25 of the 1 s window; the last ~0.3 s is the fall itself) and
compared with ordinary moments (the last step of randomly sampled non-fall windows):
hazard ratio = P(condition | fall) / P(condition | ordinary moment). Heading = mean foot yaw (forces are stored in
the world frame). Usage: python analysis/fall_hazard.py eval_out/falls/seed*/falls_rho0.4_*.npz
"""
from __future__ import annotations

import json
import sys

import numpy as np

COL = dict(com=slice(0, 3), hp=slice(3, 9), fw=slice(9, 15), fp=slice(15, 19), fyaw=slice(19, 21), cont=slice(21, 23),
           vh=slice(23, 25), cmd=slice(25, 28), tu=28, slip=slice(29, 31), jump=31, frac=slice(32, 34))


def feats(x):
    """x: (n, F) one time step per window -> dict of per-window features."""
    yaw = np.arctan2(np.sin(x[:, COL["fyaw"]]).mean(1), np.cos(x[:, COL["fyaw"]]).mean(1))
    f = x[:, COL["fw"]].reshape(-1, 2, 3).sum(1) / 2                  # mean force per hand (world)
    c, s = np.cos(yaw), np.sin(yaw)
    fh = np.stack([c * f[:, 0] + s * f[:, 1], -s * f[:, 0] + c * f[:, 1], f[:, 2]], -1)
    mag = np.linalg.norm(x[:, COL["fw"]].reshape(-1, 2, 3), axis=-1).max(1)
    el = np.degrees(np.arctan2(fh[:, 2], np.linalg.norm(fh[:, :2], axis=-1) + 1e-9))
    az = np.degrees(np.arctan2(fh[:, 1], fh[:, 0])) % 360
    cmd = x[:, COL["cmd"]]
    sp = np.linalg.norm(cmd[:, :2], axis=-1)
    # angle between the horizontal force and the commanded walking direction (0 = force pushes along the walk)
    rel = np.degrees(np.arctan2(fh[:, 1], fh[:, 0]) - np.arctan2(cmd[:, 1], cmd[:, 0]))
    rel = (rel + 180) % 360 - 180
    hmag = np.linalg.norm(fh[:, :2], axis=-1)
    return dict(mag=mag, el=el, az=az, sp=sp, cmdx=cmd[:, 0], cmdy=cmd[:, 1], wz=cmd[:, 2], rel=rel, hmag=hmag,
                frac=x[:, COL["frac"]].max(1), slip=x[:, COL["slip"]].max(1), tu=x[:, COL["tu"]],
                onefoot=(x[:, COL["cont"]].sum(1) < 1.5))


def table(name, ff, fs, edges, key, fmt="{:g}"):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pf = ((ff[key] >= lo) & (ff[key] < hi)).mean()
        ps = ((fs[key] >= lo) & (fs[key] < hi)).mean()
        out.append((f"[{fmt.format(lo)}, {fmt.format(hi)})", pf, ps, pf / ps if ps > 0 else np.nan))
    print(f"\n{name}")
    print("  bin                  share of falls   share of ordinary moments   hazard ratio")
    for b, pf, ps, hr in out:
        print(f"  {b:20s} {pf:8.2f}          {ps:8.2f}                {hr:6.2f}")


def main(paths):
    F, S = [], []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        if len(z["falls"]):
            F.append(z["falls"][:, -25])
        S.append(z["samples"][:, -1])
        print(p, json.loads(str(z["meta"]))["rho"], "falls", len(z["falls"]), "samples", len(z["samples"]))
    ff, fs = feats(np.concatenate(F)), feats(np.concatenate(S))
    table("force per hand (N, max of the two hands)", ff, fs, [0, 5, 10, 20, 30, 45, 200], "mag")
    table("force as a fraction of its direction's static limit", ff, fs, [0, 0.1, 0.2, 0.3, 0.4, 0.6, 5], "frac")
    sel_f, sel_s = ff["mag"] > 5, fs["mag"] > 5
    sub = lambda d, m: {k: v[m] for k, v in d.items()}
    table("force elevation (deg; forces > 5 N)", sub(ff, sel_f), sub(fs, sel_s), [-90.1, -60, -30, -10, 10, 30, 60, 90.1], "el")
    table("force azimuth in the heading frame (deg; 0 = forward/pull, 90 = left, 180 = backward/push; forces > 5 N, |el| < 45)",
          sub(ff, sel_f & (np.abs(ff["el"]) < 45)), sub(fs, sel_s & (np.abs(fs["el"]) < 45)), [0, 22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5, 360.1], "az")
    m_f = sel_f & (np.abs(ff["el"]) < 45) & (ff["sp"] > 0.2)
    m_s = sel_s & (np.abs(fs["el"]) < 45) & (fs["sp"] > 0.2)
    table("horizontal force relative to the walking command (deg; 0 = force along the walk, ±180 = against it)",
          sub(ff, m_f), sub(fs, m_s), [-180.1, -135, -45, 45, 135, 180.1], "rel")
    table("commanded speed (m/s)", ff, fs, [0, 0.2, 0.4, 0.6, 0.8, 2], "sp")
    table("commanded sideways speed |vy| (m/s)", {**ff, "avy": np.abs(ff["cmdy"])}, {**fs, "avy": np.abs(fs["cmdy"])}, [0, 0.15, 0.3, 0.6], "avy")
    table("commanded turn rate |wz| (rad/s)", {**ff, "awz": np.abs(ff["wz"])}, {**fs, "awz": np.abs(fs["wz"])}, [0, 0.25, 0.5, 0.75, 1.01], "awz")
    table("leg torque utilisation (max joint)", ff, fs, [0, 0.5, 0.8, 0.95, 2], "tu")
    table("foot slip speed while in contact (m/s)", ff, fs, [0, 0.05, 0.1, 0.2, 0.5, 10], "slip")


if __name__ == "__main__":
    main(sys.argv[1:])
