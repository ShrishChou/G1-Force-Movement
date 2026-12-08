#!/usr/bin/env python
"""Analyze the 2x2 controller comparison (CMP group) over 3 seeds x 5 checkpoints.

Reads eval_out/partc/cmp_it{23000..25000}/seed{0,1,2}/CMP.json. For every (load, motion, delay) cell:
 - mean of each controller (C00 baseline, C01 damping, C10 chain FF, C11 both, CA0 arm-only FF @ 2 kg stand)
 - paired effects per policy: FF = mean(C10-C00, C11-C01); damping = mean(C01-C00, C11-C10);
   interaction = (C11-C10) - (C01-C00); 95 % CI by hierarchical bootstrap (seeds, then checkpoints in seed).
Writes eval_out/partc/cmp_summary.json and prints markdown tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_out/partc")
ITERS = (23000, 23500, 24000, 24500, 25000)
METRICS = ["fall_rate_all", "sag_z_cm", "sag_norm_cm", "hold_hand_err_cm", "onset_peak_cm", "release_peak_cm",
           "first_in_band_onset_s", "first_in_band_release_s", "hold_jitter_cm", "band_rms_rad",
           "pitch_exc_onset_deg", "pitch_exc_release_deg", "contact_switches_per_s_hold", "achieved_vx_mps",
           "wrist_pitch_util_hold", "act_bound_shoulder_elbow_wristpitch", "act_bound_waist_pitch"]
rng = np.random.default_rng(0)


def load():
    data = {}  # (seed, iter) -> cond -> result
    for it in ITERS:
        for s in (0, 1, 2):
            f = ROOT / f"cmp_it{it}" / f"seed{s}" / "CMP.json"
            if f.exists():
                data[(s, it)] = {r["cond"]: r for r in json.load(open(f))["results"]}
    return data


def val(r, m):
    v = r.get(m)
    return np.nan if v is None else float(v)


def boot(per_policy: dict, n=4000):
    """per_policy: (seed, iter) -> value. Hierarchical bootstrap of the mean."""
    seeds = sorted({k[0] for k in per_policy})
    by = {s: np.array([v for (ss, _), v in per_policy.items() if ss == s and np.isfinite(v)]) for s in seeds}
    by = {s: v for s, v in by.items() if v.size}
    if not by:
        return np.nan, np.nan, np.nan
    keys = list(by)
    est = np.mean([by[s].mean() for s in keys])
    bs = []
    for _ in range(n):
        ss = rng.choice(keys, len(keys))
        bs.append(np.mean([rng.choice(by[s], by[s].size).mean() for s in ss]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def main():
    data = load()
    pols = sorted(data)
    print(f"policies with CMP results: {len(pols)} {pols}\n")
    cells = [(kg, vx, d) for kg in (0, 2, 4) for vx in (0.0, 0.3) for d in (0, 1)]
    summary = {}
    for kg, vx, d in cells:
        key = f"m{kg}_v{vx}_d{d}"
        name = lambda c: f"{c}_{key}"
        means = {}
        for c in ("C00", "C01", "C10", "C11"):
            means[c] = {m: float(np.nanmean([val(data[p][name(c)], m) for p in pols if name(c) in data[p]])) for m in METRICS}
        eff = {}
        for m in METRICS:
            ff, kd, ia = {}, {}, {}
            for p in pols:
                r = {c: val(data[p][name(c)], m) for c in ("C00", "C01", "C10", "C11") if name(c) in data[p]}
                if len(r) < 4:
                    continue
                ff[p] = 0.5 * ((r["C10"] - r["C00"]) + (r["C11"] - r["C01"]))
                kd[p] = 0.5 * ((r["C01"] - r["C00"]) + (r["C11"] - r["C10"]))
                ia[p] = (r["C11"] - r["C10"]) - (r["C01"] - r["C00"])
            eff[m] = {"ff": boot(ff), "kd": boot(kd), "interaction": boot(ia),
                      "ff_only": boot({p: val(data[p][name('C10')], m) - val(data[p][name('C00')], m) for p in pols if name('C10') in data[p]})}
        summary[key] = {"means": means, "effects": eff}
        if kg == 2 and vx == 0.0:
            ca = f"CA0_m2_v0.0_d{d}"
            summary[key]["arm_only_ff"] = {m: float(np.nanmean([val(data[p][ca], m) for p in pols if ca in data[p]])) for m in METRICS}
    json.dump(summary, open(ROOT / "cmp_summary.json", "w"), indent=1, default=float)

    show = ["fall_rate_all", "sag_z_cm", "hold_hand_err_cm", "onset_peak_cm", "release_peak_cm", "hold_jitter_cm",
            "band_rms_rad", "pitch_exc_onset_deg", "achieved_vx_mps", "contact_switches_per_s_hold"]
    for kg, vx, d in cells:
        key = f"m{kg}_v{vx}_d{d}"
        S = summary[key]
        print(f"\n### {kg} kg, {'walk 0.3' if vx else 'stand'}, delay {20*d} ms")
        print("| ctrl | " + " | ".join(show) + " |")
        print("|---|" + "---|" * len(show))
        rows = [("C00 base", S["means"]["C00"]), ("C01 damp", S["means"]["C01"]), ("C10 FF", S["means"]["C10"]), ("C11 both", S["means"]["C11"])]
        if "arm_only_ff" in S:
            rows.append(("CA0 arm-FF", S["arm_only_ff"]))
        for nm, mm in rows:
            print(f"| {nm} | " + " | ".join(f"{mm[m]:.3f}" for m in show) + " |")
        for e in ("ff", "kd", "interaction"):
            print(f"| **{e} effect** | " + " | ".join(
                (f"{S['effects'][m][e][0]:+.3f} [{S['effects'][m][e][1]:+.3f},{S['effects'][m][e][2]:+.3f}]"
                 if np.isfinite(S['effects'][m][e][0]) else "—") for m in show) + " |")


if __name__ == "__main__":
    main()
