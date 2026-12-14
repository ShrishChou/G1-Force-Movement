"""Support-object feasibility ladder (EXPERIMENT_LOG §16): why does a walker that can turn its palms up still drop
box / water / drop / tray?  Rungs: L0 ideal still hands (object_validation.py, CPU), L1 pelvis pinned (arms / IK
only), L2 standing, L3 walking 0.3 m/s. Reads the TASK_SUPPORT_DIAG traces (tasks_<task>_diag_uni.npz, 25 Hz) and
reports per rung: drop rate and first drop time, and in the 0.5 s before each drop vs the first second of holding:
support force per hand, object position relative to the palms, palm separation, palm oscillation (pelvis frame),
palm acceleration (world, 2nd difference), palm normal / finger error, object tilt.

    python analysis/ladder_report.py eval_out/r7/ladder/R3 [out.md]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "ladder.md"
RUNGS = [("L1b_fixed_nobody", "pelvis pinned, no torso/forearm contact"), ("L1_fixed", "pelvis pinned"), ("L2_stand", "standing"),
         ("L3_walk", "walking 0.3 m/s"),
         # diagnostic (mode static): same real object, the walker observes / compensates only the known static load
         ("L1b_fixed_nobody_static", "pelvis pinned, no contact, static-load obs"), ("L2_stand_static", "standing, static-load obs")]
TASKS = ("box", "water", "drop", "tray")
DT = 0.04


def feats(x, t, sl):
    """Window features for one env, x (T, C) over index slice sl."""
    w = x[sl]
    if len(w) < 3:
        return None
    F = w[:, 3:9].reshape(-1, 2, 3)
    sep = np.linalg.norm(w[:, 9:12], axis=1)
    palm_b = w[:, 12:18].reshape(-1, 2, 3)
    osc = np.sqrt(((palm_b - palm_b.mean(0)) ** 2).sum(-1).mean(0)).max()          # rms palm motion, worse hand (m)
    acc = np.nan
    if w.shape[1] >= 29:
        pw = w[:, 26:29]
        a = (pw[2:] - 2 * pw[1:-1] + pw[:-2]) / DT ** 2
        acc = np.percentile(np.linalg.norm(a, axis=1), 95)
    return dict(Fz_l=-F[:, 0, 2].mean(), Fz_r=-F[:, 1, 2].mean(), Fxy=np.linalg.norm(F[..., :2], axis=-1).max(-1).mean(),
                rel_xy=np.linalg.norm(w[:, 0:2], axis=1).mean(), rel_z=w[:, 2].mean(), sep=sep.mean(),
                sep_rng=sep.max() - sep.min(), osc_cm=100 * osc, acc95=acc, nerr=w[:, 18:20].max(1).mean(),
                ferr=w[:, 20:22].max(1).mean(), tilt=w[:, 22].mean())


def main():
    md = ["| task | rung | dropped | fell | first drop (s, median) | window | Fz L / R (N) | F horiz (N) | "
          "object off palm-mid xy / z (cm) | palm sep (cm) / range | palm osc rms (cm) | palm acc p95 (m/s^2) | "
          "normal / finger err (deg) | tilt (deg) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for task in TASKS:
        first_fail = None
        for rung, label in RUNGS:
            f = ROOT / rung / f"tasks_{task}_diag_{'static' if rung.endswith('_static') else 'uni'}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            x, t, dt_, ft = z["x"], z["t"], z["drop_t"], z["fell_t"]
            N = x.shape[0]
            dropped = dt_ > 0
            fell = ft > 0
            t_hold = float(t[np.argmax(x[0, :, 3:9].any(1))]) if x[0, :, 3:9].any() else 2.0
            early, pre = [], []
            for i in range(N):
                i0 = int(np.searchsorted(t, t_hold + 1.0))
                e = feats(x[i], t, slice(i0, i0 + int(1.0 / DT)))
                if e:
                    early.append(e)
                if dropped[i]:
                    k = int(np.searchsorted(t, dt_[i]))
                    p = feats(x[i], t, slice(max(0, k - int(0.5 / DT)), k))
                    if p:
                        pre.append(p)
            rate = float(dropped.mean())
            if first_fail is None and rate > 0.10 and not rung.endswith('_static'):
                first_fail = label
            summary.setdefault(task, {})[rung] = {"dropped": rate, "fell": float(fell.mean()),
                                                  "drop_t_median": float(np.median(dt_[dropped])) if dropped.any() else None,
                                                  "early": {k: float(np.nanmean([e[k] for e in early])) for k in early[0]} if early else {},
                                                  "pre_drop": {k: float(np.nanmean([e[k] for e in pre])) for k in pre[0]} if pre else {}}
            for wname, W in (("holding 1 s", early), ("0.5 s before drop", pre)):
                if not W:
                    continue
                a = {k: np.nanmean([e[k] for e in W]) for k in W[0]}
                md.append(f"| {task} | {label} | {100 * rate:.0f} % | {100 * fell.mean():.0f} % | "
                          f"{np.median(dt_[dropped]) if dropped.any() else float('nan'):.1f} | {wname} | "
                          f"{a['Fz_l']:.1f} / {a['Fz_r']:.1f} | {a['Fxy']:.1f} | {100 * a['rel_xy']:.1f} / {100 * a['rel_z']:.1f} | "
                          f"{100 * a['sep']:.1f} / {100 * a['sep_rng']:.1f} | {a['osc_cm']:.2f} | {a['acc95']:.2f} | "
                          f"{a['nerr']:.0f} / {a['ferr']:.0f} | {a['tilt']:.1f} |")
        summary.setdefault(task, {})["first_failing_rung"] = first_fail
        md.append(f"| **{task}** | first rung with > 10 % drops: **{first_fail or 'none'}** | | | | | | | | | | | | |")
    OUT.write_text("\n".join(md) + "\n")
    json.dump(summary, open(OUT.with_suffix(".json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
