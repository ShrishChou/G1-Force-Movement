#!/usr/bin/env python
"""Milestone step 1: fixed-pelvis palm accuracy over the 3x3 target grid (ACC group).

For each target, upper body (policy | ref) and load (0 | 2 kg, known-load compensated) and each hand, in the
pelvis frame with the right hand's y mirrored so both hands share a sign convention:
  total = actual - command
  aim   = FK(commanded joint targets) - command      (does the command itself point to the wrong place?)
  reach = actual - FK(commanded joint targets)       (does the arm fail to get where it was sent?)
For the ref controller the commanded targets contain a deliberate gravity offset, so its aim is reported from
the IK solution instead (FK(q_IK) - command) and reach is actual - FK(q_IK).
Success = upright + both palms within 2 cm for >= 95 % of the settled window (5-13 s) — fixed pelvis, so speed
is trivially satisfied. Mean over 3 seeds; errors in cm.
Usage: python analysis/acc_table.py [eval_out/partc/acc]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_decompose import fk_factory  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_out/partc/acc")
fk = fk_factory()
MIR = np.array([[1, 1, 1], [1, -1, 1]])          # mirror right-hand y
rows = []
for x in (0.20, 0.275, 0.35):
    for z in (0.05, 0.20, 0.35):
        for up in ("policy", "ref"):
            for kg in (0, 2):
                name = f"{up}_m{kg}_x{x}_z{z}"
                tot, aim, reach, succ, within, peak = [], [], [], [], [], []
                for s in (0, 1, 2):
                    res = {r["cond"]: r for r in json.load(open(root / f"seed{s}" / "ACC.json"))["results"]}[name]
                    c = res["cond_cfg"]
                    cmd = np.array([c["hand_left"], c["hand_right"]])
                    zf = np.load(root / f"seed{s}" / f"ACC_{name}_decomp.npz")
                    al = zf["alive"]
                    T, N = al.shape
                    a_, r_, t_ = [], [], []
                    if up == "ref":
                        q_ik = np.array(res["ref_q_ik"])
                        x_aim = fk(q_ik[:3], q_ik[3:])
                    for ti in range(T):
                        for n in range(N):
                            if not al[ti, n]:
                                continue
                            x_cmdj = x_aim if up == "ref" else fk(zf["tgt_waist"][ti, n], zf["tgt_arm"][ti, n])
                            x_act = zf["hand_b"][ti, n]
                            a_.append((x_cmdj - cmd) * MIR); r_.append((x_act - x_cmdj) * MIR); t_.append((x_act - cmd) * MIR)
                    tot.append(np.mean(t_, 0)); aim.append(np.mean(a_, 0)); reach.append(np.mean(r_, 0))
                    succ.append(res["success_rate"]); within.append(res["frac_time_within2cm_upright"])
                    peak.append(res.get("onset_peak_cm", np.nan))
                tot, aim, reach = (100 * np.mean(v, 0) for v in (tot, aim, reach))     # (2 hands, 3)
                rows.append({"x": x, "z": z, "upper": up, "kg": kg,
                             "err_L_cm": float(np.linalg.norm(tot[0])), "err_R_cm": float(np.linalg.norm(tot[1])),
                             "total_xyz_mean_hands": tot.mean(0).round(2).tolist(),
                             "aim_xyz_mean_hands": aim.mean(0).round(2).tolist(),
                             "reach_xyz_mean_hands": reach.mean(0).round(2).tolist(),
                             "success_rate": float(np.mean(succ)), "frac_time_within2cm": float(np.nanmean(within)),
                             "onset_peak_cm": float(np.nanmean(peak))})
json.dump(rows, open(root / "acc_table.json", "w"), indent=1)
for up in ("policy", "ref"):
    for kg in (0, 2):
        print(f"\n### {up} upper body, {kg} kg{' (known-load compensation)' if kg else ''}, pelvis fixed")
        print("| target (x, z) m | |e| L / R (cm) | passes 2 cm (success) | total x/y/z (cm) | aim x/y/z | reach x/y/z | pickup peak (cm) |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            if r["upper"] != up or r["kg"] != kg:
                continue
            f = lambda v: " / ".join(f"{a:+.1f}" for a in v)
            print(f"| {r['x']:.3f}, {r['z']:.2f} | {r['err_L_cm']:.1f} / {r['err_R_cm']:.1f} | "
                  f"{'yes' if r['success_rate'] >= 0.95 else 'no'} ({r['success_rate']:.2f}) | {f(r['total_xyz_mean_hands'])} | "
                  f"{f(r['aim_xyz_mean_hands'])} | {f(r['reach_xyz_mean_hands'])} | "
                  f"{r['onset_peak_cm']:.1f} |")
