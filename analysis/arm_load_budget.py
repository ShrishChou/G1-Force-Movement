#!/usr/bin/env python
"""Part A.1 -- static arm load budget (no policy; plain MuJoCo statics, CPU).

For each posture (hand positions in the pelvis frame, solved by IK on the 7 arm joints with
waist = 0 and the KNEES_BENT leg/torso keyframe) and each load case, the actuator torque
needed to hold the posture is

    tau = qfrc_bias(q) - J_p(q)^T F          (static equilibrium, qdot = 0)

where F is applied at the contact point p (hand grasp site, or mid-forearm for the hug).
Reported per joint: |tau| / effort limit, and the position-target offset the policy must
command so the PD actuator produces tau at that posture: dq = tau / K, in radians and in
action units (dq / action_scale, action_scale = 0.25 * effort / K).

Outputs analysis/results/arm_load_budget.{json,md}.
Usage:  python analysis/arm_load_budget.py [--out analysis/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from g1_arm_model import (ARM_JOINTS, WAIST_JOINTS, arm_dofs, compile_g1, default_qpos,
                          joint_gains, pelvis_frame, solve_arm_ik)

UTIL_CAP = 0.70
F_GRID = np.arange(0, 61, 10)

# Hand-site targets in the pelvis frame (x fwd, y left, z up), per side (left y>0).
POSTURES = {
    # name: (target xyz for the left hand; right is mirrored in y), contact, description
    "neutral":        ((0.20, 0.20, 0.00), "hand",    "training init pose region, hands low and close"),
    "close_carry":    ((0.30, 0.15, 0.10), "hand",    "box held close, elbows bent (0.30 m forward)"),
    "extended_carry": ((0.45, 0.15, 0.15), "hand",    "box held out (0.45 m forward)"),
    "hug":            ((0.33, 0.06, 0.12), "forearm", "forearms wrapped across the front; load on mid-forearm"),
    "chest_reach":    ((0.40, 0.20, 0.30), "hand",    "handle at chest height (door / cart)"),
}
# Nominal arm configuration for the IK null-space (elbow-down, wrists neutral).
NOMINAL = {"left": [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0], "right": [0.0, -0.2, 0.0, 1.0, 0.0, 0.0, 0.0]}

# Load cases: per-hand force direction in the pelvis frame for (left, right); None = hand unloaded.
LOADS = {
    "carry_down":   ((0, 0, -1), (0, 0, -1)),
    "squeeze_out":  ((0, 1, 0), (0, -1, 0)),          # object pushes palms apart
    "door_pull_2h": ((1, 0, 0), (1, 0, 0)),           # handle resists a pull: force on hand points away
    "door_pull_1h": (None, (1, 0, 0)),                # right hand only
}
CASES = [  # (posture, load, extra constant load) -- extra = per-hand carry added on top (N)
    ("neutral", "carry_down", 0), ("close_carry", "carry_down", 0), ("extended_carry", "carry_down", 0),
    ("hug", "carry_down", 0), ("chest_reach", "carry_down", 0),
    ("close_carry", "squeeze_out", 0), ("close_carry", "squeeze_out", 20),
    ("hug", "squeeze_out", 0), ("hug", "squeeze_out", 20),
    ("extended_carry", "squeeze_out", 20),
    ("chest_reach", "door_pull_2h", 0), ("chest_reach", "door_pull_1h", 0),
]


def build_posture(m, q0, name):
    tgt, contact, _ = POSTURES[name]
    q, errs = q0.copy(), {}
    for side, s in (("left", 1), ("right", -1)):
        t = (tgt[0], s * tgt[1], tgt[2])
        q, e = solve_arm_ik(m, q, side, t, nominal=NOMINAL[side])
        errs[side] = e
    return q, contact, errs


def contact_point(m, d, side, contact):
    """(world point, body id) where the external force acts."""
    if contact == "hand":
        sid = m.site(f"{side}_hand_grasp").id
        return d.site_xpos[sid].copy(), m.site_bodyid[sid]
    # mid-forearm: halfway between the elbow joint anchor and the wrist-pitch joint anchor,
    # attached to the forearm (wrist_roll) link.
    a = d.xanchor[m.joint(f"{side}_elbow_joint").id]
    b = d.xanchor[m.joint(f"{side}_wrist_pitch_joint").id]
    return 0.5 * (a + b), m.body(f"{side}_wrist_roll_link").id


def required_torque(m, d, loads, contact):
    """tau over all dofs for per-side pelvis-frame forces `loads` = {side: F (3,)}."""
    mujoco.mj_forward(m, d)
    _, R = pelvis_frame(m, d)
    tau = d.qfrc_bias.copy()
    jacp = np.zeros((3, m.nv))
    for side, F in loads.items():
        if F is None:
            continue
        p, body = contact_point(m, d, side, contact)
        mujoco.mj_jac(m, d, jacp, None, p, body)
        tau -= jacp.T @ (R @ np.asarray(F, float))
    return tau


def analyse(m, q, contact, load_dirs, extra, f_values, arm_info, waist_info):
    d = mujoco.MjData(m)
    d.qpos[:] = q
    rows = []
    for f in f_values:
        loads = {}
        for side, u in zip(("left", "right"), load_dirs):
            F = np.zeros(3) if u is None else f * np.asarray(u, float)
            F = F + np.array([0, 0, -extra])
            loads[side] = F if (u is not None or extra) else None
        tau = required_torque(m, d, loads, contact)
        row = {"F": float(f)}
        for side in ("left", "right"):
            dofs, K, lim, scale = arm_info[side]
            t = tau[dofs]
            row[side] = {"tau": t.tolist(), "util": (np.abs(t) / lim).tolist(),
                         "dq_rad": (t / K).tolist(), "dq_act": (t / K / scale).tolist()}
        wd, wK, wlim = waist_info
        row["waist_util"] = (np.abs(tau[wd]) / wlim).tolist()
        row["max_arm_util"] = max(max(row["left"]["util"]), max(row["right"]["util"]))
        rows.append(row)
    return rows


def max_sustainable(rows_fine):
    ok = [r["F"] for r in rows_fine if r["max_arm_util"] <= UTIL_CAP]
    # first crossing (loads here increase torque monotonically after any initial unloading)
    lim = None
    for r in rows_fine:
        if r["max_arm_util"] > UTIL_CAP:
            lim = r
            break
    if lim is None:
        return float(rows_fine[-1]["F"]), None, True
    worst_side = "left" if max(lim["left"]["util"]) >= max(lim["right"]["util"]) else "right"
    j = int(np.argmax(lim[worst_side]["util"]))
    prev = [r for r in rows_fine if r["F"] < lim["F"]]
    return (float(prev[-1]["F"]) if prev else 0.0), f"{worst_side}_{ARM_JOINTS[j]}", False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    m = compile_g1(fixed_base=True, no_contacts=True)
    q0 = default_qpos(m)
    arm_info = {}
    for side in ("left", "right"):
        names = [f"{side}_{n}_joint" for n in ARM_JOINTS]
        K, _, lim = joint_gains(m, names)
        arm_info[side] = (arm_dofs(m, side), K, lim, 0.25 * lim / K)
    wd = np.array([m.jnt_dofadr[m.joint(j).id] for j in WAIST_JOINTS])
    wK, _, wlim = joint_gains(m, WAIST_JOINTS)
    waist_info = (wd, wK, wlim)

    postures, results = {}, []
    d = mujoco.MjData(m)
    for name in POSTURES:
        q, contact, errs = build_posture(m, q0, name)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        p0, R = pelvis_frame(m, d)
        hands = {s: (R.T @ (d.site_xpos[m.site(f"{s}_hand_grasp").id] - p0)).round(3).tolist()
                 for s in ("left", "right")}
        postures[name] = {"q_left_arm": q[[m.jnt_qposadr[m.joint(f"left_{n}_joint").id] for n in ARM_JOINTS]].round(3).tolist(),
                          "hand_pelvis": hands, "ik_err_m": errs, "contact": contact,
                          "desc": POSTURES[name][2]}
    def best_orientation(posture, contact, dirs, extra):
        """Same hand position, hand orientation chosen to maximise the 70% load.

        The hand-site position leaves 4 of 7 arm DoF free; wrist torque depends on where the
        hand points. Grid the null-space target of wrist roll/pitch/yaw and keep the best IK
        solution that still reaches the position (< 5 mm)."""
        tgt = POSTURES[posture][0]
        best = (-1.0, None, None, None)
        for wr in (-0.8, 0.0, 0.8):
            for wp in np.arange(-1.2, 1.21, 0.3):
                for wy in (-0.6, -0.3, 0.0, 0.3, 0.6):
                    q = q0.copy()
                    ok = True
                    for side, s in (("left", 1), ("right", -1)):
                        nom = list(NOMINAL[side][:4]) + [s * wr, wp, s * wy]
                        t3 = (tgt[0], s * tgt[1], tgt[2])
                        q, e = solve_arm_ik(m, q, side, t3, nominal=nom, w_null=0.2)
                        q, e = solve_arm_ik(m, q, side, t3, nominal=nom, w_null=0.0)  # polish position
                        ok &= e < 5e-3
                    if not ok:
                        continue
                    fine = analyse(m, q, contact, dirs, extra, np.arange(0, 121, 1.0), arm_info, waist_info)
                    fmax, lim, _ = max_sustainable(fine)
                    if fmax > best[0]:
                        qa = q[[m.jnt_qposadr[m.joint(f"left_{n}_joint").id] for n in ARM_JOINTS]]
                        best = (fmax, lim, qa.round(3).tolist(), fine)
        return best

    def run_case(posture, load, extra, contact_override=None):
        q, contact, _ = build_posture(m, q0, posture)
        contact = contact_override or contact
        dirs = LOADS[load]
        coarse = analyse(m, q, contact, dirs, extra, F_GRID, arm_info, waist_info)
        fine = analyse(m, q, contact, dirs, extra, np.arange(0, 121, 1.0), arm_info, waist_info)
        fmax, limiter, never = max_sustainable(fine)
        bf, bl, bq, _ = best_orientation(posture, contact, dirs, extra)
        return {"posture": posture, "load": load, "extra_carry_n": extra, "contact": contact,
                "rows": coarse, "max_F_at_70pct": fmax, "limiting_joint": limiter,
                "never_exceeds_in_0_120N": never,
                "best_orientation": {"max_F_at_70pct": bf, "limiting_joint": bl, "q_left_arm": bq}}

    for posture, load, extra in CASES:
        results.append(run_case(posture, load, extra))
    results.append(run_case("hug", "carry_down", 0, contact_override="hand"))

    json.dump({"postures": postures, "cases": results, "util_cap": UTIL_CAP,
               "arm_K": {s: arm_info[s][1].tolist() for s in arm_info},
               "arm_limit": arm_info["left"][2].tolist(),
               "action_scale": arm_info["left"][3].tolist()},
              open(out / "arm_load_budget.json", "w"), indent=1)

    # ---- markdown
    L = ["# Arm load budget (static, plain MuJoCo)", "",
         f"Utilization = |tau| / effort limit; cap for 'sustainable' = {UTIL_CAP:.0%}. "
         "Forces are per hand, pelvis frame. Arms only (waist reported separately).", "",
         "## Postures", "", "| posture | contact | left hand (pelvis frame, m) | IK err (mm) | left arm q (rad) |",
         "|---|---|---|---|---|"]
    for n, p in postures.items():
        L.append(f"| {n} | {p['contact']} | {p['hand_pelvis']['left']} | {1000*max(p['ik_err_m'].values()):.1f} | {p['q_left_arm']} |")
    L += ["", "## Max sustainable load per hand at <=70% utilization", "",
          "Default = IK with wrists pulled toward neutral. Best = same hand position, hand orientation "
          "searched over the arm null space (upper bound on what posture choice alone can buy).", "",
          "| posture | load | contact | + carry/hand | max F/hand default (N) | limiting joint | max F/hand best orientation (N) | limiting joint (best) | best left-arm q |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        fm = f">{r['max_F_at_70pct']:.0f}" if r["never_exceeds_in_0_120N"] else f"{r['max_F_at_70pct']:.0f}"
        b = r["best_orientation"]
        L.append(f"| {r['posture']} | {r['load']} | {r['contact']} | {r['extra_carry_n']} | {fm} | "
                 f"{r['limiting_joint'] or '-'} | {b['max_F_at_70pct']:.0f} | {b['limiting_joint'] or '-'} | {b['q_left_arm']} |")
    L += ["", "## Per-joint utilization (%) -- right arm (mirror of left), worst waist joint", ""]
    hdr = "| F/hand | " + " | ".join(ARM_JOINTS) + " | waist max |"
    for r in results:
        L += [f"### {r['posture']} / {r['load']} / contact={r['contact']} / +{r['extra_carry_n']} N carry", "", hdr,
              "|" + "---|" * (len(ARM_JOINTS) + 2)]
        for row in r["rows"]:
            u = row["right"]["util"]
            L.append(f"| {row['F']:.0f} | " + " | ".join(f"{100*x:.0f}" for x in u) + f" | {100*max(row['waist_util']):.0f} |")
        L += ["", "Target offset needed (rad / action units), right arm:", "",
              "| F/hand | " + " | ".join(ARM_JOINTS) + " |", "|" + "---|" * (len(ARM_JOINTS) + 1)]
        for row in r["rows"]:
            L.append(f"| {row['F']:.0f} | " + " | ".join(
                f"{a:+.2f}/{b:+.1f}" for a, b in zip(row["right"]["dq_rad"], row["right"]["dq_act"])) + " |")
        L.append("")
    (out / "arm_load_budget.md").write_text("\n".join(L))
    print("\n".join(L[: 12 + len(postures) + len(results) + 6]))


if __name__ == "__main__":
    main()
