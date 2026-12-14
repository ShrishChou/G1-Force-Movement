"""Kinematic reachability of the commanded palm poses (EXPERIMENT_LOG §15): can the G1 arm reach each grip of the
orientation set at all, under (a) the walkers' original arm range (default +- 0.4386 rad = raw-action clip 1 x arm
scale), (b) the widened range of R6 (clip 4: +- 1.754 rad) and (c) the full joint limits? Pelvis fixed at the standing
pose, waist at 0; damped least squares projected onto the bounds, many restarts; self-collision ignored (an upper
bound on reachability). CPU MuJoCo, seconds.

    python analysis/ik_reach.py [--out analysis/results/diag/ik_reach.md]
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanoid_carry_mjlab.constants import get_spec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="analysis/results/diag/ik_reach.md")
A = ap.parse_args()

GRIPS = {"inward": ((0, -1, 0), (0, 1, 0), (1, 0, 0)), "up": ((0, 0, 1), (0, 0, 1), (1, 0, 0)),
         "down": ((0, 0, -1), (0, 0, -1), (1, 0, 0)), "forward": ((1, 0, 0), (1, 0, 0), (0, 0, 1))}
PALM = ((0, -1, 0), (0, 1, 0))
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
DEF = {"shoulder_pitch": 0.2, "shoulder_roll": (0.2, -0.2), "elbow": 0.6}
LEGS = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363}

m = get_spec().compile()
d = mujoco.MjData(m)


def jid(n):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)


def reset_pose():
    d.qpos[:] = 0
    d.qpos[2] = 0.76
    d.qpos[3] = 1.0
    for s in ("left", "right"):
        for k, v in LEGS.items():
            d.qpos[m.jnt_qposadr[jid(f"{s}_{k}_joint")]] = v


def arm_info(side):
    js = [jid(f"{side}_{a}_joint") for a in ARM]
    q0 = []
    for a in ARM:
        v = DEF.get(a, 0.0)
        q0.append(v if not isinstance(v, tuple) else (v[0] if side == "left" else v[1]))
    return js, np.array(q0), np.array([m.jnt_range[j] for j in js])


def solve(side, h, pt, nt, ft, lo, hi, rng, restarts=12, iters=250, wo=0.3):
    js, q0, _ = arm_info(side)
    qa = [m.jnt_qposadr[j] for j in js]
    va = [m.jnt_dofadr[j] for j in js]
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_hand_grasp")
    body = m.site_bodyid[site]
    best = (1e9, None, None)
    for r in range(restarts):
        q = q0.copy() if r == 0 else rng.uniform(lo, hi)
        q = np.clip(q, lo, hi)
        for _ in range(iters):
            d.qpos[qa] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[site].copy()
            R = d.xmat[body].reshape(3, 3)
            nc, fc = R @ np.array(PALM[h], float), R @ np.array((1.0, 0, 0))
            ep = pt - p
            eo = 0.5 * (np.cross(nc, nt) + np.cross(fc, ft))
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, site)
            pe = 100 * np.linalg.norm(ep)
            oe = math.degrees(math.acos(np.clip(nc @ nt, -1, 1)))
            score = pe + (oe / 5.0 if wo > 0 else 0.0)                     # best iterate, not the last one
            if score < best[0]:
                best = (score, pe, oe)
            J = np.vstack([jp[:, va], wo * jr[:, va]])
            e = np.concatenate([ep, wo * eo])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return best[1], best[2]


def main():
    rng = np.random.default_rng(0)
    reset_pose()
    mujoco.mj_kinematics(m, d)
    pel = d.xpos[1].copy()
    conds = {"original (+-0.44 rad)": 0.4386, "widened R6 (+-1.75 rad)": 1.754, "joint limits": None}
    rows = []
    for cname, half in conds.items():
        for g in GRIPS:
            pes, oes, pps = [], [], []
            for hx, hz in itertools.product((0.20, 0.275, 0.35), (0.05, 0.20, 0.35)):
                worst_p, worst_o, worst_pp = 0.0, 0.0, 0.0
                for h, side in enumerate(("left", "right")):
                    js, q0, jr = arm_info(side)
                    lo, hi = (jr[:, 0], jr[:, 1]) if half is None else (np.maximum(q0 - half, jr[:, 0]),
                                                                         np.minimum(q0 + half, jr[:, 1]))
                    pt = pel + np.array([hx, 0.15 if side == "left" else -0.15, hz])
                    nt = np.array(GRIPS[g][h], float)
                    ft = np.array(GRIPS[g][2], float)
                    reset_pose()
                    pe, oe = solve(side, h, pt, nt, ft, lo, hi, rng)
                    pp, _ = solve(side, h, pt, nt, ft, lo, hi, rng, restarts=6, wo=0.0)   # position alone
                    worst_p, worst_o = max(worst_p, pe), max(worst_o, oe)
                    worst_pp = max(worst_pp, pp)
                pps.append(worst_pp)
                pes.append(worst_p)
                oes.append(worst_o)
            pes, oes = np.array(pes), np.array(oes)
            ok = ((pes <= 2.0) & (oes <= 10.0)).mean()
            pps = np.array(pps)
            rows.append((cname, g, np.median(pes), pes.max(), np.median(oes), oes.max(), 100 * ok, 100 * (pps <= 2.0).mean()))
            print(rows[-1], flush=True)
    md = ["# Kinematic reachability of the commanded palm poses", "",
          "Pelvis fixed at the standing pose, waist 0; 9 hand positions per grip (x 0.20/0.275/0.35 m, z 0.05/0.20/0.35 m "
          "above the pelvis, y +-0.15 m); worse hand per position. Self-collision ignored (upper bound). Reachable = palm "
          "within 2 cm and palm normal within 10 deg.", "",
          "| arm range | grip | position error median / max cm | normal error median / max deg | full pose reachable % | position alone reachable % |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]:.1f} / {r[3]:.1f} | {r[4]:.0f} / {r[5]:.0f} | {r[6]:.0f} | {r[7]:.0f} |")
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out).write_text("\n".join(md) + "\n")
    print("wrote", A.out)


if __name__ == "__main__":
    main()
