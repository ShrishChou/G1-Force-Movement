#!/usr/bin/env python
"""H2: where does loaded hand error come from? Offline FK on eval logs (plain MuJoCo, CPU).

For each logged sample (32 envs, 10 Hz, alive only) in the pelvis frame:
  x_cmd                         commanded hand position
  x_int = FK(waist tgt, arm tgt)   what the policy's joint targets would put the hand at
  x_mid = FK(waist act, arm tgt)   ... after the real waist deflection
  x_act = FK(waist act, arm act)   where the hand is
Exact vector split:  x_act - x_cmd = (x_int - x_cmd) + (x_mid - x_int) + (x_act - x_mid)
                                     policy target     waist/torso      arm PD sag
Reported: mean norm of each term and its projection share of the total error
(shares sum to 1). Sanity: |FK(act) - logged hand_b| (should be ~0).

Usage: python analysis/h2_decompose.py <eval out dir> [<eval out dir> ...]  (one per seed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g1_arm_model import ARM_JOINTS, PELVIS_Z, compile_g1  # noqa: E402

LEVELS = (0, 10, 20, 30)


def fk_factory():
    m = compile_g1(fixed_base=True, no_contacts=True)
    d = mujoco.MjData(m)
    qa = [m.jnt_qposadr[m.joint(f"{s}_{a}_joint").id] for s in ("left", "right") for a in ARM_JOINTS]
    wa = [m.jnt_qposadr[m.joint(j).id] for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
    sites = [m.site("left_hand_grasp").id, m.site("right_hand_grasp").id]

    def fk(waist, arm):
        d.qpos[:] = m.qpos0
        d.qpos[wa] = waist
        d.qpos[qa] = arm
        mujoco.mj_kinematics(m, d)
        return np.stack([d.site_xpos[s] - np.array([0, 0, PELVIS_Z]) for s in sites])  # (2,3) pelvis frame
    return fk


def decompose(npz: Path, cmd: np.ndarray, fk) -> dict:
    z = np.load(npz)
    alive = z["alive"]
    T, N = alive.shape
    parts = {"total": [], "policy_target": [], "waist": [], "arm_sag": [], "fk_check": []}
    shares = {"policy_target": [], "waist": [], "arm_sag": []}
    for t in range(T):
        for n in range(N):
            if not alive[t, n]:
                continue
            x_act = fk(z["q_waist"][t, n], z["q_arm"][t, n])
            x_int = fk(z["tgt_waist"][t, n], z["tgt_arm"][t, n])
            x_mid = fk(z["q_waist"][t, n], z["tgt_arm"][t, n])
            e = x_act - cmd
            comps = {"policy_target": x_int - cmd, "waist": x_mid - x_int, "arm_sag": x_act - x_mid}
            parts["total"].append(np.linalg.norm(e, axis=-1))
            parts["fk_check"].append(np.linalg.norm(x_act - z["hand_b"][t, n], axis=-1))
            den = (e * e).sum(-1)
            for k, v in comps.items():
                parts[k].append(np.linalg.norm(v, axis=-1))
                shares[k].append((v * e).sum(-1) / np.maximum(den, 1e-9))
    out = {k: float(np.mean(v)) for k, v in parts.items()}
    out.update({f"share_{k}": float(np.mean(v)) for k, v in shares.items()})
    out["n"] = len(parts["total"])
    return out


def main():
    dirs = [Path(p) for p in sys.argv[1:]]
    fk = fk_factory()
    rows = {}
    for d in dirs:
        meta = json.load(open(d / "H2.json"))
        cfgs = {r["cond"]: r["cond_cfg"] for r in meta["results"]}
        for f in LEVELS:
            name = f"F{f}"
            c = cfgs[name]
            cmd = np.array([c["hand_left"], c["hand_right"]])
            rows.setdefault(f, []).append(decompose(d / f"H2_{name}_decomp.npz", cmd, fk))
    keys = ["total", "policy_target", "waist", "arm_sag", "share_policy_target", "share_waist", "share_arm_sag", "fk_check"]
    agg = {f: {k: (float(np.mean([r[k] for r in v])), float(np.std([r[k] for r in v]))) for k in keys}
           for f, v in rows.items()}
    print("| F/hand (N) | total (m) | policy target (m) | waist (m) | arm PD sag (m) | share target | share waist | share sag | FK check (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in LEVELS:
        a = agg[f]
        print(f"| {f} | " + " | ".join(f"{a[k][0]:.3f} ± {a[k][1]:.3f}" for k in keys) + " |")
    json.dump({str(k): v for k, v in agg.items()}, open(dirs[0].parent / "H2_decomposition.json", "w"), indent=1)


if __name__ == "__main__":
    main()
