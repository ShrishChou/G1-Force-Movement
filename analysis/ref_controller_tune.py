#!/usr/bin/env python
"""Tune the reference upper-body controller on the fixed-base plain-MuJoCo model before using it on the robot.

Same law as eval/baseline_eval.py Rig.compute_ref: targets = q_IK + qfrc_bias/K (whole chain, payload in the
model) + integral Cartesian palm feedback (k_i per 20 ms step, damped pseudo-inverse of the arm Jacobian),
clamped to joint limits; PD actuators with training gains; implicitfast @ 5 ms, control 50 Hz.
Reports steady palm error and oscillation for a few gains, unloaded and with a known payload.
"""
from __future__ import annotations

import sys

import mujoco
import numpy as np

from arm_load_budget import NOMINAL
from g1_arm_model import (ARM_JOINTS, PELVIS_Z, actuator_for_joint, arm_dofs, arm_qadr, compile_g1, default_qpos,
                          joint_gains, solve_arm_ik)

W = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def run(target, kg_hand, ki, T=8.0, attach=3.0, lam=1e-3, verbose=False):
    m = compile_g1(fixed_base=True, no_contacts=True)
    m.opt.timestep = 0.005
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    d = mujoco.MjData(m)
    q = default_qpos(m)
    for side, s in (("left", 1), ("right", -1)):
        q, _ = solve_arm_ik(m, q, side, (target[0], s * target[1], target[2]), nominal=NOMINAL[side])
    names = list(W) + [f"{s}_{a}_joint" for s in ("left", "right") for a in ARM_JOINTS]
    dofs = np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
    acts = np.array([actuator_for_joint(m, n) for n in names])
    K = joint_gains(m, names)[0]
    lo = m.jnt_range[[m.joint(n).id for n in names], 0]; hi = m.jnt_range[[m.joint(n).id for n in names], 1]
    q_ik = q[qadr].copy(); q_ik[:3] = 0.0
    ctrl0 = np.array([q[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)])
    sites = {s: m.site(f"{s}_hand_grasp").id for s in ("left", "right")}
    wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
    m0 = {s: (float(m.body_mass[wrist[s]]), m.body_ipos[wrist[s]].copy(), m.site_pos[sites[s]].copy()) for s in wrist}
    d.qpos[:] = q; d.ctrl[:] = ctrl0
    mujoco.mj_forward(m, d)
    off = np.zeros(14)
    jac = np.zeros((3, m.nv))
    errs, qsp = [], []
    attached = False
    for k in range(int(T / 0.005)):
        t = k * 0.005
        if kg_hand > 0 and not attached and t >= attach:
            for s in wrist:
                mb, ip, sp = m0[s]
                m.body_mass[wrist[s]] = mb + kg_hand; m.body_ipos[wrist[s]] = (mb * ip + kg_hand * sp) / (mb + kg_hand)
            mujoco.mj_setConst(m, d); attached = True
        if k % 4 == 0:
            tgt = q_ik + d.qfrc_bias[dofs] / K
            for i, (side, sgn) in enumerate((("left", 1), ("right", -1))):
                x = d.site_xpos[sites[side]]
                xc = np.array([target[0], sgn * target[1], target[2] + PELVIS_Z])
                mujoco.mj_jacSite(m, d, jac, None, sites[side])
                J = jac[:, dofs[3 + 7 * i:10 + 7 * i]]
                dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), xc - x)
                off[7 * i:7 * i + 7] = np.clip(off[7 * i:7 * i + 7] + ki * dq, -0.6, 0.6)
            tgt[3:] += off
            d.ctrl[acts] = np.clip(tgt, lo, hi)
        mujoco.mj_step(m, d)
        e = max(np.linalg.norm(d.site_xpos[sites[s]] - np.array([target[0], g * target[1], target[2] + PELVIS_Z]))
                for s, g in (("left", 1), ("right", -1)))
        errs.append(e); qsp.append(d.qpos[qadr[3]])
    errs = np.array(errs); qsp = np.array(qsp); t = np.arange(len(errs)) * 0.005
    pre = errs[(t > attach - 1) & (t < attach)]
    hold = errs[t > T - 2]
    x = qsp[t > T - 2] - qsp[t > T - 2].mean()
    return {"pre_err_cm": 100 * pre.mean(), "pre_max_cm": 100 * pre.max(), "hold_err_cm": 100 * hold.mean(),
            "hold_max_cm": 100 * hold.max(), "hold_sp_osc_rad": float(x.std())}


if __name__ == "__main__":
    target = (0.275, 0.15, 0.20)
    for kg in (0.0, 1.0):
        for ki in (0.0, 0.01, 0.03, 0.05, 0.1):
            r = run(target, kg, ki)
            print(f"kg/hand {kg} ki {ki:5.2f}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
