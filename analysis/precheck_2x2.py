#!/usr/bin/env python
"""Pre-check 1 for the 2x2 (docs/NEXT_CONTROLLER_COMPARISON.md): what do load feedforward and retuned arm
damping do to the bare arm, with no policy and no balance in the loop?

Fixed-base G1 (plain MuJoCo, training integrator implicitfast @ 5 ms), all joints position-controlled at
fixed targets = the policy's measured mean hold targets at 0 N (final checkpoints, pinned at the action
bound). A rigid point mass is attached at each palm site at t=2 s and released at t=6 s (body_mass/ipos +
mj_setConst). Feedforward (known load) adds dq = J^T(m g)/K to the arm targets each 20 ms control step while
the mass is attached. Retuned kd = zeta 1 at 1 kg/hand.
Usage: python analysis/precheck_2x2.py [--kg-per-hand 1.0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from g1_arm_model import ARM_JOINTS, PELVIS_Z, actuator_for_joint, arm_dofs, arm_qadr, compile_g1, joint_gains

KD_RETUNED = {"shoulder_pitch": 4.0, "shoulder_roll": 2.8, "shoulder_yaw": 2.7, "elbow": 2.55,
              "wrist_pitch": 1.48, "wrist_yaw": 1.12}
DT, CTRL = 0.005, 4
T_ATT, T_REL, T_END = 2.0, 6.0, 9.0
REPO = Path(__file__).resolve().parents[1]


def hold_targets(m):
    """Mean logged arm/waist targets and joint angles of the final checkpoints at 0 N (H2 F0)."""
    T, W = [], []
    for s in (0, 1, 2):
        z = np.load(REPO / f"eval_out/partc/final/seed{s}/H2_F0_decomp.npz")
        al = z["alive"]
        T.append(z["tgt_arm"][al]); W.append(z["tgt_waist"][al])
    return np.concatenate(T).mean(0), np.concatenate(W).mean(0)


def run(kg, ff, kd_mode):
    m = compile_g1(fixed_base=True, no_contacts=True)
    m.opt.timestep = DT
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    d = mujoco.MjData(m)
    tgt_arm, tgt_waist = hold_targets(m)
    qa = {s: arm_qadr(m, s) for s in ("left", "right")}
    dofs = {s: arm_dofs(m, s) for s in ("left", "right")}
    wa = [m.jnt_qposadr[m.joint(j).id] for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
    q0 = m.qpos0.copy()
    q0[wa] = tgt_waist
    for i, s in enumerate(("left", "right")):
        q0[qa[s]] = tgt_arm[7 * i:7 * i + 7]
    # ctrl = target for every actuator; start from q0 targets for all joints
    ctrl = np.array([q0[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)])
    act = {s: np.array([actuator_for_joint(m, f"{s}_{a}_joint") for a in ARM_JOINTS]) for s in ("left", "right")}
    WJ = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    wdofs = np.array([m.jnt_dofadr[m.joint(j).id] for j in WJ])
    wact = np.array([actuator_for_joint(m, j) for j in WJ])
    Kw = joint_gains(m, WJ)[0]
    K = {s: joint_gains(m, [f"{s}_{a}_joint" for a in ARM_JOINTS])[0] for s in ("left", "right")}
    lim = joint_gains(m, [f"left_{a}_joint" for a in ARM_JOINTS])[2]
    if kd_mode == "retuned":
        for s in ("left", "right"):
            for a, kd in KD_RETUNED.items():
                m.actuator_biasprm[actuator_for_joint(m, f"{s}_{a}_joint"), 2] = -kd
    wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
    site = {s: m.site(f"{s}_hand_grasp").id for s in ("left", "right")}
    m0 = {s: (float(m.body_mass[wrist[s]]), m.body_ipos[wrist[s]].copy(), m.site_pos[site[s]].copy()) for s in wrist}

    def set_payload(on):
        for s in wrist:
            mb, ip, sp = m0[s]
            k = kg if on else 0.0
            m.body_mass[wrist[s]] = mb + k
            m.body_ipos[wrist[s]] = (mb * ip + k * sp) / (mb + k)
        mujoco.mj_setConst(m, d)

    d.qpos[:] = q0
    d.ctrl[:] = ctrl
    mujoco.mj_forward(m, d)
    jac = np.zeros((3, m.nv))
    n = int(T_END / DT)
    rec = {"t": [], "hand": [], "tau": [], "q_sp": []}
    attached = False
    for k in range(n):
        t = k * DT
        if not attached and T_ATT <= t < T_REL:
            set_payload(True); attached = True
        if attached and t >= T_REL:
            set_payload(False); attached = False
        if k % CTRL == 0:
            d.ctrl[:] = ctrl
            if ff and attached:
                tau_w = np.zeros(3)
                for s in ("left", "right"):
                    mujoco.mj_jacSite(m, d, jac, None, site[s])
                    tau_full = -jac.T @ np.array([0.0, 0.0, -kg * 9.81])
                    d.ctrl[act[s]] = ctrl[act[s]] + tau_full[dofs[s]] / K[s]
                    tau_w += tau_full[wdofs]
                if ff == "chain":
                    d.ctrl[wact] = ctrl[wact] + tau_w / Kw
        mujoco.mj_step(m, d)
        rec["t"].append(t + DT)
        rec["hand"].append(d.site_xpos[site["left"]].copy() - np.array([0, 0, PELVIS_Z]))
        rec["tau"].append(d.actuator_force[act["left"]].copy())
        rec["q_sp"].append(d.qpos[qa["left"][0]])
        rec.setdefault("q_wp", []).append(d.qpos[m.jnt_qposadr[m.joint("waist_pitch_joint").id]])
    R = {k: np.array(v) for k, v in rec.items()}
    t, h = R["t"], R["hand"]
    pre = h[(t > T_ATT - 0.5) & (t < T_ATT)].mean(0)
    hold = h[(t > T_REL - 1.0) & (t < T_REL)].mean(0)
    post = h[(t > T_END - 1.0)].mean(0)

    def settle(t0, ref, t1):
        e = np.linalg.norm(h - ref, axis=1)
        idx = np.where((t >= t0) & (t < t1))[0]
        out = np.where(e[idx] > 0.01)[0]
        # last time the error was outside 1 cm, within the window, + require 0.5 s inside afterwards
        if len(out) == 0:
            return 0.0
        last = t[idx][out[-1]]
        return float(last - t0) if last < t[idx][-1] - 0.5 else float("nan")

    on = (t >= T_ATT) & (t < T_ATT + 1.0)
    off = (t >= T_REL) & (t < T_REL + 1.0)
    # oscillation: band 1-2.5 Hz of shoulder-pitch angle during hold (last 3 s)
    w = (t > T_ATT + 1.0) & (t < T_REL)
    x = R["q_sp"][w] - R["q_sp"][w].mean()
    X = np.fft.rfft(x * np.hanning(len(x))); f = np.fft.rfftfreq(len(x), DT)
    band = (f >= 1.0) & (f <= 2.5)
    tau_hold = np.abs(R["tau"][(t > T_REL - 1.0) & (t < T_REL)]).mean(0) / lim
    return {"kg_per_hand": kg, "ff": ff, "kd": kd_mode,
            "static_sag_m": float(np.linalg.norm(hold - pre)), "static_sag_z_m": float(hold[2] - pre[2]),
            "onset_peak_m": float(np.linalg.norm(h[on] - pre, axis=1).max()),
            "release_peak_m": float(np.linalg.norm(h[off] - hold, axis=1).max()),
            "settle_onset_s": settle(T_ATT, hold, T_REL), "settle_release_s": settle(T_REL, post, T_END),
            "hold_band_power": float((np.abs(X[band]) ** 2).sum()),
            "wrist_pitch_util_hold": float(tau_hold[5]), "shoulder_pitch_util_hold": float(tau_hold[0]),
            "residual_after_release_m": float(np.linalg.norm(post - pre)),
            "waist_pitch_change_rad": float(R["q_wp"][(t > T_REL - 1.0) & (t < T_REL)].mean() - R["q_wp"][(t > T_ATT - 0.5) & (t < T_ATT)].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg-per-hand", type=float, nargs="+", default=[1.0, 2.0])
    a = ap.parse_args()
    rows = [run(kg, ff, kd) for kg in a.kg_per_hand for ff in (False, "arm", "chain") for kd in ("nominal", "retuned")]
    print("| kg/hand | FF | kd | static sag (cm) | sag z (cm) | onset peak (cm) | release peak (cm) | settle onset (s) | settle release (s) | wrist pitch util | shoulder pitch util | waist pitch change (rad) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['kg_per_hand']} | {r['ff'] or 'off'} | {r['kd']} | {100*r['static_sag_m']:.1f} | {100*r['static_sag_z_m']:+.1f} | "
              f"{100*r['onset_peak_m']:.1f} | {100*r['release_peak_m']:.1f} | {r['settle_onset_s']:.2f} | {r['settle_release_s']:.2f} | "
              f"{r['wrist_pitch_util_hold']:.2f} | {r['shoulder_pitch_util_hold']:.2f} | {r['waist_pitch_change_rad']:+.3f} |")
    out = REPO / "analysis/results/precheck_2x2.json"
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
