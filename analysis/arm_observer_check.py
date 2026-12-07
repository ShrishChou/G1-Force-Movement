#!/usr/bin/env python
"""Part A.2 -- can a physics observer read hand forces from joint data? (no policy, CPU)

Fixed-base G1 (pelvis welded, contacts off), every joint under the training PD actuators
(gains / effort limits / armature from the mjlab entity), arm targets fixed at an IK posture.
A known force is applied at each hand-grasp site and the hand force is estimated per arm by
least squares over the arm's 7 joints:

  static  :  J(q_m)^T F = g(q_m) - tau_m                       (what a quasi-static observer can do)
  dynamic :  J(q_m)^T F = M(q_m) qdd_m + bias(q_m, qd_m) - tau_m  (adds inertia from finite-
                                                                   differenced measured velocity)
with tau_m = clip(K (q_target - q_m) - D qd_m) * (1 + 5% noise), q_m = q + encoder bias.

Encoder bias: per-joint constant ~U(-0.015, 0.015) rad (RESULTS probe B), redrawn per trial.
Torque noise: 5% multiplicative Gaussian, per sample. Velocities are not corrupted.
Observer samples at the physics rate (200 Hz); the policy sees 50 Hz.

Reported: |F_hat - F| (N) at steady state (mean of the last 0.2 s of a 2 s hold) and at
20/50/100/200 ms after a force step; for a 100 ms rectangular impulse, mean/max error inside
the pulse and the residual 100 ms after it ends. Mean over trials and both hands.
Outputs analysis/results/arm_observer_check.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from arm_load_budget import NOMINAL, POSTURES
from g1_arm_model import ARM_JOINTS, arm_dofs, arm_qadr, compile_g1, default_qpos, joint_gains, solve_arm_ik

DT = 0.005
SETTLE_S = 1.5
BIAS = 0.015
TAU_NOISE = 0.05
DIRS = {"vertical": (0, 0, -1), "lateral": (0, 1, 0), "mixed": (1, 1, -1)}
MAGS = (10.0, 20.0, 30.0, 40.0)
STEP_TIMES_MS = (20, 50, 100, 200)


class ArmSim:
    def __init__(self, posture: str):
        self.m = m = compile_g1(fixed_base=True, no_contacts=True)
        m.opt.timestep = DT
        q = default_qpos(m)
        tgt = POSTURES[posture][0]
        for side, s in (("left", 1), ("right", -1)):
            q, _ = solve_arm_ik(m, q, side, (tgt[0], s * tgt[1], tgt[2]), nominal=NOMINAL[side])
        self.q_target = q.copy()
        self.d = mujoco.MjData(m)
        # actuator ctrl = joint target for every actuated joint
        self.ctrl = np.array([q[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)])
        self.sides = {}
        for side in ("left", "right"):
            names = [f"{side}_{n}_joint" for n in ARM_JOINTS]
            K, D, lim = joint_gains(m, names)
            self.sides[side] = dict(dofs=arm_dofs(m, side), qadr=arm_qadr(m, side), K=K, D=D, lim=lim,
                                    site=m.site(f"{side}_hand_grasp").id)

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q_target
        d.ctrl[:] = self.ctrl
        mujoco.mj_forward(m, d)
        for _ in range(int(SETTLE_S / DT)):
            mujoco.mj_step(m, d)

    def apply(self, forces):
        m, d = self.m, self.d
        d.qfrc_applied[:] = 0
        for side, F in forces.items():
            s = self.sides[side]
            mujoco.mj_applyFT(m, d, np.asarray(F, float), np.zeros(3), d.site_xpos[s["site"]],
                              m.site_bodyid[s["site"]], d.qfrc_applied)


def estimate(sim, md, q_m, qd_m, qdd_m, rng, noise=True):
    """Static and dynamic LS force estimates per side from corrupted measurements."""
    m = sim.m
    md.qpos[:] = q_m
    md.qvel[:] = qd_m
    mujoco.mj_forward(m, md)  # kinematics, M, bias at the *measured* state
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, md, M)
    out = {}
    jac = np.zeros((3, m.nv))
    for side, s in sim.sides.items():
        dofs, qadr = s["dofs"], s["qadr"]
        tau = np.clip(s["K"] * (sim.q_target[qadr] - q_m[qadr]) - s["D"] * qd_m[dofs], -s["lim"], s["lim"])
        if noise:
            tau = tau * (1 + TAU_NOISE * rng.standard_normal(7))
        mujoco.mj_jacSite(m, md, jac, None, s["site"])
        JT = jac[:, dofs].T
        r_static = md.qfrc_bias[dofs] - tau            # bias at qd_m ~ gravity at rest
        r_dyn = (M @ qdd_m)[dofs] + md.qfrc_bias[dofs] - tau
        out[side] = (np.linalg.lstsq(JT, r_static, rcond=None)[0],
                     np.linalg.lstsq(JT, r_dyn, rcond=None)[0])
    return out


def run_trial(sim, forces_fn, T, rng, noisy):
    """Simulate T seconds after settling; forces_fn(t) -> {side: F}. Returns per-sample errors."""
    m, d = sim.m, sim.d
    md = mujoco.MjData(m)
    sim.reset()
    bias = rng.uniform(-BIAS, BIAS, m.nq) if noisy else np.zeros(m.nq)
    qd_prev = d.qvel.copy()
    errs = []  # (t, side, err_static, err_dyn)
    n = int(round(T / DT))
    for k in range(n):
        t = k * DT
        F = forces_fn(t)
        sim.apply(F)
        mujoco.mj_step(m, d)
        qdd = (d.qvel - qd_prev) / DT
        qd_prev = d.qvel.copy()
        est = estimate(sim, md, d.qpos + bias, d.qvel.copy(), qdd, rng, noise=noisy)
        Fnow = forces_fn(t)  # force acting during this step
        for side in ("left", "right"):
            Ft = np.asarray(Fnow.get(side, np.zeros(3)), float)
            es, ed = est[side]
            errs.append((t + DT, side, float(np.linalg.norm(es - Ft)), float(np.linalg.norm(ed - Ft))))
    return np.array([(e[0], 0 if e[1] == "left" else 1, e[2], e[3]) for e in errs])


def side_forces(direction, mag):
    u = np.asarray(DIRS[direction], float)
    u = u / np.linalg.norm(u)
    left = mag * u
    right = mag * u * np.array([1, -1, 1])  # mirror lateral component
    return {"left": left, "right": right}


def at(errs, t_ms, col):
    t = t_ms / 1000.0
    rows = errs[np.isclose(errs[:, 0], round(t / DT) * DT)]
    return float(rows[:, col].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--postures", default="close_carry,extended_carry")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    results = []
    for posture in a.postures.split(","):
        sim = ArmSim(posture)
        for direction in DIRS:
            for mag in MAGS:
                Fs = side_forces(direction, mag)
                for noisy in (False, True):
                    trials = 1 if not noisy else a.trials
                    acc = {"step": [], "imp": []}
                    for _ in range(trials):
                        step = run_trial(sim, lambda t: Fs, 2.0, rng, noisy)
                        imp = run_trial(sim, lambda t: Fs if t < 0.1 else {}, 0.3, rng, noisy)
                        acc["step"].append(step)
                        acc["imp"].append(imp)
                    row = {"posture": posture, "dir": direction, "F": mag, "noisy": noisy}
                    for ci, name in ((2, "static"), (3, "dynamic")):
                        ss = np.mean([e[e[:, 0] > 1.8][:, ci].mean() for e in acc["step"]])
                        row[f"{name}_ss"] = float(ss)
                        for tm in STEP_TIMES_MS:
                            row[f"{name}_t{tm}"] = float(np.mean([at(e, tm, ci) for e in acc["step"]]))
                        row[f"{name}_imp_mean"] = float(np.mean([e[e[:, 0] <= 0.1][:, ci].mean() for e in acc["imp"]]))
                        row[f"{name}_imp_max"] = float(np.mean([e[e[:, 0] <= 0.1][:, ci].max() for e in acc["imp"]]))
                        row[f"{name}_imp_after100"] = float(np.mean([at(e, 200, ci) for e in acc["imp"]]))
                    results.append(row)
                    print(posture, direction, mag, "noisy" if noisy else "clean",
                          f"ss={row['static_ss']:.2f}N t20={row['static_t20']:.1f} t200={row['static_t200']:.1f} "
                          f"imp={row['static_imp_mean']:.1f} | dyn ss={row['dynamic_ss']:.2f} t20={row['dynamic_t20']:.1f}",
                          flush=True)
    json.dump(results, open(out / "arm_observer_check.json", "w"), indent=1)

    L = ["# Hand-force observability from joint data (plain MuJoCo, fixed base)", "",
         f"Errors are |F_hat - F| in N per hand (mean over both hands and {a.trials} bias/noise draws). "
         f"'clean' = perfect encoders and torques; 'noisy' = encoder bias U(+-{BIAS}) rad + {TAU_NOISE:.0%} torque noise. "
         "Static = quasi-static LS; dynamic = adds M*qdd from finite-differenced velocity.", ""]
    for est in ("static", "dynamic"):
        L += [f"## {est} observer", "",
              "| posture | dir | F (N) | sensors | steady | 20 ms | 50 ms | 100 ms | 200 ms | impulse mean | impulse max | 100 ms after impulse |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            L.append(f"| {r['posture']} | {r['dir']} | {r['F']:.0f} | {'noisy' if r['noisy'] else 'clean'} | "
                     f"{r[f'{est}_ss']:.2f} | " + " | ".join(f"{r[f'{est}_t{t}']:.1f}" for t in STEP_TIMES_MS) +
                     f" | {r[f'{est}_imp_mean']:.1f} | {r[f'{est}_imp_max']:.1f} | {r[f'{est}_imp_after100']:.1f} |")
        L.append("")
    (out / "arm_observer_check.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
