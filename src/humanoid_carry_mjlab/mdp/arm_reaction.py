"""Predicted arm-reaction wrench (R7c / R7d, EXPERIMENT_LOG §16): what each arm's own motion will push on the torso.

Causal: computed from the state at decision time (joint positions / velocities, link poses) and the arm PD target
the IK has already written (`_ik_q`, the unfolded target, i.e. without the gravity / load compensation that
CARRY_MOTOR_LIMIT folds into the motor target). Nothing from the coming step is used.

Model (torso held fixed, per arm, 7 joints):
    tau_pd = Kp (q_ik - q) - Kd qd                      the PD part of the motor torque
    M_aa qdd = tau_pd                                    gravity and the palm load are cancelled by the arm's own
                                                         feedforward (qfrc_bias, -J^T F), so they do not accelerate it
    a_b = Jv_b qdd,  alpha_b = Jw_b qdd                  link accelerations relative to the torso
    F = sum_b m_b (g - a_b)                              force of the arm on the torso
    T = sum_b (c_b - p_torso) x m_b (g - a_b) - I_b alpha_b    moment about the torso origin
M_aa = sum_b m_b Jv_b^T Jv_b + Jw_b^T I_b Jw_b + armature. Velocity-product terms are left out (checked below).

Not double-counted: the external palm wrench is not in F / T (it is observed separately by palm_force_obs /
palm_torque_obs and fed forward by the action term); only the arms' weight and commanded motion are.

Output: (N, 12) = [F_left, T_left, F_right, T_right] in the torso frame, F / 50 N, T / 10 N m.

CARRY_ARM_REACTION_CHECK=1: at every decision the predicted inertial force sum_b m_b a_b is stored, and at the next
decision compared with the realized change of the arm's torso-relative linear momentum over the step
(sum_b m_b Jv_b qd, finite-differenced); running R^2 / correlation are printed every 100 decisions.
"""
from __future__ import annotations

import os

import torch

F_SCALE, T_SCALE = 50.0, 10.0
CHECK = os.environ.get("CARRY_ARM_REACTION_CHECK", "0") == "1"


class _Cache:
    pass


def _mj(acc, name):
    """Look up a MuJoCo body/joint by bare name; the scene prefixes entity names (robot/...)."""
    try:
        return acc(name)
    except KeyError:
        return acc("robot/" + name)


def _setup(env):
    pw = env._palm_wrench
    c = getattr(pw, "_arm_rx", None)
    if c is not None:
        return c
    mjm = env.sim.mj_model
    dev = env.device
    c = _Cache()
    c.torso = int(_mj(mjm.body, "torso_link").id)
    c.arms = []
    ml = [int(x) for x in pw._ml_tid.tolist()]
    for h, side in enumerate(("left", "right")):
        jn = [f"{side}_{a}_joint" for a in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                            "wrist_pitch", "wrist_yaw")]
        jid = [int(_mj(mjm.joint, n).id) for n in jn]
        dof = [int(mjm.jnt_dofadr[j]) for j in jid]
        root = int(mjm.jnt_bodyid[jid[0]])
        bodies = []
        for b in range(mjm.nbody):                                  # the arm subtree
            x = b
            while x > 0 and x != root:
                x = int(mjm.body_parentid[x])
            if x == root and mjm.body_mass[b] > 0:
                bodies.append(b)
        mask = torch.zeros(len(bodies), 7, device=dev)              # joint j moves body b
        for i, b in enumerate(bodies):
            for k, j in enumerate(jid):
                x = b
                while x > 0:
                    if x == int(mjm.jnt_bodyid[j]):
                        mask[i, k] = 1.0
                        break
                    x = int(mjm.body_parentid[x])
        names = list(pw.target_names)                               # same mapping as the action term
        tt = pw._target_ids if torch.is_tensor(pw._target_ids) else torch.tensor(pw._target_ids)
        tid = [int(tt[names.index(n)]) for n in jn]
        kp = torch.tensor([float(pw._ml_kp[ml.index(t)]) for t in tid], device=dev)
        kd = torch.tensor([float(pw._ml_kd[ml.index(t)]) for t in tid], device=dev)
        c.arms.append(dict(jid=torch.tensor(jid, device=dev), dof=torch.tensor(dof, device=dev),
                           tid=torch.tensor(tid, device=dev), bodies=torch.tensor(bodies, device=dev), mask=mask,
                           m=torch.tensor(mjm.body_mass[bodies], dtype=torch.float32, device=dev),
                           I=torch.tensor(mjm.body_inertia[bodies], dtype=torch.float32, device=dev),
                           arm=torch.tensor(mjm.dof_armature[dof], dtype=torch.float32, device=dev), kp=kp, kd=kd))
    c.prev_P = None
    c.prev_pred = None
    c.stats = torch.zeros(6, device=dev, dtype=torch.float64)       # n, sum(x y), sum x^2, sum y^2, sum(y-x)^2, sum y
    c.calls = 0
    pw._arm_rx = c
    return c


def predict(env):
    """-> (wrench (N, 2, 6) torso frame, inertial force sum m a (N, 2, 3) world, momentum sum m Jv qd (N, 2, 3))."""
    c = _setup(env)
    pw = env._palm_wrench
    d = env.sim.data
    ed = pw._entity.data
    N = env.num_envs
    g = torch.tensor([0.0, 0.0, -9.81], device=env.device)
    pt = d.xpos[:, c.torso]
    Rt = d.xmat[:, c.torso].reshape(N, 3, 3)
    out, Fin, Pm = [], [], []
    for h, a in enumerate(c.arms):
        ax, an = d.xaxis[:, a["jid"]], d.xanchor[:, a["jid"]]                     # (N, 7, 3)
        cb = d.xipos[:, a["bodies"]]                                              # (N, B, 3)
        Jv = torch.cross(ax.unsqueeze(1).expand(-1, cb.shape[1], -1, -1),
                         cb.unsqueeze(2) - an.unsqueeze(1), dim=-1) * a["mask"].view(1, -1, 7, 1)   # (N, B, 7, 3)
        Jw = ax.unsqueeze(1) * a["mask"].view(1, -1, 7, 1)
        Rb = d.ximat[:, a["bodies"]].reshape(N, -1, 3, 3)
        Iw = Rb @ torch.diag_embed(a["I"]).unsqueeze(0) @ Rb.transpose(-1, -2)    # (N, B, 3, 3)
        m = a["m"].view(1, -1, 1, 1)
        M = (m * Jv) @ Jv.transpose(-1, -2)                                       # (N, B, 7, 7) per body
        M = M.sum(1) + (Jw @ Iw @ Jw.transpose(-1, -2)).sum(1) + torch.diag(a["arm"])
        q, qd = ed.joint_pos[:, a["tid"]], ed.joint_vel[:, a["tid"]]
        qt = pw._ik_q[h] if getattr(pw, "_ik_q", None) is not None else ed.joint_pos_target[:, a["tid"]]
        qt = torch.where(torch.isfinite(qt), qt, q)
        tau = a["kp"] * (qt - q) - a["kd"] * qd
        qdd = torch.linalg.solve(M, tau.unsqueeze(-1)).squeeze(-1)                 # (N, 7)
        acc = (Jv * qdd.view(N, 1, 7, 1)).sum(2)                                  # (N, B, 3)
        alp = (Jw * qdd.view(N, 1, 7, 1)).sum(2)
        f_b = a["m"].view(1, -1, 1) * (g - acc)
        F = f_b.sum(1)
        T = torch.cross(cb - pt.unsqueeze(1), f_b, dim=-1).sum(1) - (Iw @ alp.unsqueeze(-1)).squeeze(-1).sum(1)
        Fb = torch.einsum("nji,nj->ni", Rt, F)
        Tb = torch.einsum("nji,nj->ni", Rt, T)
        out.append(torch.cat([Fb / F_SCALE, Tb / T_SCALE], -1))
        Fin.append((a["m"].view(1, -1, 1) * acc).sum(1))
        Pm.append((a["m"].view(1, -1, 1) * (Jv * qd.view(N, 1, 7, 1)).sum(2)).sum(1))
    return torch.nan_to_num(torch.stack(out, 1)), torch.stack(Fin, 1), torch.stack(Pm, 1)


def check(env):
    """Predicted vs realized inertial force (see module doc); called once per decision from the action term."""
    c = _setup(env)
    w, Fin, P = predict(env)
    ok = env.episode_length_buf > 1
    if c.prev_P is not None:
        real = (P - c.prev_P) / env.step_dt                                        # (N, 2, 3)
        x, y = c.prev_pred[ok].reshape(-1).double(), real[ok].reshape(-1).double()
        fin = torch.isfinite(x) & torch.isfinite(y)
        x, y = x[fin], y[fin]
        c.stats += torch.stack([torch.tensor(float(x.numel()), device=x.device, dtype=torch.float64), (x * y).sum(),
                                (x * x).sum(), (y * y).sum(), ((y - x) ** 2).sum(), y.sum()])
        c.calls += 1
        if c.calls % 100 == 0:
            n, sxy, sxx, syy, sres, sy = c.stats.tolist()
            r2 = 1.0 - sres / max(1e-9, syy - sy * sy / max(n, 1))
            corr = sxy / max(1e-9, (sxx * syy) ** 0.5)
            print(f"[armrx] decisions {c.calls} samples {int(n)} inertial-force R2 {r2:.3f} corr(uncentred) {corr:.3f} "
                  f"rms pred {(sxx / n) ** 0.5:.2f} N rms real {(syy / n) ** 0.5:.2f} N | static |F| "
                  f"{float(w[0, :, :3].norm(dim=-1).mean() * F_SCALE):.1f} N per arm", flush=True)
    c.prev_P, c.prev_pred = P.clone(), Fin.clone()


def arm_reaction_obs(env) -> torch.Tensor:
    if getattr(env, "_palm_wrench", None) is None:
        return torch.zeros(env.num_envs, 12, device=env.device)
    return predict(env)[0].reshape(env.num_envs, 12)
