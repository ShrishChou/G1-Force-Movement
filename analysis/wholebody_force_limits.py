#!/usr/bin/env python
"""Whole-body static force limits at the hands, over all force directions (no policy; plain MuJoCo + LP, CPU).

Question: if the robot knows the hand force exactly (oracle) and chooses the best balancing posture, how large a
force at the palms can it hold, in every direction, standing (double support) and in the worst phase of a step
(single support)? And which part of the body sets the limit?

Model (exact training robot, `g1_arm_model.compile_g1`, floating base, flat ground):
- Hands: both palms (`{side}_hand_grasp` sites) held at a task position in the PELVIS frame (the policy's command
  frame), arms solved once by IK (waist 0). The external force on each hand is s * u (u = unit direction in the
  heading frame: x forward, y left, z up; "force on the hand", e.g. a box's weight is u = (0, 0, -1), a trolley
  being pushed pushes back on the hands, u = (-1, 0, 0)).
- Balance strategy = posture search over the pelvis pose relative to the planted feet: forward / lateral shift,
  height, pitch and roll lean (5 numbers), legs by IK so both feet stay flat where they are.
- For a given posture, static equilibrium with point contacts at the foot sole (convex hull of the collision
  capsules' end points) is linear in the contact forces and in s:
      base rows:   sum_c Jc_base^T f_c + s * sum_h Jh_base^T u = bias_base               (whole-body balance)
      joint rows:  tau = bias - sum_c Jc^T f_c - s * sum_h Jh^T u,  |tau_j| <= cap * effort_j   (selected parts)
      contacts:    f_z >= 0 (no pulling on the floor), MuJoCo's pyramidal friction |f_x| + |f_y| <= mu f_z
  so the largest s for that posture is one LP; the posture is chosen by Nelder-Mead on that LP value. s may go
  negative (the posture can only hold a force the other way), which keeps the search continuous.

Constraint sets ("which part limits"):
  tip      contact unilaterality only (mu = 10): the pure tipping limit (CoP must stay inside the feet)
  balance  + friction mu (slipping)
  legs     + all 12 leg joint torque limits
  body     + 3 waist joints   <- the whole-robot limit with the arms excluded (the user's scope: "not the arm force")
The arms' own requirement at the `body` optimum is reported (utilisation per arm joint) but does not limit.

Stances: double support (standing) and single support on the left foot (the right-foot case is the mirror image
in y); "walk" = min over the two feet = the worst instant of a step, a static upper bound for walking.

Outputs (analysis/results/wholebody_limits/): limits.json (everything), limits_<posture>_<stance>.npz (direction
grid -> limit, for the training curriculum), summary.md, and figures in docs/figures/wholebody_limits/.
Usage:  python analysis/wholebody_force_limits.py [--workers 16] [--az-step 15] [--el-step 15] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "analysis" / "results" / "wholebody_limits"
FIG = REPO / "docs" / "figures" / "wholebody_limits"

POSTURES = {  # left-hand target in the pelvis frame (right mirrored)
    "carry":  (0.275, 0.15, 0.20),   # milestone target, hands ~0.96 m above the floor, 0.3 m in front
    "low":    (0.25, 0.15, 0.05),    # trolley-handle / low carry, ~0.81 m
    "reach":  (0.35, 0.15, 0.30),    # extended, chest height ~1.06 m
}
NOMINAL_ARM = {"left": [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0], "right": [0.0, -0.2, 0.0, 1.0, 0.0, 0.0, 0.0]}
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
X_LO = np.array([-0.12, -0.15, -0.12, -0.35, -0.25])   # dx, dy, dz (m), pitch, roll (rad)
X_HI = np.array([0.12, 0.15, 0.03, 0.35, 0.25])
MU = 0.6
SETS = ("tip", "balance", "legs", "body")
FOOT_OFF = {"stagger": {"left": 0.075, "right": -0.075}}   # fore-aft foot offset (m): left foot ahead
S_BOUND = 1500.0

_W: dict = {}


# ----------------------------------------------------------------------------------------------- model helpers
def _init_worker():
    import sys
    sys.path.insert(0, str(REPO / "analysis"))
    from g1_arm_model import compile_g1, default_qpos, solve_arm_ik  # noqa
    m = compile_g1()
    q0 = default_qpos(m)
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    W = {"m": m, "d": d, "q0": q0, "ik": solve_arm_ik}
    W["foot_pose"] = {s: (d.xpos[m.body(f"{s}_ankle_roll_link").id].copy(),
                          d.xmat[m.body(f"{s}_ankle_roll_link").id].reshape(3, 3).copy()) for s in ("left", "right")}
    W["leg_q"] = {s: np.array([m.jnt_qposadr[m.joint(f"{s}_{n}_joint").id] for n in LEG]) for s in ("left", "right")}
    W["leg_v"] = {s: np.array([m.jnt_dofadr[m.joint(f"{s}_{n}_joint").id] for n in LEG]) for s in ("left", "right")}
    jid = {s: [m.joint(f"{s}_{n}_joint").id for n in LEG] for s in ("left", "right")}
    W["leg_rng"] = {s: (m.jnt_range[jid[s], 0], m.jnt_range[jid[s], 1]) for s in ("left", "right")}
    # sole contact points (body-local) = convex hull of the capsule end points, at the capsule bottom
    from scipy.spatial import ConvexHull
    W["sole"] = {}
    for s in ("left", "right"):
        b = m.body(f"{s}_ankle_roll_link").id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]):
                c, ax = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2]
                for sg in (-1, 1):
                    pts.append(c + sg * ax * m.geom_size[g, 1] - np.array([0, 0, m.geom_size[g, 0]]))
        pts = np.array(pts)
        hull = ConvexHull(pts[:, :2])
        p, R = W["foot_pose"][s]
        W["sole"][s] = (b, (pts[hull.vertices] - p) @ R)          # local coordinates
    # effort limits per dof, part labels
    lim = np.zeros(m.nv)
    part = np.array([""] * m.nv, dtype=object)
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        v = m.jnt_dofadr[j]
        lim[v] = m.actuator_forcerange[i, 1]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        part[v] = ("ankle" if "ankle" in name else "knee" if "knee" in name else "hip" if "hip" in name
                   else "waist" if "waist" in name else "arm")
    W["lim"], W["part"] = lim, part
    W["dof_name"] = {m.jnt_dofadr[j]: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)}
    W["arm_q"] = {}
    _W.update(W)


def _arms(posture: str) -> np.ndarray:
    """q with both arms at the posture's hand targets (pelvis frame, independent of the pelvis pose)."""
    if posture not in _W["arm_q"]:
        q = _W["q0"].copy()
        t = POSTURES[posture]
        for side, sg in (("left", 1), ("right", -1)):
            q, err = _W["ik"](_W["m"], q, side, (t[0], sg * t[1], t[2]), nominal=NOMINAL_ARM[side], iters=3000)
            assert err < 5e-3, (posture, side, err)
        _W["arm_q"][posture] = q
    return _W["arm_q"][posture].copy()


def _rpy_quat(roll, pitch):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.0]), "xyz")
    return q


def _rot_err(R, Rd):
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


def _leg_ik(q, iters):
    m, d = _W["m"], _W["d"]
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    worst = 0.0
    for s in ("left", "right"):
        qa, va = _W["leg_q"][s], _W["leg_v"][s]
        lo, hi = _W["leg_rng"][s]
        pd, Rd = _W["foot_now"][s]
        b = m.body(f"{s}_ankle_roll_link").id
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e = np.concatenate([pd - d.xpos[b], _rot_err(d.xmat[b].reshape(3, 3), Rd)])
            if np.linalg.norm(e) < 1e-5:
                break
            mujoco.mj_jacBody(m, d, jacp, jacr, b)
            J = np.vstack([jacp[:, va], jacr[:, va]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q[qa] = np.clip(q[qa] + dq, lo, hi)
        worst = max(worst, float(np.linalg.norm(e)))
    return q, worst


def pose_robot(posture: str, x: np.ndarray, stance: str = "double"):
    """Pelvis at nominal + (dx, dy, dz) with (roll, pitch); legs by IK to the planted feet. Returns (q, ik_err).
    IK starts from the last solved legs (Nelder-Mead moves in small steps); on failure, again from the default legs."""
    m, d = _W["m"], _W["d"]
    base = _arms(posture)
    base[0:3] = _W["q0"][0:3] + x[0:3]
    base[3:7] = _rpy_quat(x[4], x[3])
    best = None
    off = FOOT_OFF.get(stance)
    _W["foot_now"] = {f: (_W["foot_pose"][f][0] + np.array([off[f] if off else 0.0, 0, 0]), _W["foot_pose"][f][1])
                      for f in ("left", "right")}
    warm = _W.get(("leg_warm", stance))
    seeds = ([warm] if warm is not None else []) + [None]
    for wl in seeds:
        q = base.copy()
        if wl is not None:
            for s in ("left", "right"):
                q[_W["leg_q"][s]] = wl[s]
        q, err = _leg_ik(q, 150)
        if best is None or err < best[1]:
            best = (q, err)
        if err < 1e-4:
            break
    q, worst = best
    if worst < 2e-3:
        _W[("leg_warm", stance)] = {s: q[_W["leg_q"][s]].copy() for s in ("left", "right")}
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return q, worst


def lp_terms(dirs_lr, stance: str):
    """Jacobian terms at the current posture (in _W['d']): (Jc^T, contact pts, Jh^T u summed over hands, bias)."""
    from scipy.linalg import block_diag  # noqa: F401
    m, d = _W["m"], _W["d"]
    feet = (stance,) if stance in ("left", "right") else ("left", "right")
    cols, pts = [], []
    jacp = np.zeros((3, m.nv))
    for s in feet:
        b, loc = _W["sole"][s]
        for pl in loc:
            pw = d.xpos[b] + d.xmat[b].reshape(3, 3) @ pl
            mujoco.mj_jac(m, d, jacp, None, pw, b)
            cols.append(jacp.T.copy())             # nv x 3
            pts.append(pw)
    JcT = np.concatenate(cols, axis=1)             # nv x 3P
    hterm = np.zeros(m.nv)
    for side, u in zip(("left", "right"), dirs_lr):
        if u is None:
            continue
        sid = m.site(f"{side}_hand_grasp").id
        mujoco.mj_jacSite(m, d, jacp, None, sid)
        hterm += jacp.T @ np.asarray(u, float)
    return JcT, np.array(pts), hterm, d.qfrc_bias.copy()


def solve_lp(JcT, hterm, bias, cset: str, cap: float = 1.0):
    """max s. Returns (s, f (P,3)) or (None, None) if infeasible for every s in [-S_BOUND, S_BOUND]."""
    from scipy.optimize import linprog
    nv = JcT.shape[0]
    P = JcT.shape[1] // 3
    n = 3 * P + 1
    c = np.zeros(n); c[-1] = -1.0
    A_eq = np.zeros((6, n)); A_eq[:, :3 * P] = JcT[:6]; A_eq[:, -1] = hterm[:6]
    b_eq = bias[:6]
    mu = 10.0 if cset == "tip" else MU
    rows = []
    for k in range(P):
        for sx in (1, -1):
            for sy in (1, -1):
                r = np.zeros(n); r[3 * k] = sx; r[3 * k + 1] = sy; r[3 * k + 2] = -mu
                rows.append(r)
    A_ub, b_ub = [np.array(rows)], [np.zeros(len(rows))]
    parts = {"tip": (), "balance": (), "legs": ("hip", "knee", "ankle"), "body": ("hip", "knee", "ankle", "waist")}[cset]
    sel = np.array([v for v in range(6, nv) if _W["part"][v] in parts], dtype=int)
    if len(sel):
        # tau = bias - JcT f - s hterm ;  tau <= L  ->  -JcT f - s h <= L - bias ;  -tau <= L -> JcT f + s h <= L + bias
        G = np.concatenate([JcT[sel], hterm[sel, None]], axis=1)
        L = cap * _W["lim"][sel]
        A_ub += [-G, G]
        b_ub += [L - bias[sel], L + bias[sel]]
    bounds = [(None, None), (None, None), (0, None)] * P + [(-S_BOUND, S_BOUND)]
    Aub, bub = np.concatenate(A_ub), np.concatenate(b_ub)
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status == 0:
        return float(r.x[-1]), r.x[:-1].reshape(P, 3)
    # phase 1: smallest total violation (equality residual + inequality excess) -> continuous score for the search
    m_ub, m_eq = Aub.shape[0], 6
    c1 = np.concatenate([np.zeros(n), np.ones(m_ub + 2 * m_eq)])
    A1_ub = np.concatenate([Aub, -np.eye(m_ub), np.zeros((m_ub, 2 * m_eq))], axis=1)
    A1_eq = np.concatenate([A_eq, np.zeros((m_eq, m_ub)), np.eye(m_eq), -np.eye(m_eq)], axis=1)
    r1 = linprog(c1, A_ub=A1_ub, b_ub=bub, A_eq=A1_eq, b_eq=b_eq,
                 bounds=bounds + [(0, None)] * (m_ub + 2 * m_eq), method="highs")
    return None, (float(r1.fun) if r1.status == 0 else 1e6)


def evaluate(posture, stance, dirs_lr, cset, x, cap=1.0):
    """Limit s at posture x. Infeasible postures score below every feasible one, ordered by how infeasible they are
    (IK error, then LP violation), and out-of-bounds x is penalised by its distance, so the search has a slope."""
    xc = np.clip(x, X_LO, X_HI)
    out_pen = 1e4 * float(np.abs(x - xc).sum())
    _, err = pose_robot(posture, xc, stance)
    if err > 2e-3:
        return -3 * S_BOUND - 1e5 * err - out_pen, None
    JcT, pts, h, bias = lp_terms(dirs_lr, stance)
    s, f = solve_lp(JcT, h, bias, cset, cap)
    if s is None:
        return -2 * S_BOUND - min(float(f), 1e5) - out_pen, None
    return s - out_pen, (pts, f, h, bias, JcT)


def optimise(posture, stance, dirs_lr, cset, starts, maxfev=250):
    """Multi-start Nelder-Mead on the LP value, then one restart from the best point (standard NM remedy)."""
    from scipy.optimize import minimize
    best = (-np.inf, None)
    scale = np.array([0.04, 0.04, 0.03, 0.10, 0.07])

    def run(x0, fev):
        sim = np.array([x0] + [x0 + scale[i] * np.eye(5)[i] * (1 if x0[i] + scale[i] <= X_HI[i] else -1)
                               for i in range(5)])
        r = minimize(lambda z: -evaluate(posture, stance, dirs_lr, cset, z)[0], x0, method="Nelder-Mead",
                     options={"initial_simplex": sim, "maxfev": fev, "xatol": 1e-3, "fatol": 0.1})
        return -r.fun, np.clip(r.x, X_LO, X_HI)
    for x0 in starts:
        v, xs = run(np.clip(x0, X_LO, X_HI), maxfev)
        if v > best[0]:
            best = (v, xs)
    v, xs = run(best[1], maxfev)
    if v > best[0]:
        best = (v, xs)
    # report the value AT the final point (no out-of-bound penalty inside the box)
    s, aux = evaluate(posture, stance, dirs_lr, cset, best[1])
    return (s if aux is not None else float("nan")), best[1]


def detail(posture, stance, dirs_lr, x, s):
    """Report at the optimum: CoM, CoP, joint torque utilisation per part (arms included, for information)."""
    m, d = _W["m"], _W["d"]
    _, aux = evaluate(posture, stance, dirs_lr, "body", x)
    if aux is None:
        return {}
    pts, f, h, bias, JcT = aux
    tau = bias - JcT @ f.reshape(-1) - s * h
    util = np.abs(tau) / np.maximum(_W["lim"], 1e-9)
    out = {"com": d.subtree_com[1].tolist(),
           "cop": (pts[:, :2].T @ f[:, 2] / max(f[:, 2].sum(), 1e-9)).tolist(),
           "fz_total": float(f[:, 2].sum()), "fxy_total": f[:, :2].sum(0).tolist()}
    for p in ("hip", "knee", "ankle", "waist", "arm"):
        v = [i for i in range(6, m.nv) if _W["part"][i] == p]
        k = int(np.argmax(util[v]))
        out[f"util_{p}"] = float(util[v][k])
        out[f"worst_{p}"] = _W["dof_name"][v[k]]
    return out


def task(args):
    posture, stance, cset, key, dirs_lr = args
    t0 = time.time()
    # starts: neutral, and leaning against the (summed) force; for single stance shift over the stance foot
    u = sum(np.asarray(v, float) for v in dirs_lr if v is not None)
    y0 = {"double": 0.0, "stagger": 0.0, "left": 0.11, "right": -0.11}[stance]
    lean = np.array([-0.05 * u[0], -0.05 * u[1] + y0, -0.03, -0.15 * u[0], 0.10 * u[1]])
    import zlib
    rng = np.random.default_rng(zlib.crc32(f"{posture}|{stance}|{cset}|{key}".encode()))
    starts = [np.array([0.0, y0, -0.03, 0.0, 0.0]), lean,
              np.array([0.0, y0, -0.03, 0.0, 0.0]) + rng.uniform(-0.5, 0.5, 5) * (X_HI - X_LO) * 0.5]
    s, x = optimise(posture, stance, dirs_lr, cset, starts)
    out = {"posture": posture, "stance": stance, "set": cset, "key": key, "s": s, "x": x.tolist(),
           "secs": time.time() - t0}
    if cset == "body":
        out.update(detail(posture, stance, dirs_lr, x, s))
    return out


# ----------------------------------------------------------------------------------------------- driver
def direction_grid(az_step, el_step):
    out = []
    for el in np.arange(-90, 90.1, el_step):
        azs = [0.0] if abs(abs(el) - 90) < 1e-6 else np.arange(0, 360, az_step)
        for az in azs:
            a, e = np.radians(az), np.radians(el)
            out.append((float(az), float(el), (np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--az-step", type=float, default=15)
    ap.add_argument("--el-step", type=float, default=15)
    ap.add_argument("--quick", action="store_true", help="6 axis directions, carry posture only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    grid = direction_grid(a.az_step, a.el_step)
    if a.quick:
        grid = [g for g in direction_grid(90, 90)]
    jobs = []
    postures = ["carry"] if a.quick else list(POSTURES)
    for posture in postures:
        for stance in ("double", "left"):
            for cset in SETS:
                for az, el, u in grid:
                    jobs.append((posture, stance, cset, f"both|{az:g}|{el:g}", (u, u)))
    if not a.quick:  # staggered stance (left foot 15 cm ahead of the right), carry posture, whole robot
        for az, el, u in grid:
            jobs.append(("carry", "stagger", "body", f"both|{az:g}|{el:g}", (u, u)))
    if not a.quick:  # one hand only (right), carry posture, whole-robot set
        for stance in ("double", "left", "right"):
            for az, el, u in grid:
                jobs.append(("carry", stance, "body", f"right|{az:g}|{el:g}", (None, u)))
    print(f"{len(jobs)} LP-optimisations on {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs, chunksize=2)):
            res.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    meta = {"mu": MU, "postures": POSTURES, "x_bounds": [X_LO.tolist(), X_HI.tolist()], "sets": SETS,
            "az_step": a.az_step, "el_step": a.el_step, "wall_s": time.time() - t0}
    name = "limits_quick.json" if a.quick else "limits.json"
    json.dump({"meta": meta, "results": res}, open(OUT / name, "w"))
    print(f"wrote {OUT / name} in {time.time() - t0:.0f}s")


# right-stance tasks reuse the machinery: stance 'right' is accepted by lp_terms via `(stance,)`
if __name__ == "__main__":
    main()
