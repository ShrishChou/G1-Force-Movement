"""Object simulation validation without the walker (EXPERIMENT_LOG §14): each task object is held by two kinematic
"hands" (mocap bodies) moving on prescribed paths, either supporting from below with the same capsule as the G1 mitten
(radius 0.035 m) or gripping through the same site-to-site connect constraint as eval/tasks_sim.py, and its behaviour
is compared with physics. The applied resistances of tasks_sim (rolling 0.03 m g, sled Coulomb 0.3 m g, fixed-wheel
side damping 400 N s/m, partner spring) are reproduced here in numpy.

Backends: cpu (MuJoCo) for every check; --backend warp (MuJoCo-Warp, one world) for the passive checks, to compare
with CPU (the GPU simulator is what the evaluations run on).

    python eval/object_validation.py [--backend cpu|warp] [--out analysis/results/objects/validation_cpu.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="cpu", choices=("cpu", "warp"))
ap.add_argument("--out", default="")
ap.add_argument("--only", default="", help="comma list of checks to run (box,tray,water,bucket,pole)")
A = ap.parse_args()
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import tasks_sim as TS  # noqa: E402

G = 9.81
DT = 0.005
R_HAND = 0.035


def scene(build, mode, grip_body="obj", grip_z=0.0, bottom=0.0, ground=False, mass=None, mass_body="obj"):
    """Floor + object + two mocap hands. mode: support (capsules under the object) | grip (connect constraints)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST     # as in the evaluations (mjlab default)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], contype=3,
                            conaffinity=3, friction=[1.0, 0.005, 0.0001])
    build(spec)
    hz = 0.96
    if mode == "support":
        # a driven carrier (slide x / y / z + pitch hinge, stiff position servos) so the supports have a real
        # velocity: mocap bodies have none, and friction would not carry the object
        c = spec.worldbody.add_body(name="carrier", pos=[0.0, 0.0, hz])
        for jn, ty, ax in (("cx", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]), ("cy", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                           ("cz", mujoco.mjtJoint.mjJNT_SLIDE, [0, 0, 1]), ("cp", mujoco.mjtJoint.mjJNT_HINGE, [0, 1, 0])):
            c.add_joint(name=jn, type=ty, axis=ax, armature=0.1)
            kp, kv = (40000.0, 2000.0) if jn != "cp" else (3000.0, 150.0)
            spec.add_actuator(name=f"a_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[kp] + [0] * 9,
                              biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -kp, -kv] + [0] * 7)
        c.add_geom(name="carrier_mass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.2, 0.02], mass=20.0,
                   contype=0, conaffinity=0)
        for side, y in (("left", TS.GRIP_Y), ("right", -TS.GRIP_Y)):
            c.add_geom(name=f"palm_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R_HAND, 0.04, 0], pos=[0, y, 0],
                       quat=[0.7071068, 0, 0.7071068, 0], contype=2, conaffinity=2, condim=4,
                       friction=[1.0, 0.02, 0.0001], mass=0.1)
    for side, y in (("left", TS.GRIP_Y), ("right", -TS.GRIP_Y)):
        b = spec.worldbody.add_body(name=f"hand_{side}", pos=[0.0, y, hz], mocap=True)
        b.add_site(name=f"hsite_{side}", pos=[0, 0, 0])
    if mode == "grip":
        gb = spec.body(grip_body)
        for side, y in (("left", TS.GRIP_Y), ("right", -TS.GRIP_Y)):
            gb.add_site(name=f"grip_{side}", pos=[0.0, y, grip_z])
            spec.add_equality(name=f"grasp_{side}", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE,
                              name1=f"hsite_{side}", name2=f"grip_{side}", solref=[0.02, 1.0])
    m = spec.compile()
    if mass is not None:
        k = m.body(mass_body).id
        r = mass / m.body_mass[k]
        m.body_mass[k] *= r
        m.body_inertia[k] *= r
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)                                # before placing: it resets the state
    # place: free bodies relative to the hands' midpoint (z: hands + radius + bottom for support, ground objects at 0)
    mid = np.array([0.0, 0.0, hz])
    off = np.array([0.0, 0.0, (R_HAND + 0.004 + bottom) if mode == "support" else -grip_z])
    if ground:
        off = np.array([0.0, 0.0, -hz])
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 3] = m.qpos0[a:a + 3] + mid + off
    mujoco.mj_forward(m, d)
    return m, d


class Runner:
    """Steps on CPU or MuJoCo-Warp (one world) and reads state back."""

    def __init__(self, m, d):
        self.m, self.d = m, d
        if A.backend == "warp":
            import mujoco_warp as mjw
            import warp as wp
            self.mjw, self.wp = mjw, wp
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d)

    def step(self, hands, xfrc=None, pitch=0.0):
        """hands: (2, 3) mocap positions (their midpoint also drives the support carrier); xfrc: dict body id ->
        6-vector applied this step; pitch: carrier pitch (rad)."""
        if self.m.nu >= 4:
            mid = hands.mean(0)
            self.d.ctrl[:4] = [mid[0], mid[1], mid[2] - 0.96, pitch]
        if A.backend == "cpu":
            self.d.mocap_pos[:] = hands
            self.d.xfrc_applied[:] = 0
            if xfrc:
                for b, f in xfrc.items():
                    self.d.xfrc_applied[b] = f
            mujoco.mj_step(self.m, self.d)
        else:
            mp = self.dw.mocap_pos.numpy()
            mp[0] = hands
            self.dw.mocap_pos.assign(mp)
            if self.m.nu >= 4:
                ct = self.dw.ctrl.numpy()
                ct[0, :4] = self.d.ctrl[:4]
                self.dw.ctrl.assign(ct)
            xf = np.zeros((1, self.m.nbody, 6), np.float32)
            if xfrc:
                for b, f in xfrc.items():
                    xf[0, b] = f
            self.dw.xfrc_applied.assign(xf)
            self.mjw.step(self.mw, self.dw)
            self.d.qpos[:] = self.dw.qpos.numpy()[0]
            self.d.qvel[:] = self.dw.qvel.numpy()[0]
            mujoco.mj_forward(self.m, self.d)

    def eq_force(self):
        """Force ON each hand from the connect constraints (CPU efc layout), (2, 3)."""
        F = np.zeros((2, 3))
        if A.backend != "cpu":
            return F
        for i in range(self.d.nefc):
            if self.d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
                e = self.d.efc_id[i]
                h = 0 if self.m.equality(e).name.endswith("left") else 1
                row = i - next(k for k in range(self.d.nefc) if self.d.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
                               and self.d.efc_id[k] == e)
                if row < 3:
                    F[h, row] = self.d.efc_force[i]
        return F


def hands_at(c, yaw=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([c + np.array([-sy * TS.GRIP_Y, cy * TS.GRIP_Y, 0.0]), c - np.array([-sy * TS.GRIP_Y, cy * TS.GRIP_Y, 0.0])])


def body_com(m, d, name):
    return d.xipos[m.body(name).id].copy()


RES = {}


def rel_carrier(m, d):
    """Object CoM in the support carrier's frame."""
    cb = m.body("carrier").id
    R = d.xmat[cb].reshape(3, 3)
    return R.T @ (d.xipos[m.body("obj").id] - d.xpos[cb])


def box_support(name, build, bottom, mass, mass_body="obj"):
    out = {}
    # 1. static, 3 s
    m, d = scene(build, "support", bottom=bottom, mass=mass, mass_body=mass_body)
    r = Runner(m, d)
    c0 = rel_carrier(m, d)
    hz = np.array([0.0, 0.0, 0.96])
    for _ in range(int(3 / DT)):
        r.step(hands_at(hz))
    out["static_drift_cm"] = 100 * float(np.linalg.norm(rel_carrier(m, d) - c0))
    # 2. forward acceleration ramp (0.25 m/s^2 per s): acceleration at which the object moves > 3 cm on the hands
    m, d = scene(build, "support", bottom=bottom, mass=mass, mass_body="obj" if mass_body == "obj" else mass_body)
    r = Runner(m, d)
    x, v, a_fail = 0.0, 0.0, None
    for k in range(int(20 / DT)):
        a = 0.25 * k * DT
        v += a * DT
        x += v * DT
        r.step(hands_at(hz + np.array([x, 0, 0])))
        if np.linalg.norm(rel_carrier(m, d) - c0) > 0.03 or body_com(m, d, "obj")[2] < 0.7:
            a_fail = a
            break
    out["slip_or_tip_accel_ms2"] = a_fail
    # 3. pitch tilt of the two supports (5 deg/s about the lateral axis through their midpoint)
    m, d = scene(build, "support", bottom=bottom, mass=mass, mass_body=mass_body)
    r = Runner(m, d)
    tilt_fail = None
    for k in range(int(14 / DT)):
        th = math.radians(5.0 * k * DT)
        r.step(hands_at(hz), pitch=th)
        if np.linalg.norm(rel_carrier(m, d) - c0) > 0.03:
            tilt_fail = math.degrees(th)
            break
    out["slip_or_tip_tilt_deg"] = tilt_fail
    out["expected"] = "static drift ~0; with friction 1.0 sliding needs ~45 deg / ~9.8 m/s^2, tipping can come earlier"
    RES[name] = out


def pendulum():
    m, d = scene(TS.build_bucket, "grip", mass=4.0, mass_body="bucket")
    jx = m.joint("bucket_x").qposadr[0]
    d.qpos[jx] = math.radians(15)
    mujoco.mj_forward(m, d)
    r = Runner(m, d)
    hz = np.array([0.0, 0.0, 0.96])
    ang = []
    for _ in range(int(8 / DT)):
        r.step(hands_at(hz))
        ang.append(r.d.qpos[jx])
    ang = np.array(ang)
    zc = np.where(np.diff(np.sign(ang)) != 0)[0]
    T = 2 * np.mean(np.diff(zc)) * DT if len(zc) > 2 else float("nan")
    bid = m.body("bucket").id
    I = m.body_inertia[bid][0] + m.body_mass[bid] * np.linalg.norm(m.body_ipos[bid]) ** 2
    T_th = 2 * math.pi * math.sqrt(I / (m.body_mass[bid] * G * np.linalg.norm(m.body_ipos[bid])))
    peaks = [abs(ang[i]) for i in range(1, len(ang) - 1) if abs(ang[i]) >= abs(ang[i - 1]) and abs(ang[i]) >= abs(ang[i + 1])]
    RES["bucket"] = {"period_s": float(T), "period_theory_s": T_th,
                     "amplitude_ratio_after_8s": float(peaks[-1] / peaks[0]) if len(peaks) > 1 else None}


def pole():
    m, d = scene(TS.build_pole, "grip", mass=4.0)
    r = Runner(m, d)
    hz = np.array([0.0, 0.0, 0.96])
    for _ in range(int(2 / DT)):
        r.step(hands_at(hz))
    F = r.eq_force()
    # yaw the hands at 1 rad/s^2 for 0.5 s: torque about z from the hand forces vs I_zz alpha
    taus = []
    for k in range(int(0.5 / DT)):
        yaw = 0.5 * 1.0 * (k * DT) ** 2
        r.step(hands_at(hz, yaw))
        Fk = r.eq_force()
        taus.append(TS.GRIP_Y * (Fk[0, 0] * -1) - TS.GRIP_Y * (Fk[1, 0] * -1))
    oid = m.body("obj").id
    RES["pole"] = {"static_force_L_N": F[0].tolist(), "static_force_R_N": F[1].tolist(),
                   "expected_each_z_N": -m.body_mass[oid] * G / 2,
                   "yaw_torque_Nm_median": float(np.median(taus[20:])) if A.backend == "cpu" else None,
                   "expected_yaw_torque_Nm": float(m.body_inertia[oid].max())}


def rolling(name, build, mass, lateral, mu_r, side=False):
    m, d = scene(build, "grip", grip_body="handle", ground=True, mass=mass)
    r = Runner(m, d)
    ob = m.body("obj").id
    hz = np.array([0.0, 0.0, 0.96])
    x = v = 0.0
    prev = None
    Fx, acc = [], []
    for k in range(int(4 / DT)):
        a = 0.5 if k * DT < 0.6 else 0.0                        # accelerate to 0.3 m/s, then hold
        v += a * DT
        x += v * DT
        cvel = (d.xipos[ob] - prev) / DT if prev is not None else np.zeros(3)
        prev = d.xipos[ob].copy()
        vxy = cvel.copy(); vxy[2] = 0
        f = -mu_r * m.body_mass[ob] * G * vxy / (np.linalg.norm(vxy) + 0.05)
        xf = {ob: np.concatenate([f, np.zeros(3)])}
        dirn = np.array([0.0, 1.0, 0.0]) if side else np.array([1.0, 0.0, 0.0])
        r.step(hands_at(hz + dirn * x), xf)
        if A.backend == "cpu":
            Fx.append(-(r.eq_force().sum(0) @ dirn))
    mt = sum(m.body_mass[b] for b in range(m.nbody) if b and not m.body(b).name.startswith("hand"))
    RES[name] = {"steady_push_N": float(np.median(Fx[-200:])) if Fx else None,
                 "expected_steady_N": mu_r * m.body_mass[ob] * G * 0.3 / 0.35,
                 "accel_push_N": float(np.median(Fx[20:100])) if Fx else None,
                 "expected_accel_N": mt * 0.5 + mu_r * m.body_mass[ob] * G * 0.5,
                 "note": "steady = rolling resistance (smoothed Coulomb at 0.3 m/s); accel = m a + resistance"}


def wheelbarrow():
    m, d = scene(TS.build_wheelbarrow, "grip", grip_z=TS.H_HAND, ground=True, mass=35.0)
    r = Runner(m, d)
    hz = np.array([0.0, 0.0, 0.96])
    for _ in range(int(2 / DT)):
        r.step(hands_at(hz))
    F = r.eq_force()
    ob, wb = m.body("obj").id, m.body("wheel").id
    M = m.body_mass[ob] + m.body_mass[wb]
    xc = (m.body_mass[ob] * d.xipos[ob][0] + m.body_mass[wb] * d.xipos[wb][0]) / M
    share = (d.xpos[wb][0] - xc) / (d.xpos[wb][0] - 0.0)
    RES["wheelbarrow"] = {"hands_vertical_N": float(F[:, 2].sum()), "expected_lever_rule_N": float(-M * G * share)}


def drop():
    m, d = scene(TS.build_drop, "support", bottom=0.11, mass=4.0, mass_body="ball")
    r = Runner(m, d)
    hz = np.array([0.0, 0.0, 0.96])
    bb = m.body("ball").id
    zs, vz = [], []
    for _ in range(int(2 / DT)):
        r.step(hands_at(hz))
        zs.append(d.xipos[bb][2]); vz.append(d.qvel[m.jnt_dofadr[m.body_jntadr[bb]] + 2])
    ob = m.body("obj").id
    RES["drop"] = {"ball_impact_speed_ms": float(-min(vz)), "expected_ms": math.sqrt(2 * G * 0.45) if True else None,
                   "box_still_on_hands": bool(d.xipos[ob][2] > 0.9), "ball_settled_in_box": bool(abs(zs[-1] - d.xipos[ob][2]) < 0.2)}


def main():
    if A.only:
        for k in A.only.split(","):
            if k == "water":
                box_support("water", TS.build_water, 0.12, None)
        print(json.dumps(RES, indent=1))
        if A.out:
            json.dump(RES, open(A.out, "w"), indent=1)
        return
    box_support("box", lambda s: TS.build_box(s, closed=True, inner=(0.30, 0.40, 0.22)), 0.12, 5.0)
    box_support("tray", TS.build_tray, 0.035, 3.0, mass_body="ball")
    box_support("water", TS.build_water, 0.12, None)
    pendulum()
    pole()
    if A.backend == "cpu":
        rolling("trolley_40kg", TS.build_trolley, 40.0, True, 0.03)
        rolling("sidecart_45kg_sideways", lambda s: TS.build_trolley(s, lateral=False), 45.0, False, 0.05, side=True)
        wheelbarrow()
        drop()
    print(json.dumps(RES, indent=1))
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(RES, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
