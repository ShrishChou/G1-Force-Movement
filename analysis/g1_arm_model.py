"""Shared plain-MuJoCo G1 model for the Part-A physics checks (no policy, CPU only).

The robot is compiled through mjlab's Entity so actuator gains, effort limits, armature and
the injected `{side}_hand_grasp` sites are exactly the training ones (constants.py /
g1_base/constants.py). Everything after compilation is plain `mujoco`.
"""
from __future__ import annotations

import numpy as np
import mujoco

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
PELVIS_Z = 0.76


def compile_g1(fixed_base: bool = False, no_contacts: bool = False) -> mujoco.MjModel:
    import humanoid_carry_mjlab.registry  # noqa: F401  (import order avoids a circular import)
    from mjlab.entity import Entity
    from humanoid_carry_mjlab.constants import get_g1_robot_cfg

    spec = Entity(get_g1_robot_cfg()).spec
    if fixed_base:
        for j in list(spec.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(j)
        for k in list(spec.keys):
            spec.delete(k)
        spec.body("pelvis").pos = [0, 0, PELVIS_Z]
    m = spec.compile()
    if no_contacts:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


def default_qpos(m: mujoco.MjModel) -> np.ndarray:
    """KNEES_BENT keyframe (training init state)."""
    import humanoid_carry_mjlab.registry  # noqa: F401
    import re
    from humanoid_carry_mjlab.constants import get_g1_robot_cfg

    q = m.qpos0.copy()
    if m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        q[:7] = [0, 0, PELVIS_Z, 1, 0, 0, 0]
    for pat, val in get_g1_robot_cfg().init_state.joint_pos.items():
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name and re.fullmatch(pat, name):
                q[m.jnt_qposadr[j]] = val
    return q


def arm_dofs(m: mujoco.MjModel, side: str) -> np.ndarray:
    return np.array([m.jnt_dofadr[m.joint(f"{side}_{n}_joint").id] for n in ARM_JOINTS])


def arm_qadr(m: mujoco.MjModel, side: str) -> np.ndarray:
    return np.array([m.jnt_qposadr[m.joint(f"{side}_{n}_joint").id] for n in ARM_JOINTS])


def actuator_for_joint(m: mujoco.MjModel, jname: str) -> int:
    jid = m.joint(jname).id
    for i in range(m.nu):
        if m.actuator_trnid[i, 0] == jid:
            return i
    raise KeyError(jname)


def joint_gains(m: mujoco.MjModel, jnames) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(K, D, effort limit) of the position actuators driving `jnames`."""
    a = [actuator_for_joint(m, j) for j in jnames]
    K = m.actuator_gainprm[a, 0].copy()
    D = -m.actuator_biasprm[a, 2].copy()
    lim = m.actuator_forcerange[a, 1].copy()
    return K, D, lim


def pelvis_frame(m, d):
    b = m.body("pelvis").id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def solve_arm_ik(m, q, side, target_pelvis, nominal=None, iters=400, damping=1e-2, w_null=0.05):
    """Damped least squares on one arm's 7 joints for the hand-site position (pelvis frame).

    A null-space pull toward `nominal` (default: zeros on the wrist, current elsewhere) picks a
    natural elbow-down solution. Joint limits are clamped each step.
    """
    d = mujoco.MjData(m)
    q = q.copy()
    qadr, dofs = arm_qadr(m, side), arm_dofs(m, side)
    site = m.site(f"{side}_hand_grasp").id
    jids = [m.joint(f"{side}_{n}_joint").id for n in ARM_JOINTS]
    lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
    nom = q[qadr].copy() if nominal is None else np.asarray(nominal, float)
    jac = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p0, R = pelvis_frame(m, d)
        x = R.T @ (d.site_xpos[site] - p0)
        err = np.asarray(target_pelvis) - x
        mujoco.mj_jacSite(m, d, jac, None, site)
        J = (R.T @ jac)[:, dofs]
        JJt = J @ J.T + damping * np.eye(3)
        dq = J.T @ np.linalg.solve(JJt, err)
        N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (w_null * (nom - q[qadr]))
        q[qadr] = np.clip(q[qadr] + dq, lo, hi)
        if np.linalg.norm(err) < 1e-4:
            break
    return q, float(np.linalg.norm(err))
