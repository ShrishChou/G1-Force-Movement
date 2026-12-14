#!/usr/bin/env python
"""Task simulations with real objects for the force walker (EXPERIMENT_LOG §9).

The walker (a Stage-1 palm-force policy) holds a real MuJoCo object and follows a path. The object is a free body
(or several) added to the scene. Objects collide with the floor and with each other, not with the robot: the only
coupling between hand and object is a grasp, one MuJoCo connect constraint per palm (palm site <-> grip site on the
object, solref 0.02 s / 1; switched on at 2 s; it breaks, i.e. the object is dropped, above 300 N or 8 cm stretch held
0.1 s). Its force, read from the constraint solver every physics substep, enters the walker exactly as in training: as the force ON each hand (palm-wrench action: applied at the palm, -J^T F feedforward on waist + arms,
oracle force observation). For grasped objects the one rotation two point grips cannot hold, about the line through
the two grips, is held by a torque on the object (a wrist torque the robot does not have; its size is reported).

Modes: aware = the walker gets the object's load (constraint force minus the internal squeeze along the grip axis,
low-pass 0.5 s) as its force observation + feedforward; raw = it gets the constraint force as is; blind = no force
observation, no feedforward (the walker only feels the object through its joints).

Each task runs 32 envs = 4 load levels x 4 paths x 2 repeats. Timeline: settle 2 s (object kinematically attached),
grasp closes at 2.0 s, the load is handed over (support fading) 2.0-3.0 s, stand holding to 4.0 s, follow the path at 0.3 m/s, stand 2.5 s at the end.

Usage: python eval/tasks_sim.py --ckpt <model.pt> --task trolley --out <dir> [--video-dir <dir>] [--modes aware,blind]
       python eval/tasks_sim.py --report <dir>/*/tasks_*.json --md <out.md>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt")
ap.add_argument("--task")
ap.add_argument("--out")
ap.add_argument("--modes", default="known,measured,blind",
                help="known: told the object's static load (weight split by the lever rule, live CoM) at once, plus the "
                "low-passed measured remainder; measured (= 'aware' in older results): low-passed measured load only; "
                "raw: unfiltered measured force; blind: no force input, no feedforward")
ap.add_argument("--ff-tau", type=float, default=0.5, help="aware mode: low-pass time constant of the load fed to the walker (s)")
ap.add_argument("--video-dir", default="")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--speed", type=float, default=0.3)
ap.add_argument("--no-grasp", action="store_true", help="control: never close the grasp (empty hands)")
ap.add_argument("--report", nargs="*")
ap.add_argument("--md", default="")
ap.add_argument("--n-env", type=int, default=32, help="robots: level i % 4, path (i // 4) % 4, trial i // 16")
ap.add_argument("--load-rate", type=float, default=10.0, help="weight fade-in rate, N/s per hand (heavier = longer)")
ap.add_argument("--palm-override", default="auto", help="support tasks: hold palms up with a wrist override "
                "(auto = only for walkers without the orientation command)")
ap.add_argument("--palm-geom", default="mitten", choices=("mitten", "plate"),
                help="support contact: the G1 mitten capsule, or a 9 x 7 cm flat palm plate on each hand (§14)")
ap.add_argument("--body-contact", type=int, default=1, help="support tasks: torso / elbow / forearm collide with the "
                "object (1), or only the hands (0, before §15)")
ap.add_argument("--support-fwd", type=float, default=0.06, help="support tasks: object placed this far ahead of the hands")
ap.add_argument("--grasp-mode", default="auto", choices=("auto", "connect"),
                help="connect: support objects are gripped at the palm contact points (upper-bound diagnostic)")
ap.add_argument("--video-envs", default="", help="envs to film, ; separated (env i: level i % 4, path (i // 4) % 4)")
ap.add_argument("--debug", action="store_true", help="print env 0..3 state every 0.5 s")
A = ap.parse_args()

N_ENV = 32
H_HAND = 0.96            # nominal palm height above the floor (m) used to build floor-standing objects
GRIP_Y = 0.15
CASTER_MODEL = os.environ.get("TASK_CASTER_MODEL", "hinge")    # hinge (benchmark) | frictionless (§16 check / calibrated)
FIX_PELVIS = os.environ.get("TASK_FIX_PELVIS", "0") == "1"      # §16 ladder: pelvis pinned from 0.5 s (arms / IK only)
SUPPORT_DIAG = os.environ.get("TASK_SUPPORT_DIAG", "0") == "1"  # §16 ladder: per-step support traces (npz)
F_BREAK, X_BREAK = 300.0, 0.08          # grasp breaks (object dropped) above this force / stretch for 0.1 s
K_ROT, D_ROT, TAU_MAX = 60.0, 4.0, 20.0
T_ENG, T_RAMP, T_HAND, T_START, T_TAIL = 1.5, 0.5, 2.5, 5.5, 2.5   # grasp, ramp, (unused), walk (reset per run), tail
T_SETTLE = 2.0                                     # standing with the full load before walking (s)
PALM_GAP = 0.004                                   # object placed this far above the palm surface at release
# The object's weight comes in smoothly (cosine) from T_ENG to T_ENG + T_HAND for every task, ground objects too
# (gravity compensation on the object fading out); the robot then stands loaded for 2 s before walking.
C2 = dict(contype=2, conaffinity=2)          # (geom priority makes MuJoCo-Warp return NaN at the first step)


# ------------------------------------------------------------------------------------------------- paths
def _resample(pts, ds=0.02):
    import numpy as np
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] / ds) + 1)
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], 1)


def _arc(start, heading, radius, angle, n=60):
    import numpy as np
    cx = start[0] - radius * math.sin(heading) * np.sign(angle)
    cy = start[1] + radius * math.cos(heading) * np.sign(angle)
    a0 = math.atan2(start[1] - cy, start[0] - cx)
    a = a0 + np.linspace(0, angle, n)
    return np.stack([cx + radius * np.cos(a), cy + radius * np.sin(a)], 1)


def make_path(name):
    """-> (points (P, 2) in the start frame, heading mode, face offset rad). Heading 'tangent': the robot faces along
    the path + offset; 'fixed': it keeps its start heading (walks sideways / backward / diagonally as needed)."""
    import numpy as np
    if name == "straight":
        return _resample([(0, 0), (3.0, 0)]), "tangent", 0.0
    if name == "straight_stop":
        return _resample([(0, 0), (2.4, 0)]), "tangent", 0.0
    if name in ("left90", "right90"):
        sg = 1 if name == "left90" else -1
        a = _arc((1.0, 0.0), 0.0, 1.2, sg * math.pi / 2)
        end = a[-1]
        pts = np.concatenate([[(0, 0), (1.0, 0)], a, [end + np.array([0, sg * 1.0])]])
        return _resample(pts), "tangent", 0.0
    if name == "scurve":
        x = np.linspace(0, 3.5, 200)
        return _resample(np.stack([x, 0.6 * (x / 3.5 - np.sin(2 * np.pi * x / 3.5) / (2 * np.pi))], 1)), "tangent", 0.0
    if name == "omni":       # fixed heading: forward, left (sideways), back-left diagonal, backward
        return _resample([(0, 0), (1.0, 0), (1.0, 0.8), (0.4, 1.4), (-0.4, 1.4)]), "fixed", 0.0
    if name == "back":
        return _resample([(0, 0), (-2.5, 0)]), "tangent", math.pi
    if name in ("back_left", "back_right"):
        sg = 1 if name == "back_left" else -1
        a = _arc((-0.6, 0.0), math.pi, 1.5, -sg * math.pi / 3)
        return _resample(np.concatenate([[(0, 0), (-0.6, 0)], a])), "tangent", math.pi
    if name in ("side_left", "side_right"):
        sg = 1 if name == "side_left" else -1
        return _resample([(0, 0), (0, sg * 2.4)]), "tangent", -sg * math.pi / 2
    if name in ("arc_left", "arc_right"):
        sg = 1 if name == "arc_left" else -1
        a = _arc((0.5, 0.0), 0.0, 2.0, sg * math.pi / 3)
        return _resample(np.concatenate([[(0, 0), (0.5, 0)], a])), "tangent", 0.0
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------- objects
def _box(body, name, size, pos, mass, rgba, **kw):
    import mujoco
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, mass=mass,
                         rgba=rgba, **{**C2, **kw})


def _sphere(body, name, r, pos, mass, rgba, **kw):
    import mujoco
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=pos, mass=mass,
                         rgba=rgba, **{**C2, **kw})


def _caster(body, name, r, pos, mass, rgba):
    """Caster that really rolls (two hinges, any direction): MuJoCo mixes contact friction as the max of the two geoms, so a
    fixed 'frictionless' sphere still slides on the floor at the floor's friction (1.0). Rolling resistance is applied
    separately (extra_forces)."""
    import mujoco
    c = body.add_body(name=name, pos=pos)
    if CASTER_MODEL == "frictionless":                                  # §16 calibrated set: no hinges, contact friction 0
        c.add_geom(name=f"{name}_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], mass=mass, rgba=rgba,
                   condim=1, priority=1, **C2)                         # priority: this geom sets condim 1 (no friction)
        return c
    for k, ax in (("rx", [1, 0, 0]), ("ry", [0, 1, 0])):                 # two hinges, not a ball joint: ball
        c.add_joint(name=f"{name}_{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax,   # joints blew up in MuJoCo-Warp
                    damping=0.0005, armature=0.001)
    c.add_geom(name=f"{name}_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], mass=mass, rgba=rgba,
               friction=[1.0, 0.005, 0.0001], **C2)
    return c


def _capsule(body, name, r, p0, p1, mass, rgba, **kw):
    import mujoco
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0], fromto=list(p0) + list(p1),
                         mass=mass, rgba=rgba, **{**C2, **kw})


def _handle_on_slide(parent, z):
    """Handle bar (mass 0.5 kg) on a vertical slide joint: the hands hold it at whatever height they are."""
    import mujoco
    h = parent.add_body(name="handle", pos=[0, 0, z])
    if os.environ.get("TASK_NO_SLIDE", "0") != "1":                    # diagnostic: rigid handle
        h.add_joint(name="handle_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-0.2, 0.2],
                    limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=float(os.environ.get("TASK_SLIDE_DAMP", "40")))
    _capsule(h, "handle_bar", 0.016, (0, -0.25, 0), (0, 0.25, 0), 0.5, (0.85, 0.85, 0.85, 1))
    return h


def build_trolley(spec, lateral=True):
    """Hand trolley: chassis 0.7 x 0.5 m ahead of the handle, 4 low-friction ball casters; with fixed rear wheels the
    rear axle resists sideways sliding (applied as a damping force, see extra_trolley)."""
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    _box(b, "deck", [0.35, 0.25, 0.02], [0.55, 0, 0.30], 12.0, (0.2, 0.4, 0.8, 1))
    _box(b, "cargo", [0.25, 0.2, 0.15], [0.55, 0, 0.47], 10.0, (0.8, 0.6, 0.3, 1))
    for i, (x, y) in enumerate([(0.3, 0.22), (0.3, -0.22), (0.8, 0.22), (0.8, -0.22)]):
        _caster(b, f"caster{i}", 0.06, [x, y, 0.06], 0.3, (0.1, 0.1, 0.1, 1))   # rolling resistance: applied force
    _capsule(b, "post_l", 0.015, (0.2, 0.25, 0.3), (0.05, 0.25, H_HAND - 0.05), 0.4, (0.6, 0.6, 0.6, 1))
    _capsule(b, "post_r", 0.015, (0.2, -0.25, 0.3), (0.05, -0.25, H_HAND - 0.05), 0.4, (0.6, 0.6, 0.6, 1))
    _handle_on_slide(b, H_HAND)


def build_sled(spec):
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    _box(b, "sled", [0.3, 0.28, 0.115], [0.55, 0, 0.145], 10.0, (0.5, 0.35, 0.2, 1), contype=0, conaffinity=0)
    for i, (x, y) in enumerate([(0.3, 0.22), (0.3, -0.22), (0.8, 0.22), (0.8, -0.22)]):   # hidden rolling skids:
        _caster(b, f"skid{i}", 0.03, [x, y, 0.03], 0.1, (0.3, 0.2, 0.1, 1))               # friction 0.3 is applied
    _capsule(b, "post_l", 0.015, (0.3, 0.25, 0.24), (0.05, 0.25, H_HAND - 0.05), 0.4, (0.6, 0.6, 0.6, 1),
             contype=0, conaffinity=0)
    _capsule(b, "post_r", 0.015, (0.3, -0.25, 0.24), (0.05, -0.25, H_HAND - 0.05), 0.4, (0.6, 0.6, 0.6, 1),
             contype=0, conaffinity=0)
    _handle_on_slide(b, H_HAND)


def build_box(spec, closed=True, inner=(0.30, 0.26, 0.22), shell=1.5, name="obj", offset_x=0.0):
    """Box with walls as separate geoms, grips on the outer side faces at the box centre."""
    b = spec.worldbody.add_body(name=name, pos=[0, 0, 0])
    b.add_freejoint(name=f"{name}_free")
    hx, hy, hz, t = inner[0] / 2, inner[1] / 2, inner[2] / 2, 0.01
    walls = [("bottom", [hx + t, hy + t, t / 2], [0, 0, -hz - t / 2]),
             ("wall_f", [t / 2, hy + t, hz], [hx + t / 2, 0, 0]), ("wall_b", [t / 2, hy + t, hz], [-hx - t / 2, 0, 0]),
             ("wall_l", [hx, t / 2, hz], [0, hy + t / 2, 0]), ("wall_r", [hx, t / 2, hz], [0, -hy - t / 2, 0])]
    if closed:
        walls.append(("lid", [hx + t, hy + t, t / 2], [0, 0, hz + t / 2]))
    m = shell / len(walls)
    for n, s, p in walls:
        _box(b, f"{name}_{n}", s, [p[0] + offset_x, p[1], p[2]], m, (0.75, 0.55, 0.3, 0.45 if closed else 0.9))
    return b


WATER_MODEL = os.environ.get("TASK_WATER_MODEL", "slosh")
# §15: the 40-sphere water went NaN on the GPU at rest with every contact setting tried (condim 1/3, friction 0-0.2).
# Default is the standard equivalent mechanical slosh model (Abramson, NASA SP-106): half the liquid mass moves as a
# pendulum (first lateral mode of a 0.30 x 0.40 m tank half full: 1.2-1.5 Hz -> length 0.14 m, damping ratio ~0.05),
# the other half is rigid with the box. TASK_WATER_MODEL=spheres keeps the particle water (CPU only).
WATER_BODIES = ("water_slosh", "water_fixed") if WATER_MODEL == "slosh" else tuple(f"drop{k}" for k in range(40))


def build_water(spec):
    b = build_box(spec, closed=True, inner=(0.30, 0.40, 0.22), shell=1.0)
    if WATER_MODEL == "slosh":
        import mujoco
        nc = dict(contype=0, conaffinity=0)
        fx = b.add_body(name="water_fixed", pos=[0, 0, -0.055])
        fx.add_geom(name="water_fixed_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.14, 0.19, 0.05], mass=1.0,
                    rgba=(0.2, 0.5, 1.0, 0.35), **nc)
        pv = b.add_body(name="water_slosh", pos=[0, 0, 0.06])
        for k, ax in (("sx", [1, 0, 0]), ("sy", [0, 1, 0])):
            pv.add_joint(name=f"water_{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, range=[-0.6, 0.6],
                         limited=True, damping=0.04, armature=0.002)
        pv.add_geom(name="water_slosh_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04, 0, 0], pos=[0, 0, -0.14],
                    mass=1.0, rgba=(0.2, 0.5, 1.0, 0.9), **nc)
        return
    k = 0
    for iz in range(2):
        for iy in range(4):
            for ix in range(5):
                s = spec.worldbody.add_body(name=f"drop{k}", pos=[-0.11 + 0.055 * ix, -0.0825 + 0.055 * iy,
                                                                   -0.085 + 0.05 * iz])
                s.add_freejoint(name=f"drop{k}_free")
                cd = int(os.environ.get("TASK_WATER_CONDIM", "1"))
                fr = float(os.environ.get("TASK_WATER_FRICTION", "0.0"))
                _sphere(s, f"drop{k}_g", 0.022, [0, 0, 0], 0.1, (0.2, 0.5, 1.0, 0.9), condim=cd,
                        friction=[fr, 0.005 if fr else 0.0, 0.0001 if fr else 0.0])
                k += 1


def build_drop(spec):
    build_box(spec, closed=False, inner=(0.30, 0.40, 0.20), shell=1.5)
    s = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.45])
    s.add_freejoint(name="ball_free")
    _sphere(s, "ball_g", 0.07, [0, 0, 0], 3.0, (0.9, 0.2, 0.2, 1), friction=[0.6, 0.005, 0.0001])


def build_tray(spec):
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    _box(b, "tray", [0.12, 0.35, 0.005], [0, 0, -0.03], 0.8, (0.7, 0.7, 0.7, 1))
    for n, s, p in [("rim_f", [0.005, 0.35, 0.03], [0.125, 0, 0]), ("rim_b", [0.005, 0.35, 0.03], [-0.125, 0, 0]),
                    ("rim_l", [0.12, 0.005, 0.03], [0, 0.355, 0]), ("rim_r", [0.12, 0.005, 0.03], [0, -0.355, 0])]:
        _box(b, n, s, p, 0.05, (0.6, 0.6, 0.6, 1))
    s = spec.worldbody.add_body(name="ball", pos=[0, 0.0, 0.035])
    s.add_freejoint(name="ball_free")
    _sphere(s, "ball_g", 0.06, [0, 0, 0], 3.0, (0.9, 0.2, 0.2, 1), friction=[0.8, 0.02, 0.0002])


def build_pole(spec):
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    _capsule(b, "pole", 0.02, (0, -0.85, 0), (0, 0.85, 0), 1.0, (0.6, 0.45, 0.25, 1))   # uniform 1.7 m pole


def build_bucket(spec):
    import mujoco
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    _capsule(b, "bar", 0.018, (0, -0.25, 0), (0, 0.25, 0), 0.5, (0.85, 0.85, 0.85, 1))
    k = b.add_body(name="bucket", pos=[0, 0, 0])
    for kk, ax in (("x", [1, 0, 0]), ("y", [0, 1, 0])):                  # swings both ways (two hinges; a ball
        k.add_joint(name=f"bucket_{kk}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, damping=0.05, armature=0.002)
    _capsule(k, "rope", 0.004, (0, 0, 0), (0, 0, -0.35), 0.01, (0.3, 0.3, 0.3, 1), contype=0, conaffinity=0)
    k.add_geom(name="pail", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.1, 0.09, 0], pos=[0, 0, -0.44], mass=4.0,
               rgba=(0.3, 0.6, 0.3, 1), **C2)


def build_wheelbarrow(spec):
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0])
    b.add_freejoint(name="obj_free")
    wz = 0.18
    _capsule(b, "rail_l", 0.018, (0, 0.15, H_HAND), (1.0, 0.12, wz), 1.0, (0.4, 0.4, 0.4, 1), contype=0, conaffinity=0)
    _capsule(b, "rail_r", 0.018, (0, -0.15, H_HAND), (1.0, -0.12, wz), 1.0, (0.4, 0.4, 0.4, 1), contype=0, conaffinity=0)
    _box(b, "tub", [0.25, 0.22, 0.12], [0.8, 0, 0.5], 20.0, (0.8, 0.3, 0.2, 1), contype=0, conaffinity=0)
    import mujoco
    w = b.add_body(name="wheel", pos=[1.0, 0, wz])
    w.add_joint(name="wheel_axle", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=0.05)
    w.add_geom(name="wheel_g", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[wz, 0.03, 0], quat=[0.7071068, 0.7071068, 0, 0],
               mass=1.0, rgba=(0.1, 0.1, 0.1, 1), friction=[0.9, 0.01, 0.0005], **C2)


@dataclass
class Task:
    name: str
    build: object
    grip_body: str = "obj"
    ground: bool = False            # object stands on the floor (positioned at its built height)
    hold_rot: bool = True           # torque about the grip axis (grasped objects)
    grip_z: float = 0.0             # grips at (0, +-0.15, grip_z) in the grip body's frame
    mass_body: str = "obj"          # body whose mass is the load level
    masses: tuple = (2.0, 5.0, 8.0, 12.0)
    mass_bodies_all: tuple = ()     # several bodies share the level (water drops): mass / count each
    paths: tuple = ("straight", "left90", "scurve", "right90")
    extra: str = ""
    note: str = ""
    camera_distance: float = 2.6
    grip: str = "down"              # palm orientation commanded to walkers trained with CARRY_HAND_ORIENT=1
    grasp: str = "connect"          # connect: hands grip it (site-to-site); support: it rests on upturned palms
    bottom: float = 0.0             # support: object origin to its underside (m)
    load_share: float = 1.0         # share of the object weight on the hands (for the fade-in duration)
    support: str = ""               # known-load model: "" hands carry it all; "slide" hands carry the handle only;
    #                                 "wheel" / "far": second support at the wheel / the partner's end (lever rule)


TASKS = {
    "trolley": Task("trolley", build_trolley, grip_body="handle", support="slide", ground=True, hold_rot=False, masses=(20, 40, 60, 80),
                    extra="trolley", note="hand trolley, fixed rear wheels at the handle end (lateral damping 400 N s/m "
                    "at that axle), rolling resistance 0.03 m g; load = chassis + cargo mass (kg)", camera_distance=3.2),
    "trolley_swivel": Task("trolley_swivel", lambda s: build_trolley(s, lateral=False), grip_body="handle", support="slide", ground=True,
                           hold_rot=False, masses=(20, 40, 60, 80), extra="swivel", note="the same trolley on four swivel "
                           "casters (no sideways resistance; rolling resistance 0.03 m g)", camera_distance=3.2),
    "box": Task("box", lambda s: build_box(s, closed=True, inner=(0.30, 0.40, 0.22)), masses=(2, 5, 8, 12),
                grip="up", grasp="support", bottom=0.12, hold_rot=False,
                paths=("straight", "left90", "omni", "back"),
                note="closed box (0.32 x 0.42 x 0.24 m) resting on the upturned palms, not attached; mass (kg)"),
    "water": Task("water", build_water, masses=(2, 4, 6, 8), grip="up", grasp="support", bottom=0.12, hold_rot=False, mass_body="", mass_bodies_all=WATER_BODIES,
                  paths=("straight_stop", "left90", "scurve", "omni"),
                  note="closed box (1 kg) with 40 frictionless spheres sloshing inside; level = total sphere mass (kg)"),
    "drop": Task("drop", build_drop, mass_body="ball", masses=(2, 3, 4, 6), grip="up", grasp="support", bottom=0.11, hold_rot=False, paths=("straight", "left90", "omni", "back"),
                 extra="drop", note="open box (1.5 kg); a ball is released 0.45 m above it at path start + 3 s; "
                 "level = ball mass (kg)"),
    "tray": Task("tray", build_tray, mass_body="ball", masses=(2, 3, 4, 6), grip="up", grasp="support", bottom=0.035, hold_rot=False, paths=("scurve", "left90", "right90", "omni"),
                 note="0.7 m tray across the hands with a ball rolling sideways (shifting, one-sided load); level = "
                 "ball mass (kg)"),
    "sled": Task("sled", build_sled, grip_body="handle", support="slide", ground=True, hold_rot=False, masses=(5, 10, 15, 20), extra="sled",
                 paths=("back", "back_left", "back_right", "back"), note="sled with friction 0.3 dragged while walking "
                 "backward; level = sled mass (kg)", camera_distance=3.2),
    "collab": Task("collab", lambda s: build_box(s, closed=True, inner=(1.2, 0.26, 0.06), shell=1.0, offset_x=0.6), support="far", load_share=0.5, masses=(6, 10, 14, 18),
                   paths=("straight", "left90", "scurve", "right90"), extra="partner", hold_rot=False,
                   note="1.2 m stretcher; the far end is held by a partner (spring) who walks the path at 0.3 m/s; the "
                   "robot follows the pull it feels (admittance 80 N s/m); level = stretcher mass (kg)",
                   camera_distance=3.4),
    "pole": Task("pole", build_pole, mass_body="obj", masses=(2, 4, 6, 8), hold_rot=False, paths=("straight", "left90", "scurve", "omni"),
                 note="uniform 1.7 m pole gripped in both hands at its centre (+-0.15 m); goal: carry it without "
                 "oscillating; level = pole mass (kg)", camera_distance=3.0),
    "bucket": Task("bucket", build_bucket, mass_body="bucket", masses=(2, 4, 6, 8), hold_rot=False,
                   paths=("straight_stop", "left90", "scurve", "omni"),
                   note="bar held in both hands, a bucket swinging 0.44 m below it on a ball joint; level = bucket "
                   "mass (kg)"),
    "wheelbarrow": Task("wheelbarrow", build_wheelbarrow, support="wheel", load_share=0.3, ground=True, hold_rot=False, masses=(15, 25, 35, 45), grip_z=H_HAND,
                        paths=("straight", "arc_left", "scurve", "arc_right"),
                        note="wheelbarrow, one wheel 1 m ahead, load over the wheel (hands carry ~23 %), the hands lift the rear; "
                        "level = frame + load mass (kg)",
                        camera_distance=3.2),
    "sidecart": Task("sidecart", lambda s: build_trolley(s, lateral=False), grip_body="handle", support="slide", ground=True,
                     hold_rot=False, masses=(20, 30, 45, 60), paths=("side_left", "side_right", "side_left", "side_right"),
                     extra="cart", note="cart on free casters pushed while walking sideways (rolling resistance "
                     "0.05 m g + 30 N s/m); level = cart mass (kg)", camera_distance=3.2),
}


# ------------------------------------------------------------------------------------------------- simulation
def run():
    os.environ.update({"CARRY_UNCAPPED": "1", "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_SCHEDULE": "0",
                       "CARRY_PALM_WRENCH_FF": os.environ.get("CARRY_PALM_WRENCH_FF", "1"), "CARRY_PALM_WRENCH_OBS": "1"})
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "eval"))
    import baseline_eval as be  # noqa: F401  (harness env vars, src path)
    import mujoco
    import numpy as np
    import torch
    import humanoid_carry_mjlab.registry  # noqa: F401
    import mjlab.tasks  # noqa: F401
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import RecomputeLevel
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.lab_api.math import quat_apply, quat_mul, quat_conjugate

    T = TASKS[A.task]
    if A.grasp_mode == "connect" and T.grasp == "support":   # upper bound: gripped at its sides, pitch held
        import dataclasses
        T = dataclasses.replace(T, grasp="connect", hold_rot=True)
    task_id = "Humanoid-ForceReactive-Flat-Unitree-G1"
    cfg = load_env_cfg(task_id, play=True)
    cfg.scene.num_envs = A.n_env
    cfg.seed = A.seed
    cfg.sim.nconmax = 640
    cfg.sim.njmax = 4000
    prev_fn = cfg.scene.spec_fn

    def spec_fn(spec):
        if prev_fn is not None:
            prev_fn(spec)
        for bd in spec.bodies:                                  # floor: own group so objects hit it, not the robot
            if bd.name.startswith("terrain"):
                for g in bd.geoms:
                    g.contype, g.conaffinity = 3, 3
        T.build(spec)
        if T.grasp == "support" and A.palm_geom == "plate":   # a flat palm the size of a human palm
            for side, sg in (("left", -1.0), ("right", 1.0)):
                wb = spec.body(f"robot/{side}_wrist_yaw_link")
                wb.add_geom(name=f"robot/{side}_palm_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.005, 0.035],
                            pos=[0.11, sg * 0.03, 0.0], contype=2, conaffinity=2, condim=4, mass=0.0,
                            friction=[1.0, 0.02, 0.0001], rgba=(0.9, 0.6, 0.2, 1))
        if T.grasp == "support" and A.body_contact:            # carried against the chest / forearms like a person
            for gname in ("torso_collision", "left_elbow_yaw_collision", "right_elbow_yaw_collision",
                          "left_wrist_collision", "right_wrist_collision"):
                g = spec.geom(f"robot/{gname}")
                if g is not None:
                    g.contype, g.conaffinity = int(g.contype) | 2, int(g.conaffinity) | 2
        if T.grasp == "support":                                # palms touch the object (contact only)
            for side in ("left", "right"):
                g = spec.geom(f"robot/{side}_hand_collision")
                g.contype, g.conaffinity = int(g.contype) | 2, int(g.conaffinity) | 2
                g.condim, g.friction = 4, [1.0, 0.02, 0.0001]
        gbody = spec.body(T.grip_body)                          # grasp = site-to-site connect constraint
        for side, sg in (("left", 1.0), ("right", -1.0)):
            gbody.add_site(name=f"grip_{side}", pos=[0.0, sg * GRIP_Y, T.grip_z], size=[0.012, 0, 0],
                           rgba=(0.1, 0.9, 0.2, 1))
            spec.add_equality(name=f"grasp_{side}", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE,
                              name1=f"robot/{side}_hand_grasp", name2=f"grip_{side}", active=False,
                              solref=[0.02, 1.0])
    cfg.scene.spec_fn = spec_fn
    video = bool(A.video_dir)
    if video:
        v = cfg.viewer
        v.width, v.height, v.distance, v.elevation, v.azimuth, v.max_extra_envs = 720, 540, T.camera_distance, -18.0, -55.0, 0
    agent = load_rl_cfg(task_id)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array" if video else None)
    env.cfg.episode_length_s = 1e4
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(task_id)(venv, asdict(agent), device="cuda:0")
    policy = be.load_policy(runner, A.ckpt)
    rig = be.Rig(env)
    act = env.action_manager.get_term("joint_pos")
    from humanoid_carry_mjlab.mdp import hand_orient as HO
    LIMV = act._lim_v
    adof = (LIMV > 0).nonzero(as_tuple=False).flatten()
    _mm = env.sim.mj_model
    dof_names = [_mm.joint(int(_mm.dof_jntid[int(k)])).name for k in adof.tolist()]
    leg = torch.tensor([any(x in nm for x in ("hip", "knee", "ankle")) for nm in dof_names], device=env.device)
    VLIM = {"hip_pitch": 32.0, "hip_yaw": 32.0, "waist_yaw": 32.0, "hip_roll": 20.0, "knee": 20.0, "wrist_pitch": 22.0,
            "wrist_yaw": 22.0}
    vlim = torch.tensor([next((v for k, v in VLIM.items() if k in nm), 37.0) for nm in dof_names], device=env.device)
    orient_policy = os.environ.get("CARRY_HAND_ORIENT", "0") == "1"
    override = (A.palm_override == "on") or (A.palm_override == "auto" and not orient_policy)
    if True:                                                              # task grip: commanded (orientation walkers) and measured (all)
        gl_, gr_, gf_ = HO.GRIPS[T.grip]
        nn = torch.tensor([gl_, gr_], device=env.device).expand(env.num_envs, 2, 3).clone()
        ff = torch.tensor([gf_, gf_], device=env.device).expand(env.num_envs, 2, 3).clone()
        HO.set_targets(env, nn, ff)
    print(f"orientation command: {'grip ' + T.grip if orient_policy else 'none (walker has no orientation input)'}; "
          f"palm-up wrist override: {override and T.grasp == 'support'}", flush=True)
    dev, N = env.device, env.num_envs
    m = env.sim.mj_model
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    gb = bid(T.grip_body)
    root_body = bid("obj") if bid("obj") >= 0 else bid("box")
    # free bodies of the task (everything added after the robot): initial pose in the grip frame = spec pose
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body(m.jnt_bodyid[j]).name
            and not m.body(m.jnt_bodyid[j]).name.startswith("robot")]
    free_body = [int(m.jnt_bodyid[j]) for j in free]
    free_adr = torch.tensor([int(m.jnt_qposadr[j]) for j in free], device=dev)
    free_vadr = torch.tensor([int(m.jnt_dofadr[j]) for j in free], device=dev)
    p0 = torch.tensor(np.array([m.qpos0[a:a + 3] for a in free_adr.tolist()]), device=dev, dtype=torch.float32)
    q0 = torch.tensor(np.array([m.qpos0[a + 3:a + 7] for a in free_adr.tolist()]), device=dev, dtype=torch.float32)
    other = [j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
             and not m.body(m.jnt_bodyid[j]).name.startswith("robot")]
    slide = [j for j in other if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    obj_bodies = sorted(set(free_body) | {int(m.jnt_bodyid[j]) for j in other} | {gb})
    print(f"task {T.name}: free bodies {[m.body(b).name for b in free_body][:4]}{'...' if len(free_body) > 4 else ''}, "
          f"other joints {[m.joint(j).name for j in other]}, grip body {m.body(gb).name}", flush=True)
    # ---------------------------------------------------------------- per-env variation
    ids = torch.arange(N, device=dev)
    lvl = ids % 4
    pth = (ids // 4) % 4
    masses = torch.tensor(T.masses, device=dev, dtype=torch.float32)[lvl]
    if os.environ.get("TASK_LEVEL_TABLE"):                                # §16 calibrated set: masses per path and level
        _tab = json.load(open(os.environ["TASK_LEVEL_TABLE"]))["levels"][T.name]
        masses = torch.tensor([_tab.get(T.paths[int(p_)], _tab.get("*"))[int(l_)] for l_, p_ in zip(lvl.tolist(), pth.tolist())],
                              device=dev, dtype=torch.float32)
        print(f"calibrated levels ({os.environ['TASK_LEVEL_TABLE']}): {_tab}", flush=True)
    env.sim.expand_model_fields(("body_mass", "body_inertia"))
    bm, bi = env.sim.model.body_mass, env.sim.model.body_inertia
    if T.mass_bodies_all:
        for n in T.mass_bodies_all:
            k = bid(n)
            r = (masses / len(T.mass_bodies_all)) / float(m.body_mass[k])
            bm[:, k] = float(m.body_mass[k]) * r
            bi[:, k] = torch.tensor(m.body_inertia[k], device=dev) * r.unsqueeze(-1)
    elif T.mass_body:
        k = bid(T.mass_body)
        r = masses / float(m.body_mass[k])
        bm[:, k] = float(m.body_mass[k]) * r
        bi[:, k] = torch.tensor(m.body_inertia[k], device=dev) * r.unsqueeze(-1)
    env.sim.recompute_constants(RecomputeLevel.set_const)
    obj_mass = sum(bm[:, b] for b in obj_bodies) if not T.mass_bodies_all else bm[:, root_body] + masses
    # weight fade-in at a fixed rate (N per hand per second): a heavier object takes proportionally longer
    Fhand = 0.5 * bm[:, gb] * 9.81 if T.support == "slide" else 0.5 * obj_mass * 9.81 * T.load_share
    t_load = (Fhand / A.load_rate).clamp(min=0.5)
    globals()["T_START"] = T_ENG + float(t_load.max()) + T_SETTLE
    print(f"load fade-in {A.load_rate:g} N/s per hand: {Fhand.min():.0f}-{Fhand.max():.0f} N per hand over "
          f"{t_load.min():.1f}-{t_load.max():.1f} s; walking starts at {T_START:.1f} s", flush=True)
    hcol = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{sd}_hand_collision") for sd in ("left", "right")]
    wyaw = [bid(f"robot/{sd}_wrist_yaw_link") for sd in ("left", "right")]
    wjid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{sd}_wrist_{k}_joint")
            for sd in ("left", "right") for k in ("roll", "pitch")]
    wj_local, _ = rig.robot.find_joints([f"{sd}_wrist_{k}_joint" for sd in ("left", "right") for k in ("roll", "pitch")],
                                        preserve_order=True)
    wj_body = [int(m.jnt_bodyid[j]) for j in wjid]
    wj_axis = torch.tensor(np.array([m.jnt_axis[j] for j in wjid]), device=dev, dtype=torch.float32)
    wj_lo = torch.tensor([float(m.jnt_range[j][0]) for j in wjid], device=dev)
    wj_hi = torch.tensor([float(m.jnt_range[j][1]) for j in wjid], device=dev)
    # paths
    P = [make_path(p) for p in T.paths]
    Pmax = max(len(p[0]) for p in P)
    PATH = torch.zeros(N, Pmax, 2, device=dev)
    PLEN = torch.zeros(N, dtype=torch.long, device=dev)
    FACE = torch.zeros(N, device=dev)
    FIXED = torch.zeros(N, dtype=torch.bool, device=dev)
    for i in range(N):
        pts, mode, face = P[int(pth[i])]
        PATH[i, :len(pts)] = torch.tensor(pts, device=dev, dtype=torch.float32)
        PATH[i, len(pts):] = PATH[i, len(pts) - 1]
        PLEN[i] = len(pts)
        FACE[i] = face
        FIXED[i] = mode == "fixed"
    path_len_m = (PLEN.float() - 1) * 0.02
    t_end = (T_START + float(path_len_m.max()) / A.speed * 1.35 + 3.0 + T_TAIL) if A.speed > 0 else T_START + 10.0 + T_TAIL
    if T.extra == "partner":
        t_end = T_START + float(path_len_m.max()) / A.speed + 4.0 + T_TAIL
    steps = int(t_end / 0.02)
    sub_dt = env.step_dt / env.cfg.decimation
    site = act._site                                                       # palm sites (model ids)
    hand_body = act._body
    gl = torch.tensor([[0.0, GRIP_Y, T.grip_z], [0.0, -GRIP_Y, T.grip_z]], device=dev)  # grips, grip-body frame
    import warp as wp
    from mujoco_warp._src.types import ConstraintType
    wpd = env.sim.wp_data if hasattr(env.sim, "wp_data") else env.sim._wp_data
    efc_type, efc_id, efc_force = (wp.to_torch(a) for a in (wpd.efc.type, wpd.efc.id, wpd.efc.force))
    nefc = wp.to_torch(wpd.nefc)
    eq_active = wp.to_torch(wpd.eq_active)
    EQ_T = int(ConstraintType.EQUALITY)
    eq_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{s}") for s in ("left", "right")]
    grip_site = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"grip_{s}") for s in ("left", "right")]
    eq_cols = torch.tensor(eq_ids, device=dev)

    def yaw_of(q):
        w, x, y, z = q.unbind(-1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def qyaw(psi):
        return torch.stack([torch.cos(psi / 2), torch.zeros_like(psi), torch.zeros_like(psi), torch.sin(psi / 2)], -1)

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    results = {}
    for mode in A.modes.replace(";", ",").split(","):
        mode_label = mode
        mode = {"aware": "measured"}.get(mode, mode)
        field = mode == "field"                  # control: object parked away, its static load prescribed at the palms
        if mode == "uni":                        # universal compensation (§13): static load + 25 % of the dynamic part
            mode = "ff2"
        static_obs = mode == "static"            # diagnostic (§16 ladder): real object, but the walker observes and
        if static_obs:                           # compensates only its known static load (no contact dynamics)
            mode = "ff1"
        ffab = mode if mode in ("ff0", "ff1", "ff2", "ff3", "ff4", "ff5") else None   # feedforward ablation (§12 C):
        aware = mode in ("known", "measured", "raw", "field") or ffab is not None      # observation as "known"
        env._force_obs_gain = 1.0 if aware else 0.0
        act.cfg.wrench_ff = aware
        tau_f = A.ff_tau if (mode in ("known", "measured") or ffab) else 0.0
        drop_internal = mode in ("known", "measured") or ffab is not None
        use_known = mode == "known" or ffab is not None
        act.cfg.wrench_ff = aware and ffab != "ff0" and os.environ.get("CARRY_PALM_WRENCH_FF", "1") != "0"
        act.ff_override = None
        torch.manual_seed(A.seed)
        S = dict(k=torch.zeros(N, device=dev), broken=torch.zeros(N, 2, dtype=torch.bool, device=dev),
                 over=torch.zeros(N, 2, device=dev), engaged=False, t=0.0, Ff=torch.zeros(N, 2, 3, device=dev),
                 tau=torch.zeros(N, device=dev), extra_prev=None, partner=None)
        with torch.inference_mode():
            venv.reset()
            obs = venv.get_observations()
        cond = be.Cond(name="task", twist=(0.0, 0.0, 0.0), standing_flag=True, hand_left=(0.275, 0.15, 0.20),
                       hand_right=(0.275, -0.15, 0.20), load_onset_s=1e9)
        orig_apply = type(act).apply_actions

        def coupled_apply(self_act, _o=orig_apply):
            d = env.sim.data
            if FIX_PELVIS and S.get("t", 0.0) >= 0.5:                                # kinematically pinned pelvis
                rr = rig.robot.data
                if S.get("root0") is None:
                    S["root0"] = torch.cat([rr.root_link_pos_w, rr.root_link_quat_w], -1).clone()
                rig.robot.write_root_link_pose_to_sim(S["root0"])
                rig.robot.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=dev))
            xf = d.xfrc_applied
            for b in obj_bodies:
                xf[:, b] = 0.0
            ph = d.site_xpos[:, site]                                        # (N, 2, 3) palms
            pg = d.site_xpos[:, grip_site]                                   # (N, 2, 3) grips
            gq = d.xquat[:, gb]
            # constraint force of each grasp from the last solve: rows (x, y, z) of the connect constraint; the
            # force ON the hand (site 1) is +f, on the object -f
            ty, ei, fo = efc_type, efc_id, efc_force
            valid = torch.arange(ty.shape[1], device=dev).unsqueeze(0) < nefc.unsqueeze(1)
            Fh = torch.zeros(N, 2, 3, device=dev)
            for h in range(2):
                msk = valid & (ty == EQ_T) & (ei == eq_ids[h])
                has = msk.any(1)
                r0 = msk.float().argmax(1)
                rows = (r0.unsqueeze(1) + torch.arange(3, device=dev).unsqueeze(0)).clamp(max=ty.shape[1] - 1)
                Fh[:, h] = torch.where(has.unsqueeze(-1), fo.gather(1, rows), torch.zeros(N, 3, device=dev))
            st = (ph - pg).norm(dim=-1)
            on = eq_active[:, eq_cols].bool()
            S["over"] = torch.where(on & ((Fh.norm(dim=-1) > F_BREAK) | (st > X_BREAK)), S["over"] + sub_dt,
                                    torch.zeros_like(S["over"]))
            brk = on & (S["over"] > 0.1) & (S["k"].view(N, 1) > 0.99)
            if brk.any():
                S["broken"] |= brk
                eq_active[:, eq_cols] = eq_active[:, eq_cols] & ~brk
            tl = ((S["t"] - T_ENG) / t_load).clamp(0.0, 1.0)
            ramp = tl * tl * (3.0 - 2.0 * tl)                               # (N,) weight fraction on, per env
            if T.grasp == "support":                                        # load from the object's own motion:
                hc = d.geom_xpos[:, hcol]                                   # F_hands = -(sum m a) - ramp M g z
                pc = torch.stack([d.xipos[:, b] for b in obj_bodies], 1)
                mb = bm[:, obj_bodies]
                p1, p2 = S.get("pc1"), S.get("pc2")
                Ma = torch.zeros(N, 3, device=dev)
                if p1 is not None and p2 is not None:
                    Ma = (mb.unsqueeze(-1) * (pc - 2 * p1 + p2)).sum(1) / sub_dt ** 2
                S["pc2"], S["pc1"] = p1, pc.clone()
                Ft = -Ma
                Ft[:, 2] -= ramp * mb.sum(1) * 9.81
                if S["t"] < T_ENG + 0.1:                                    # placed on the palms each step until
                    Ft = torch.zeros_like(Ft)                               # T_ENG: those jumps are not loads
                    S["Fsup"] = torch.zeros(N, 3, device=dev)
                    S["Ff"] = torch.zeros(N, 2, 3, device=dev)
                Ft = Ft * (400.0 / Ft.norm(dim=-1, keepdim=True).clamp(min=400.0))   # sanity cap (N)
                S["Fsup"] = S.get("Fsup", torch.zeros(N, 3, device=dev))
                S["Fsup"] = S["Fsup"] + (sub_dt / 0.03) * (torch.nan_to_num(Ft) - S["Fsup"])
                c = (mb.unsqueeze(-1) * pc).sum(1) / mb.sum(1, keepdim=True)
                g = hc.mean(1)
                uu = hc[:, 0] - hc[:, 1]
                ww = uu.norm(dim=-1).clamp(min=1e-3)
                aL = (0.5 + ((c - g) * uu / ww.unsqueeze(-1)).sum(-1) / ww).clamp(0.0, 1.0)
                Fh = torch.stack([S["Fsup"] * aL.unsqueeze(-1), S["Fsup"] * (1 - aL).unsqueeze(-1)], 1)
                S["Fh_sup"] = Fh.clone()
                if S["t"] > T_ENG + 0.2 and not field:                      # dropped: off the palms
                    rc = d.xipos[:, root_body] - g
                    off = (rc[:, 2] < -0.05) | (rc[:, 2] > 0.45) | (rc[:, :2].norm(dim=-1) > 0.35)
                    S["broken"] |= off.unsqueeze(-1).expand(N, 2)
            Fh = torch.where(S["broken"].unsqueeze(-1), torch.zeros_like(Fh), Fh)
            if T.hold_rot:                                                  # wrist torque about the grip axis only
                ax = quat_apply(gq, torch.tensor([[0.0, 1.0, 0.0]], device=dev).expand(N, 3))
                qt = qyaw(yaw_of(rig.robot.data.root_link_quat_w))
                qe = quat_mul(gq, quat_conjugate(qt))
                rv = 2.0 * torch.sign(qe[:, :1]) * qe[:, 1:]
                w = d.cvel[:, gb, :3]
                tau = (-K_ROT * (rv * ax).sum(-1) - D_ROT * (w * ax).sum(-1)).clamp(-TAU_MAX, TAU_MAX) * S["k"]
                tau = torch.where(S["broken"].any(-1), torch.zeros_like(tau), tau)
                xf[:, gb, 3:] += tau.unsqueeze(-1) * ax
                S["tau"] = tau
            extra_forces(d, xf)
            if bool((ramp < 1.0).any()):                                    # weight fades in at load_rate N/s/hand
                for b in obj_bodies:
                    xf[:, b, 2] += (1.0 - ramp) * 9.81 * bm[:, b]
            Fknown = known_load(d, pg, ramp) if use_known else None
            psi = yaw_of(rig.robot.data.root_link_quat_w)
            c, s_ = torch.cos(psi).view(N, 1), torch.sin(psi).view(N, 1)
            hd = lambda F: torch.stack([c * F[..., 0] + s_ * F[..., 1], -s_ * F[..., 0] + c * F[..., 1], F[..., 2]], -1)  # noqa: E731
            u = pg[:, 0] - pg[:, 1]
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            fint = 0.5 * ((Fh[:, 0] - Fh[:, 1]) * u).sum(-1, keepdim=True) * u   # squeeze (+) / stretch (-) pair
            S["fh_true"] = hd(Fh)
            S["squeeze"] = 0.5 * ((Fh[:, 0] - Fh[:, 1]) * u).sum(-1)               # internal force along the grip axis (N)
            Fuse = Fh.clone()
            if drop_internal:                                               # the walker gets the object's load only
                Fuse[:, 0] -= fint
                Fuse[:, 1] += fint
            if ffab is not None and ffab != "ff0":                         # what the arm torques compensate
                Fr_raw = Fuse - Fknown
                if ffab == "ff5":
                    S["Ff5"] = S.get("Ff5", torch.zeros_like(Fr_raw))
                    S["Ff5"] = S["Ff5"] + (sub_dt / 0.1) * (Fr_raw - S["Ff5"])
                    Fff = Fknown + S["Ff5"].clamp(-20.0, 20.0)
                else:
                    Fff = Fknown + {"ff1": 0.0, "ff2": 0.25, "ff3": 0.5, "ff4": 1.0}[ffab] * Fr_raw
                self_act.ff_override = hd(torch.nan_to_num(Fff))
            if tau_f > 0:                                                   # low-pass the measured (remainder)
                Fres = Fuse - Fknown if Fknown is not None else Fuse
                S["Ff"] = S["Ff"] + (sub_dt / tau_f) * (Fres - S["Ff"])
                Fuse = S["Ff"] + Fknown if Fknown is not None else S["Ff"]
            S["F_known"] = Fknown
            if static_obs:
                Fuse = Fknown.clone()
            if field:                                                       # the same static load, prescribed
                Fh = field_load(ramp)
                S["fh_true"] = hd(Fh)
                Fuse = Fh
            Fuse = torch.nan_to_num(Fuse)
            self_act.force_h = hd(Fuse)                                     # feeds the observation + feedforward
            S["F_obj"] = -Fh
            S["stretch"] = st
            _o(self_act)
            if T.grasp == "support" and override:
                palm_up(d)
            if not field:
                for b in hand_body:                                         # the constraint already applies it
                    xf[:, b] = 0.0

        ball_b = bid("ball") if T.extra == "drop" else -1
        RES = {"trolley": 0.03, "swivel": 0.03, "cart": 0.05, "sled": 0.3}.get(T.extra, 0.02 if T.support == "wheel" else 0.0)

        def field_load(ramp):
            """Force ON each hand (world) equal to the object's static load: its weight share (handle only for carts)
            plus, for ground objects, its rolling / sliding resistance opposing the commanded direction."""
            F = torch.zeros(N, 2, 3, device=dev)
            if T.support == "slide":
                W = bm[:, gb] * 9.81 * ramp
            else:
                W = obj_mass * 9.81 * ramp * T.load_share
            F[..., 2] = -0.5 * W.unsqueeze(-1)
            if RES > 0:
                v = S.get("vcmd_w", torch.zeros(N, 2, device=dev))
                vh = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-3)
                R = RES * obj_mass * 9.81 * ramp * (v.norm(dim=-1) > 0.02).float()
                F[..., :2] = -0.5 * (R.unsqueeze(-1) * vh).unsqueeze(1)
            return F

        def palm_up(d):
            """Hold the palms facing up (wrist roll then pitch), on top of the policy's other joint targets: the walker
            does not command palm orientation. Target = current angle + the rotation that turns the palm normal to +z."""
            dq = []
            for h in range(2):
                n = quat_apply(d.xquat[:, wyaw[h]], torch.tensor([[0.0, -1.0 if h == 0 else 1.0, 0.0]], device=dev).expand(N, 3))
                for k in range(2):
                    j = 2 * h + k
                    a = quat_apply(d.xquat[:, wj_body[j]], wj_axis[j].expand(N, 3))
                    a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    an = (a * n).sum(-1)
                    axn = torch.cross(a, n, dim=-1)
                    dl = torch.atan2(axn[:, 2], n[:, 2] - an * a[:, 2])
                    cc, ss = torch.cos(dl).unsqueeze(-1), torch.sin(dl).unsqueeze(-1)
                    n = n * cc + axn * ss + a * an.unsqueeze(-1) * (1 - cc)
                    dq.append(dl)
            tgt = (rig.robot.data.joint_pos[:, wj_local] + torch.stack(dq, -1)).clamp(wj_lo, wj_hi)
            S["wtgt"] = tgt if S.get("wtgt") is None else S["wtgt"] + 0.05 * (tgt - S["wtgt"])
            rig.robot.set_joint_position_target(S["wtgt"], joint_ids=wj_local)

        def known_load(d, pg, ramp):
            """Static load on each hand (force ON the hand, world frame): the supported weight, split between the hands
            by the lever rule about the grip midpoint (live CoM, so a sliding ball or sloshing water is included)."""
            bl = [b for b in obj_bodies if not (b == ball_b and S["t"] < T_START + 3.0)]
            ms = bm[:, bl]
            M = ms.sum(1)
            c = (ms.unsqueeze(-1) * d.xipos[:, bl]).sum(1) / M.clamp(min=1e-6).unsqueeze(-1)
            g = pg.mean(1)
            u = pg[:, 0] - pg[:, 1]
            w = u.norm(dim=-1).clamp(min=1e-3)
            u = u / w.unsqueeze(-1)
            W = M * 9.81 * ramp
            if T.support == "slide":                                        # the cart carries itself; hands: handle
                W = bm[:, gb] * 9.81 * ramp
                c = g
            elif T.support in ("wheel", "far"):
                if T.support == "wheel":
                    sp = d.xpos[:, bid("wheel")]
                else:
                    sp = d.xpos[:, bid("obj")] + quat_apply(d.xquat[:, bid("obj")], torch.tensor([[1.2, 0, 0.0]], device=dev).expand(N, 3))
                e = (sp - g)[:, :2]
                L2 = (e * e).sum(-1).clamp(min=1e-4)
                tc = (((c - g)[:, :2] * e).sum(-1) / L2).clamp(-0.5, 1.0)
                W = W * (1.0 - tc)
            aL = (0.5 + ((c - g) * u).sum(-1) / w).clamp(-1.0, 2.0)
            F = torch.zeros(N, 2, 3, device=dev)
            F[:, 0, 2] = -W * aL
            F[:, 1, 2] = -W * (1.0 - aL)
            return F

        def point_vel(key, p):
            prev = S.get(key)
            S[key] = p.clone()
            if prev is None:
                return torch.zeros_like(p)
            v = (p - prev) / sub_dt                       # clamped: a placement jump is not a velocity
            return v * (3.0 / v.norm(dim=-1, keepdim=True).clamp(min=3.0))

        def extra_forces(d, xf):
            ob = bid("obj")
            if S["t"] < T_ENG or field:                   # object being placed each step: no resistance forces
                for kk in ("v_com", "v_axle", "v_far"):
                    S.pop(kk, None)
                return
            if T.extra == "sled":                                           # Coulomb friction 0.3 (smoothed)
                com = d.xipos[:, ob]
                v = point_vel("v_com", com)
                vxy = v.clone(); vxy[:, 2] = 0
                xf[:, ob, :3] += -0.3 * obj_mass.view(N, 1) * 9.81 * vxy / (vxy.norm(dim=-1, keepdim=True) + 0.03)
            if T.extra in ("trolley", "cart", "swivel"):
                q = d.xquat[:, ob]
                ex = quat_apply(q, torch.tensor([[1.0, 0, 0]], device=dev).expand(N, 3))
                ey = quat_apply(q, torch.tensor([[0.0, 1.0, 0]], device=dev).expand(N, 3))
                com = d.xipos[:, ob]
                v = point_vel("v_com", com)
                vxy = v.clone(); vxy[:, 2] = 0
                mr = 0.05 if T.extra == "cart" else 0.03
                Fr = -mr * obj_mass.view(N, 1) * 9.81 * vxy / (vxy.norm(dim=-1, keepdim=True) + 0.05)
                if T.extra == "cart":
                    Fr = Fr - 30.0 * vxy
                xf[:, ob, :3] += Fr
                if T.extra == "trolley":                                    # fixed rear wheels: no sideways slip
                    pa = d.xpos[:, ob] + quat_apply(q, torch.tensor([[0.3, 0, 0.0]], device=dev).expand(N, 3))
                    va = point_vel("v_axle", pa)
                    Fl = -400.0 * (va * ey).sum(-1, keepdim=True) * ey
                    xf[:, ob, :3] += Fl
                    xf[:, ob, 3:] += torch.cross(pa - com, Fl, dim=-1)
            if T.extra == "partner" and S["partner"] is not None:
                q = d.xquat[:, ob]
                far = d.xpos[:, ob] + quat_apply(q, torch.tensor([[1.2, 0, 0.0]], device=dev).expand(N, 3))
                vf = point_vel("v_far", far)
                Fp = 2000.0 * (S["partner"] - far) - 200.0 * vf
                Fp = Fp * S["k"].view(N, 1)
                xf[:, ob, :3] += Fp
                xf[:, ob, 3:] += torch.cross(far - d.xipos[:, ob], Fp, dim=-1)
                S["F_partner"] = Fp

        act.apply_actions = coupled_apply.__get__(act)
        # metrics
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        fell_t = torch.full((N,), -1.0, device=dev)
        drop_t = torch.full((N,), -1.0, device=dev)
        prog = torch.zeros(N, dtype=torch.long, device=dev)
        acc = {k: torch.zeros(N, device=dev) for k in ("n", "lat", "abs", "rel", "sep", "f_l", "f_r", "f_side",
                                                        "f_fb", "f_z", "tilt", "tau", "slosh", "vpar", "objlat", "squeeze", "angvel", "palm_err")}
        mx = {k: torch.zeros(N, device=dev) for k in ("lat", "abs", "f", "tilt", "stretch", "slosh", "objlat")}
        base0 = torch.zeros(N, 2, device=dev)
        psi0 = torch.zeros(N, device=dev)
        PW = None
        cmd_h = torch.tensor([[0.275, 0.15, 0.20], [0.275, -0.15, 0.20]], device=dev)
        vid = None
        if video:
            vids = [int(i) for i in (3, 2 + 4, 3 + 8, 1 + 12)]                 # heavy/medium levels on the 4 paths
            if mode not in ("known", "measured"):
                vids = [3, 3 + 8]
            if A.video_envs:                                                # e.g. 0;1;2;3 = every level, first path
                vids = [int(x) for x in A.video_envs.replace(";", ",").split(",")]
            vid = Vid(env, rig, vids, Path(A.video_dir), f"{T.name}_{mode}", T, masses, P, pth)
        t0 = time.time()
        drop_ids = [bid(n) for n in WATER_BODIES] if T.name == "water" else []
        with torch.inference_mode():
            for kstep in range(steps):
                t = kstep * 0.02
                S["t"] = t
                rd = rig.robot.data
                psi = yaw_of(rd.root_link_quat_w)
                base = rd.root_link_pos_w[:, :2]
                d = env.sim.data
                ph = d.site_xpos[:, site]
                mid = ph.mean(1)
                if t < T_ENG or field:                                     # object kinematically on the hands
                    ylr = ph[:, 0] - ph[:, 1]                                   # grip frame: y along left - right
                    qy = qyaw(torch.atan2(-ylr[:, 0], ylr[:, 1]))
                    eq_active[:, eq_cols] = False
                    origin = torch.zeros(N, 3, device=dev)
                    origin[:, :2] = mid[:, :2]
                    origin[:, 2] = 0.0 if T.ground else mid[:, 2]
                    if T.grasp == "support":                                # resting on the palms, just above
                        hc = d.geom_xpos[:, hcol]
                        ylr = hc[:, 0] - hc[:, 1]
                        qy = qyaw(torch.atan2(-ylr[:, 0], ylr[:, 1]))
                        origin[:, :2] = hc.mean(1)[:, :2]
                        origin[:, 2] = hc[..., 2].max(1).values + 0.035 + PALM_GAP + T.bottom
                        fwd = torch.stack([ylr[:, 1], -ylr[:, 0]], -1)          # heading: left-right vector turned -90
                        fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        origin[:, :2] += A.support_fwd * fwd
                    if field:                                               # parked 40 m away, out of reach
                        origin[:, 0] += 40.0
                        origin[:, 2] = 0.0 if T.ground else 1.0
                    qp = d.qpos
                    for j in range(len(free)):
                        a = int(free_adr[j]); va = int(free_vadr[j])
                        qp[:, a:a + 3] = origin + quat_apply(qy, p0[j].expand(N, 3))
                        qp[:, a + 3:a + 7] = quat_mul(qy, q0[j].expand(N, 4))
                        d.qvel[:, va:va + 6] = 0.0
                    for j in other:
                        a = int(m.jnt_qposadr[j]); va = int(m.jnt_dofadr[j])
                        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                            qp[:, a:a + 4] = torch.tensor([1.0, 0, 0, 0], device=dev)
                            d.qvel[:, va:va + 3] = 0.0
                        else:
                            qp[:, a] = (mid[:, 2] - H_HAND).clamp(-0.18, 0.18) if j in slide else 0.0
                            d.qvel[:, va] = 0.0
                    for kk in ("v_com", "v_axle", "v_far", "pc1", "pc2"):
                        S.pop(kk, None)
                elif not S.get("engaged", False):                          # grasp closes (sites coincide now)
                    eq_active[:, eq_cols] = (not A.no_grasp) and T.grasp == "connect"
                    S["engaged"] = True
                S["k"] = torch.full((N,), min(max((t - T_ENG) / T_RAMP, 0.0), 1.0), device=dev) * alive.float()
                if T.extra == "drop" and t < T_START + 3.0 and t >= T_ENG:     # ball held above the box until release
                    a = int(free_adr[free_body.index(bid("ball"))]); va = int(free_vadr[free_body.index(bid("ball"))])
                    bq = d.xquat[:, bid("obj")]
                    d.qpos[:, a:a + 3] = d.xpos[:, bid("obj")] + quat_apply(bq, torch.tensor([[0.0, 0, 0.45]], device=dev).expand(N, 3))
                    d.qvel[:, va:va + 6] = 0.0
                if T.extra == "partner" and t >= T_ENG and S["partner"] is None:     # partner takes the far end
                    S["partner"] = (d.xpos[:, bid("obj")] + quat_apply(d.xquat[:, bid("obj")], torch.tensor([[1.2, 0, 0.0]], device=dev).expand(N, 3))).clone()
                # ---------------------------------------------------------- walking command
                vcmd = torch.zeros(N, 3, device=dev)
                if t >= T_START:
                    if PW is None:
                        base0, psi0 = base.clone(), psi.clone()
                        c0, s0 = torch.cos(psi0).view(N, 1), torch.sin(psi0).view(N, 1)
                        PW = torch.stack([base0[:, :1] + c0 * PATH[..., 0] - s0 * PATH[..., 1],
                                          base0[:, 1:] + s0 * PATH[..., 0] + c0 * PATH[..., 1]], -1)
                        if T.extra == "partner" and not field:
                            far0 = S["partner"].clone()
                            off = far0[:, :2] - PW[:, 0]
                            S["PWp"] = PW + off.unsqueeze(1)
                            S["far_z"] = far0[:, 2].clone()
                    if T.extra == "partner" and not field:     # field: no partner, follow the route
                        sidx = ((t - T_START - 1.0) * A.speed / 0.02)
                        sidx = torch.clamp(torch.full((N,), sidx, device=dev), min=0).long().clamp(max=Pmax - 1)
                        sidx = torch.minimum(sidx, PLEN - 1)
                        pp = S["PWp"][ids, sidx]
                        S["partner"] = torch.cat([pp, S["far_z"].unsqueeze(-1)], -1)
                        Fh = -S.get("F_obj", torch.zeros(N, 2, 3, device=dev)).sum(1)[:, :2]
                        fm = Fh.norm(dim=-1, keepdim=True)
                        vw = (Fh / fm.clamp(min=1e-6)) * ((fm - 3.0).clamp(min=0) / 80.0).clamp(max=0.35)
                        far = d.xpos[:, bid("obj")] + quat_apply(d.xquat[:, bid("obj")], torch.tensor([[1.2, 0, 0.0]], device=dev).expand(N, 3))
                        dirf = far[:, :2] - base
                        psid = torch.atan2(dirf[:, 1], dirf[:, 0])
                        d2 = ((S["PWp"] - base.unsqueeze(1)) ** 2).sum(-1)
                        near = d2.argmin(1)
                        prog = torch.maximum(prog, near)
                        lat = d2.min(1).values.sqrt()
                    else:
                        d2 = ((PW - base.unsqueeze(1)) ** 2).sum(-1)
                        win = (torch.arange(Pmax, device=dev).unsqueeze(0) - prog.unsqueeze(1))
                        d2w = torch.where((win >= -5) & (win <= 60) & (torch.arange(Pmax, device=dev) < PLEN.unsqueeze(1)),
                                          d2, torch.full_like(d2, 1e9))
                        near = d2w.argmin(1)
                        prog = torch.maximum(prog, near)
                        lat = d2w.min(1).values.sqrt()
                        look = torch.minimum(prog + 25, PLEN - 1)
                        tgt = PW[ids, look]
                        e = tgt - base
                        end = PW[ids, PLEN - 1]
                        dend = (end - base).norm(dim=-1)
                        sp = A.speed * (dend / 0.4).clamp(max=1.0)
                        done = (prog >= PLEN - 3) & (dend < 0.12)
                        sp = torch.where(done, torch.zeros_like(sp), sp)
                        vw = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6) * sp.unsqueeze(-1)
                        la = torch.minimum(look + 1, PLEN - 1)
                        lb = torch.clamp(look - 1, min=0)
                        tv = PW[ids, la] - PW[ids, lb]
                        psid = torch.where(FIXED, psi0, torch.atan2(tv[:, 1], tv[:, 0]) + FACE)
                    c, s_ = torch.cos(psi), torch.sin(psi)
                    vcmd[:, 0] = c * vw[:, 0] + s_ * vw[:, 1]
                    vcmd[:, 1] = -s_ * vw[:, 0] + c * vw[:, 1]
                    vcmd[:, 2] = (1.5 * wrap(psid - psi)).clamp(-0.6, 0.6)
                    small = vw.norm(dim=-1) < 0.05
                    vcmd[:, 2] = torch.where(small & (wrap(psid - psi).abs() < 0.15), torch.zeros_like(vcmd[:, 2]), vcmd[:, 2])
                rig.pin(cond, t)
                rig.twist.vel_command_b[:, :3] = vcmd
                cw, sw_ = torch.cos(psi), torch.sin(psi)
                S["vcmd_w"] = torch.stack([cw * vcmd[:, 0] - sw_ * vcmd[:, 1], sw_ * vcmd[:, 0] + cw * vcmd[:, 1]], -1)
                rig.twist.is_standing_env[:] = vcmd.norm(dim=-1) < 0.02
                obs, _, dones, _ = venv.step(policy(obs))
                dn = dones.bool()
                bad = ~torch.isfinite(rd.root_link_pos_w).all(-1) | ~torch.isfinite(S.get("fh_true", torch.zeros(N, 2, 3, device=dev))).all(-1).all(-1)
                bad = bad | ~torch.isfinite(d.qpos).all(-1) | ~torch.isfinite(d.qvel).all(-1)   # anywhere in the world
                dn = dn | bad
                S.setdefault("nan", torch.zeros(N, dtype=torch.bool, device=dev))
                if bad.any() and not S.get("nan_reported", False):
                    S["nan_reported"] = True
                    i0 = int(bad.nonzero()[0, 0])
                    oq = torch.cat([d.qpos[i0, int(a):int(a) + 7] for a in free_adr])
                    print(f"[nan] t={t:.2f} env {i0} ({int(bad.sum())} envs): robot root finite "
                          f"{bool(torch.isfinite(d.qpos[i0, :7]).all())}, robot joints finite "
                          f"{bool(torch.isfinite(rd.joint_pos[i0]).all())}, object finite {bool(torch.isfinite(oq).all())}, "
                          f"qacc finite {bool(torch.isfinite(d.qacc[i0]).all())}, max |qacc| "
                          f"{float(torch.nan_to_num(d.qacc[i0], nan=-1).abs().max()):.3g}, eq active "
                          f"{eq_active[i0, eq_cols].tolist()}, nefc {int(nefc[i0])}", flush=True)
                S["nan"] |= bad
                fell_t[dn & alive] = t + 0.02
                alive = alive & ~dn
                S["fell_t"] = fell_t
                if (~alive).any():
                    rel = (~alive).unsqueeze(-1).expand(N, 2)
                    eq_active[:, eq_cols] = eq_active[:, eq_cols] & ~rel
                brk = S["broken"].any(-1)
                drop_t[brk & (drop_t < 0)] = t + 0.02
                if SUPPORT_DIAG and T.grasp == "support" and kstep % 2 == 0:
                    hc_ = d.geom_xpos[:, hcol]
                    gq_ = d.xquat[:, root_body]
                    zx_ = quat_apply(gq_, torch.tensor([[0.0, 0, 1.0]], device=dev).expand(N, 3))
                    en_, ef_ = HO.angle_errors(env)
                    row = torch.cat([d.xipos[:, root_body] - hc_.mean(1),                       # 0:3 object - palm mid
                                     torch.nan_to_num(S.get("Fh_sup", torch.zeros(N, 2, 3, device=dev))).reshape(N, 6),  # 3:9
                                     hc_[:, 0] - hc_[:, 1],                                       # 9:12 palm separation
                                     rig.hand_pos_b().reshape(N, 6),                              # 12:18 palms, pelvis frame
                                     torch.rad2deg(torch.nan_to_num(en_)), torch.rad2deg(torch.nan_to_num(ef_)),   # 18:22
                                     torch.rad2deg(torch.acos(zx_[:, 2:3].clamp(-1, 1))),         # 22 object tilt
                                     alive.float().unsqueeze(-1), brk.float().unsqueeze(-1),      # 23, 24
                                     rd.root_link_pos_w[:, 2:3],                                  # 25 pelvis height
                                     hc_.mean(1)], -1)                                            # 26:29 palm mid, world
                    S.setdefault("diag", []).append(torch.nan_to_num(row).cpu())
                    S.setdefault("diag_t", []).append(t)
                # ---------------------------------------------------------- metrics (holding phase on)
                if t >= T_START:
                    on = (alive & ~brk).float()
                    hb = rig.hand_pos_b()
                    err = hb - cmd_h
                    dv = hb[:, 0] - hb[:, 1]
                    a_abs = err.norm(dim=-1).max(-1).values
                    a_rel = (dv - (cmd_h[0] - cmd_h[1])).norm(dim=-1)
                    a_sep = (dv.norm(dim=-1) - 2 * GRIP_Y).abs()
                    fh = torch.nan_to_num(S.get("fh_true", act.force_h))
                    gq = d.xquat[:, gb]
                    zax = quat_apply(gq, torch.tensor([[0.0, 0, 1.0]], device=dev).expand(N, 3))
                    tilt = torch.rad2deg(torch.acos(zax[:, 2].clamp(-1, 1)))
                    vb = rd.root_link_lin_vel_w[:, :2]
                    vdir = vcmd[:, :2]
                    vpar = (torch.stack([torch.cos(psi) * vb[:, 0] + torch.sin(psi) * vb[:, 1],
                                         -torch.sin(psi) * vb[:, 0] + torch.cos(psi) * vb[:, 1]], -1) * vdir).sum(-1) / vdir.norm(dim=-1).clamp(min=1e-6)
                    moving = (vdir.norm(dim=-1) > 0.05).float()
                    slosh = torch.zeros(N, device=dev)
                    if drop_ids:
                        cpos = torch.stack([d.xipos[:, i] for i in drop_ids], 1).mean(1)
                        rel = cpos - d.xpos[:, gb]
                        bq = quat_conjugate(d.xquat[:, gb])
                        rel_b = quat_apply(bq, rel)
                        slosh = rel_b[:, :2].norm(dim=-1)
                    objlat = torch.zeros(N, device=dev)
                    if T.ground and PW is not None and T.extra != "partner":
                        op = d.xpos[:, bid("obj")][:, :2]
                        objlat = ((PW - op.unsqueeze(1)) ** 2).sum(-1).min(1).values.sqrt()
                    for kk, val in (("lat", lat), ("abs", a_abs), ("rel", a_rel), ("sep", a_sep),
                                    ("f_l", fh[:, 0].norm(dim=-1)), ("f_r", fh[:, 1].norm(dim=-1)),
                                    ("f_side", fh[..., 1].abs().mean(-1)), ("f_fb", fh[..., 0].abs().mean(-1)),
                                    ("f_z", fh[..., 2].abs().mean(-1)), ("tilt", tilt), ("tau", S["tau"].abs()),
                                    ("slosh", slosh), ("objlat", objlat), ("squeeze", torch.nan_to_num(S.get("squeeze", torch.zeros(N, device=dev))).abs()),
                                    ("angvel", torch.nan_to_num(d.cvel[:, gb, :3]).norm(dim=-1)),
                                    ("palm_err", torch.rad2deg(torch.nan_to_num(HO.angle_errors(env)[0])).amax(-1))):
                        acc[kk] += on * val
                    acc["vpar"] += on * moving * vpar
                    tq = (d.qfrc_actuator[:, adof] + d.qfrc_applied[:, adof]).abs() / LIMV[adof]   # total / rating
                    tq = torch.nan_to_num(tq)
                    tu, tl_ = tq[:, ~leg].amax(-1), tq[:, leg].amax(-1)
                    vu = torch.nan_to_num(d.qvel[:, adof].abs() / vlim).amax(-1)
                    acc.setdefault("tq_over", torch.zeros(N, device=dev))
                    acc["tq_over"] += on * (tu > 1.0).float()
                    for kk, val in (("tq_up", tu), ("tq_leg", tl_), ("vel", vu)):
                        mx.setdefault(kk, torch.zeros(N, device=dev))
                        mx[kk] = torch.where(on > 0, torch.maximum(mx[kk], val), mx[kk])
                    acc["n"] += on
                    acc.setdefault("nmov", torch.zeros(N, device=dev))
                    acc["nmov"] += on * moving
                    for kk, val in (("lat", lat), ("abs", a_abs), ("f", fh.norm(dim=-1).max(-1).values),
                                    ("tilt", tilt), ("stretch", S.get("stretch", torch.zeros(N, 2, device=dev)).max(-1).values),
                                    ("slosh", slosh), ("objlat", objlat)):
                        mx[kk] = torch.where(on > 0, torch.maximum(mx[kk], val), mx[kk])
                if A.debug and kstep in (50, 150, 400):
                    pn, pf = HO.hand_axes_h(env)
                    en, ef = HO.angle_errors(env)
                    print(f"[palm] t={t:.1f} env0 palm normal L {pn[0, 0].tolist()} R {pn[0, 1].tolist()} fingers L "
                          f"{pf[0, 0].tolist()} | err to target {torch.rad2deg(en[0]).tolist()} deg", flush=True)
                if A.debug and (kstep % 25 == 0 or kstep < 10):
                    ob_ = bid("obj")
                    for i in range(4):
                        fdbg = torch.nan_to_num(S.get("fh_true", act.force_h))[i]
                        print(f"[dbg] t={t:5.2f} e{i} alive={int(alive[i])} base=({float(base[i,0]):+.2f},{float(base[i,1]):+.2f}) "
                              f"z={float(rd.root_link_pos_w[i,2]):.3f} obj=({float(d.xpos[i,ob_,0]):+.2f},{float(d.xpos[i,ob_,1]):+.2f},{float(d.xpos[i,ob_,2]):+.3f}) "
                              f"v=({float(rd.root_link_lin_vel_w[i,0]):+.2f},{float(rd.root_link_lin_vel_w[i,1]):+.2f}) cmd=({float(vcmd[i,0]):+.2f},{float(vcmd[i,1]):+.2f},{float(vcmd[i,2]):+.2f}) "
                              f"|qd_leg|={float(rd.joint_vel[i,:12].norm()):.2f} FL=({float(fdbg[0,0]):+.1f},{float(fdbg[0,1]):+.1f},{float(fdbg[0,2]):+.1f}) "
                              f"FR=({float(fdbg[1,0]):+.1f},{float(fdbg[1,1]):+.1f},{float(fdbg[1,2]):+.1f}) stand={int(rig.twist.is_standing_env[i])}", flush=True)
                if vid is not None:
                    vid.frame(kstep, t + 0.02, alive, S, act, vcmd)
        act.apply_actions = orig_apply.__get__(act)
        if vid is not None:
            vid.close(alive, S["broken"], fell_t, drop_t)
        n = acc["n"].clamp(min=1)
        if T.extra == "partner":
            progress = prog.float() / (PLEN - 1).float()
        else:
            progress = prog.float() / (PLEN - 1).float()
        ok = alive & ~S["broken"].any(-1) & (progress >= 0.95)
        per = {"level": masses.tolist(), "path": [T.paths[int(i)] for i in pth], "alive": alive.tolist(),
               "fell_t": fell_t.tolist(), "dropped": S["broken"].any(-1).tolist(), "drop_t": drop_t.tolist(),
               "progress": progress.tolist(), "success": ok.tolist(),
               "obj_mass": obj_mass.tolist()}
        per["nan"] = S.get("nan", torch.zeros(N, dtype=torch.bool, device=dev)).tolist()
        per["frac_tq_upper_over"] = (acc.get("tq_over", torch.zeros(N, device=dev)) / n).tolist()   # time over rating
        for kk in ("tq_up", "tq_leg", "vel"):                                  # peak total torque / rating, |qd| / limit
            per[f"peak_{kk}"] = mx.get(kk, torch.zeros(N, device=dev)).tolist()
        for kk in ("lat", "abs", "rel", "sep", "f_l", "f_r", "f_side", "f_fb", "f_z", "tilt", "tau", "slosh", "objlat", "squeeze", "angvel", "palm_err"):
            per[f"mean_{kk}"] = (acc[kk] / n).tolist()
        per["mean_vpar"] = (acc["vpar"] / acc["nmov"].clamp(min=1)).tolist()
        for kk in mx:
            per[f"max_{kk}"] = mx[kk].tolist()
        results[mode_label] = per
        if SUPPORT_DIAG and S.get("diag"):
            Path(A.out).mkdir(parents=True, exist_ok=True)
            import numpy as np
            np.savez_compressed(Path(A.out) / f"tasks_{T.name}_diag_{mode_label}.npz", x=torch.stack(S["diag"], 1).numpy(),
                                t=np.array(S["diag_t"]), drop_t=drop_t.cpu().numpy(), fell_t=fell_t.cpu().numpy(),
                                level=masses.cpu().numpy(), path=pth.cpu().numpy())
        pt = torch.tensor(per["peak_tq_up"]); po = torch.tensor(per["frac_tq_upper_over"])
        print(f"[{T.name} {mode_label}] limits: peak total torque / rating (waist+arms) median {pt.median():.2f} max "
              f"{pt.max():.2f}, time over rating {100 * po.mean():.1f} %; legs max {max(per['peak_tq_leg']):.2f}; "
              f"peak |qd| / limit {max(per['peak_vel']):.2f}", flush=True)
        print(f"[{T.name} {mode_label}] success {ok.float().mean():.2f}, fell {(~alive).float().mean():.2f}, dropped "
              f"{S['broken'].any(-1).float().mean():.2f}, progress {progress.mean():.2f}, wall {time.time() - t0:.0f}s",
              flush=True)
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"task": T.name, "note": T.note, "levels": list(T.masses), "level_table": os.environ.get("TASK_LEVEL_TABLE", ""),
            "caster_model": CASTER_MODEL, "paths": list(T.paths), "ckpt": A.ckpt,
            "speed": A.speed, "grasp": {"type": "site connect constraint, solref 0.02/1", "break_N": F_BREAK, "break_m": X_BREAK}, "N": N}
    json.dump({"meta": meta, "results": results}, open(out / f"tasks_{T.name}.json", "w"))
    print(f"wrote {out / f'tasks_{T.name}.json'}", flush=True)


class Vid:
    def __init__(self, env, rig, ids, out_dir, tag, T, masses, P, pth):
        import imageio
        out_dir.mkdir(parents=True, exist_ok=True)
        self.env, self.rig, self.ids, self.T, self.masses, self.pth = env, rig, ids, T, masses, pth
        self.paths = {i: out_dir / f"{tag}_{T.paths[int(pth[i])]}_{T.masses[i % 4]:g}_e{i}.mp4" for i in ids}
        self.w = {i: imageio.get_writer(str(p), fps=25, codec="libx264", quality=7, macro_block_size=8)
                  for i, p in self.paths.items()}
        self.tag = tag

    def frame(self, k, t, alive, S, act, vcmd):
        import mujoco
        import numpy as np
        from PIL import Image, ImageDraw
        if k % 2:
            return
        r = self.env._offline_renderer
        d = self.env.sim.data
        for i in self.ids:
            if not bool(alive[i]) and t > float(S["fell_t"][i]) + 0.6:       # stop filming 0.6 s after a fall
                continue                                                    # (the env resets, without its object)
            r._cfg.env_idx = i
            r.update(d, debug_vis_callback=None)
            sc = r.renderer.scene
            for h in range(2):
                sw = d.site_xpos[i, act._site[h]].cpu().numpy()
                F = act.force_w[i, h].cpu().numpy()
                nrm = np.linalg.norm(F)
                if nrm > 0.5 and sc.ngeom < sc.maxgeom:
                    tail = sw - F / nrm * min(0.6, 0.01 * nrm)
                    g = sc.geoms[sc.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), sw, np.eye(3).flatten(),
                                        np.array((1.0, 0.85, 0.0, 1.0), np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, tail, sw)
                    sc.ngeom += 1
            img = Image.fromarray(r.render())
            dr = ImageDraw.Draw(img)
            ft = S.get("fh_true", act.force_h)
            fl, fr = (float(ft[i, h].norm()) for h in range(2))
            import torch
            rdd = self.rig.robot.data
            qw = rdd.root_link_quat_w[i]
            yw = math.atan2(2 * float(qw[0] * qw[3] + qw[1] * qw[2]), 1 - 2 * float(qw[2] ** 2 + qw[3] ** 2))
            vwx, vwy = float(rdd.root_link_lin_vel_w[i, 0]), float(rdd.root_link_lin_vel_w[i, 1])
            vbx, vby = math.cos(yw) * vwx + math.sin(yw) * vwy, -math.sin(yw) * vwx + math.cos(yw) * vwy
            he = (self.rig.hand_pos_b()[i] - torch.tensor([[0.275, 0.15, 0.20], [0.275, -0.15, 0.20]],
                                                           device=qw.device)).norm(dim=-1).max()
            from humanoid_carry_mjlab.mdp import hand_orient as _HO
            oe = float(torch.rad2deg(_HO.angle_errors(self.env)[0][i]).max())
            lines = [f"{os.environ.get('CKPT_RUN', '?')} | {self.tag} | path {self.T.paths[int(self.pth[i])]} | level "
                     f"{self.T.masses[i % 4]:g}",
                     f"t={t:5.2f}s  force on hands L {fl:5.1f} N  R {fr:5.1f} N (yellow arrows)",
                     f"cmd vx {float(vcmd[i, 0]):+.2f} vy {float(vcmd[i, 1]):+.2f} wz {float(vcmd[i, 2]):+.2f} | actual vx "
                     f"{vbx:+.2f} vy {vby:+.2f}",
                     f"palm error {100 * float(he):4.1f} cm, palm orientation error {oe:4.0f} deg ({self.T.grip})"]
            if bool(S["broken"][i].any()):
                lines.append("DROPPED (grasp broke)")
            if not bool(alive[i]):
                lines.append("FELL")
            y = 6
            for ln in lines:
                dr.rectangle([4, y - 2, 8 + 6 * len(ln), y + 13], fill=(0, 0, 0))
                dr.text((8, y), ln, fill=(255, 80, 80) if ln in ("FELL", "DROPPED (grasp broke)") else (255, 255, 255))
                y += 17
            self.w[i].append_data(np.asarray(img))

    def close(self, alive, broken, fell_t, drop_t):
        for i, w in self.w.items():
            w.close()
            tag = "OK" if bool(alive[i]) and not bool(broken[i].any()) else (
                f"FELL{float(fell_t[i]):.1f}s" if not bool(alive[i]) else f"DROP{float(drop_t[i]):.1f}s")
            self.paths[i].rename(self.paths[i].with_name(self.paths[i].stem + f"_{tag}.mp4"))


# ------------------------------------------------------------------------------------------------- report
def report(paths, md):
    import numpy as np
    L = ["# Task simulations with real objects\n",
         "32 runs per task and mode (4 load levels × 4 paths × 2 repeats). Success = upright, object not dropped "
         "and ≥ 95 % of the path done. aware = force observation + feedforward (as trained); blind = both off.\n",
         "| task | mode | success | fell | dropped | sim invalid | path done | speed (m/s) | path error (cm) | palm err (cm) | "
         "left−right err (cm) | mean force/hand (N) | peak (N) | squeeze (N) | object tilt (°) | "
         "unmodelled wrist torque (N m) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for p in sorted(paths):
        D = json.load(open(p))
        meta, R = D["meta"], D["results"]
        for mode, r in R.items():
            a = {k: np.array(v) for k, v in r.items() if k not in ("path",)}
            fm = (a["mean_f_l"] + a["mean_f_r"]) / 2
            side = a["mean_f_side"] / np.maximum(a["mean_f_side"] + a["mean_f_fb"] + a["mean_f_z"], 1e-6)
            L.append(f"| {meta['task']} | {mode} | {100 * a['success'].mean():.0f} % | {100 * (~a['alive'].astype(bool)).mean():.0f} % | "
                     f"{100 * a['dropped'].mean():.0f} % | {100 * a['nan'].mean():.0f} % | {100 * a['progress'].mean():.0f} % | {a['mean_vpar'].mean():.2f} | "
                     f"{100 * a['mean_lat'].mean():.0f} | {100 * a['mean_abs'].mean():.1f} | {100 * a['mean_rel'].mean():.1f} | "
                     f"{fm.mean():.0f} | {a['max_f'].mean():.0f} | {a['mean_squeeze'].mean():.0f} | {a['mean_tilt'].mean():.1f} | "
                     f"{a['mean_tau'].mean():.2f} |")
            rows = []
            for li, lv in enumerate(meta["levels"]):
                sel = np.arange(len(a["success"])) % 4 == li
                rows.append(f"{lv:g}: {100 * a['success'][sel].mean():.0f} % ({fm[sel].mean():.0f} N)")
            prow = []
            for pn in sorted(set(r["path"])):
                sel = np.array([x == pn for x in r["path"]])
                prow.append(f"{pn}: {100 * a['success'][sel].mean():.0f} %")
            extra = ""
            if meta["task"] == "water":
                extra = f" Slosh (water centre offset in the box): mean {100 * a['mean_slosh'].mean():.1f} cm, max {100 * a['max_slosh'].mean():.1f} cm."
            if meta["task"] in ("trolley", "sled", "sidecart", "wheelbarrow"):
                extra = f" Object off the path: mean {100 * a['mean_objlat'].mean():.0f} cm, max {100 * a['max_objlat'].mean():.0f} cm."
            detail.append(f"- **{meta['task']} / {mode}** — by level (mean force per hand): " + ", ".join(rows)
                          + "; by path: " + ", ".join(prow) + "." + extra)
    L.append("")
    L += detail
    txt = "\n".join(L)
    print(txt)
    if md:
        Path(md).parent.mkdir(parents=True, exist_ok=True)
        notes = []
        for p in sorted(paths):
            meta = json.load(open(p))["meta"]
            notes.append(f"- {meta['task']}: {meta['note']}; paths {', '.join(meta['paths'])}")
        Path(md).write_text(txt + "\n\nTasks:\n" + "\n".join(notes) + "\n")


if __name__ == "__main__":
    if A.report:
        report(A.report, A.md)
    else:
        run()
