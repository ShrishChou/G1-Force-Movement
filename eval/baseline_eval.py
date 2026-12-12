#!/usr/bin/env python
"""Part C harness: controlled-condition evals of a force-reactive (Stage-2) checkpoint.

One process = one checkpoint x one condition group (H1, H2, ...). Each condition rebuilds the
episode with env.reset() under a fixed scenario seed; the policy is the deterministic
inference policy. Commands are pinned (no resampling): twist, hand-pose target (pelvis
frame), force/stiffness command; hand loads are driven through the training force field
term (so privileged observations stay consistent) but pinned to constant world-frame
vectors with a controlled onset ramp, curriculum fixed at 1, cap raised to 1000 N.

Measurement rules (RESULTS sec. 3/7):
  * metrics use only samples before an env's first termination (no post-fall averaging);
    fall rate is reported next to every number;
  * the applied hand force is read back from xfrc_applied (`measured_force_w`); if the
    readback is unavailable the run aborts -- it never substitutes the requested value;
  * raw per-step logs for 3 envs per condition are saved (npz).

Usage:
  python eval/baseline_eval.py --ckpt <model.pt> --group H7 --out <dir> [--num-envs 256]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---- env vars must be set before the task registry builds its cfgs at import time
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["CARRY_FORCE_CURRICULUM_MODE"] = "fixed"
os.environ["CARRY_FORCE_CURRICULUM_START"] = "1.0"
os.environ["CARRY_COUPLING_NOISE_SCALE"] = "0.0"
os.environ["CARRY_SINGLE_HAND_EVAL_FRACTION"] = "0.0"
os.environ["CARRY_MAX_FORCE_N"] = "1000.0"
os.environ["CARRY_SPRING_FIELD_PROB"] = "0.0"
os.environ.setdefault("CARRY_OBS_HISTORY", "1")

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "eval"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

G = 9.81
STEP_DT = 0.02
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


@dataclass
class Cond:
    name: str
    duration_s: float = 20.0
    window_s: tuple[float, float] = (5.0, 20.0)      # metric window (after load onset settles)
    twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
    standing_flag: bool = True                       # is_standing_env for zero twist
    hand_left: tuple[float, float, float] = (0.30, 0.15, 0.15)   # pelvis frame
    hand_right: tuple[float, float, float] = (0.30, -0.15, 0.15)
    f_left_w: tuple[float, float, float] = (0.0, 0.0, 0.0)       # constant world-frame hand loads (N)
    f_right_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
    load_onset_s: float = 1.0
    load_ramp_s: float = 1.0
    force_pos_ratio: float = 0.0                     # 0 = wrist CoM (training), 1 = palm site
    f_cmd_mode: str = "zero"                         # "zero" | "load" (F_cmd = applied load)
    k_cmd: float = 700.0
    action_delay_steps: int = 0
    torso_impulse_ns: float = 0.0                    # N*s, horizontal, over 0.1 s
    torso_impulse_dir: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    torso_impulse_t: float = 6.0
    payload_left_kg: float = 0.0                     # H6: rigid point mass at the palm site (no force field)
    payload_right_kg: float = 0.0
    # 2x2 controller comparison (docs/NEXT_CONTROLLER_COMPARISON.md)
    ff: str = "off"                                  # off | arm | chain : known-load feedforward below the clip
    kd: str = "nominal"                              # nominal | retuned : arm actuator damping
    payload_kg: float = 0.0                          # total palm payload, 50/50, attached mid-episode
    attach_t: float | None = None
    release_t: float | None = None
    delay_joints: str = "all"                        # all | upper (waist+arms) | lower (legs): which actions are delayed
    ff_ramp_s: float = 0.0                           # ramp feedforward in over this time after attach (0 = step)
    obs_mask_ff: bool = False                        # policy sees joint_pos minus dq_ff (the sag it would have had)
    ff_gain: float = 1.0                             # fraction of the known-load feedforward applied
    upper: str = "policy"                            # policy | ref : who sets waist+arm targets
    ref_ki: float = 0.01                             # ref controller: integral Cartesian feedback gain per 20 ms step (>=0.03 rings with a payload; analysis/ref_controller_tune.py)
    pin_base: bool = False                           # fixed pelvis: lifted 5 cm, teleported each step, gravity wrench of the
                                                     # whole robot applied at the pelvis, legs held at default
    ref_waist: str = "ref"                           # ref | policy : who owns the waist when upper == "ref"
    ref_waist_pitch: float = -0.30                   # waist pitch the ref posture is solved at (the policy's habitual lean)
    ref_blend_s: float = 2.0                         # blend from the policy's own targets to the ref targets over this time
    hold_targets: tuple | None = None                # upper == "hold": constant waist+arm targets [waist3, L7, R7]
    override_scope: str = "all"                      # all | arms | waist : which upper-body joints the ref/hold targets replace
    ref_posture: str = "ik"                          # ik | hold : ref base posture = IK solution or hold_targets
    ref_gc: bool = True                              # ref: gravity compensation (incl. payload) on/off
    ref_comp: str = "setpoint"                       # setpoint: compensation as target offset tau/K, clamped to the joint range
                                                     # torque: compensation as feedforward joint torque (qfrc_applied), no clamp
    waist_payload_ff: bool = False                   # add the known payload's waist torque as feedforward (shared waist:
                                                     # the walker keeps its waist setpoint)
    tags: dict = field(default_factory=dict)


def carry(total_kg: float, split_left: float = 0.5, **kw) -> dict:
    w = total_kg * G
    return dict(f_left_w=(0.0, 0.0, -w * split_left), f_right_w=(0.0, 0.0, -w * (1 - split_left)), **kw)


def groups() -> dict[str, list[Cond]]:
    g: dict[str, list[Cond]] = {}
    # H1 zero-command bouncing: properly flagged standing env vs pin_velocity (flag off).
    g["H1"] = [Cond("stand_flag", standing_flag=True, window_s=(2.0, 20.0), load_onset_s=1e9),
               Cond("pin_velocity", standing_flag=False, window_s=(2.0, 20.0), load_onset_s=1e9)]
    # H2 decomposition at 0/10/20/30 N per hand (vertical, standing).
    g["H2"] = [Cond(f"F{f}", f_left_w=(0, 0, -f), f_right_w=(0, 0, -f), tags={"F_hand": f}) for f in (0, 10, 20, 30)]
    # H3 oscillation at constant loads, delay 0 vs 1 step (20 ms).
    g["H3"] = [Cond(f"F{f}_d{d}", f_left_w=(0, 0, -f), f_right_w=(0, 0, -f), action_delay_steps=d,
                    tags={"F_hand": f, "delay_ms": 20 * d}) for f in (0, 10, 20, 30) for d in (0, 1)]
    # H7 weight sweep: total kg x split x {stand, walk 0.3}; plus palm-site and F_cmd=load variants at 4 kg.
    h7 = []
    for kg in (0, 1, 2, 4, 6, 8):
        for split in ((0.5, 0.7) if kg else (0.5,)):
            for vx in (0.0, 0.3):
                h7.append(Cond(f"m{kg}_s{int(split*100)}_v{vx}", twist=(vx, 0, 0),
                               standing_flag=(vx == 0.0), **carry(kg, split),
                               tags={"kg": kg, "split": split, "vx": vx}))
    for vx in (0.0, 0.3):
        h7.append(Cond(f"m4_s50_v{vx}_palm", twist=(vx, 0, 0), standing_flag=(vx == 0.0), force_pos_ratio=1.0,
                       **carry(4, 0.5), tags={"kg": 4, "split": 0.5, "vx": vx, "variant": "palm_site"}))
        h7.append(Cond(f"m4_s50_v{vx}_fcmd", twist=(vx, 0, 0), standing_flag=(vx == 0.0), f_cmd_mode="load",
                       **carry(4, 0.5), tags={"kg": 4, "split": 0.5, "vx": vx, "variant": "fcmd_eq_load"}))
    g["H7"] = h7
    # H8 torso impulses during a 4 kg carry (standing), backward and lateral.
    g["H8"] = [Cond(f"J{j}_{dn}", **carry(4, 0.5), torso_impulse_ns=j, torso_impulse_dir=dv, window_s=(5.0, 12.0),
                    duration_s=12.0, tags={"impulse_ns": j, "dir": dn})
               for j in (0, 5, 10, 20, 30) for dn, dv in (("back", (-1, 0, 0)), ("lat", (0, 1, 0)))]
    # H6 force field vs physical payload (4 kg, COM centred 50/50 and offset 70/30), stand + walk.
    h6 = []
    for split in (0.5, 0.7):
        for vx in (0.0, 0.3):
            base = dict(twist=(vx, 0, 0), standing_flag=(vx == 0.0), load_onset_s=0.0, load_ramp_s=STEP_DT)
            tg = {"kg": 4, "split": split, "vx": vx}
            h6.append(Cond(f"ffcom_s{int(split*100)}_v{vx}", **carry(4, split), **base, tags={**tg, "load": "field@wristCoM"}))
            h6.append(Cond(f"ffpalm_s{int(split*100)}_v{vx}", **carry(4, split), force_pos_ratio=1.0, **base,
                           tags={**tg, "load": "field@palm"}))
            h6.append(Cond(f"mass_s{int(split*100)}_v{vx}", payload_left_kg=4 * split, payload_right_kg=4 * (1 - split),
                           **base, tags={**tg, "load": "rigid mass@palm"}))
    g["H6"] = h6
    # WS: action-bound feasibility over the hand workspace (HAND_WORKSPACE_VALID corners/centre), 0 kg standing.
    g["WS"] = [Cond(f"x{x}_z{z}", hand_left=(x, 0.15, z), hand_right=(x, -0.15, z), load_onset_s=1e9,
                    tags={"x": x, "z": z}) for x in (0.20, 0.275, 0.35) for z in (0.05, 0.20, 0.35)]
    # CMP: 2x2 (FF off/chain x kd nominal/retuned) x payload 0/2/4 kg x stand/walk x delay 0/20 ms,
    # attach at 3 s, release at 13 s, 18 s trials. Plus arm-only FF at 2 kg (shows the load moving to the waist).
    cmp = []
    ctrl = {"C00": ("off", "nominal"), "C01": ("off", "retuned"), "C10": ("chain", "nominal"), "C11": ("chain", "retuned")}
    for kg in (0, 2, 4):
        for vx in (0.0, 0.3):
            for dl in (0, 1):
                for cid, (ff, kd) in ctrl.items():
                    cmp.append(Cond(f"{cid}_m{kg}_v{vx}_d{dl}", duration_s=18.0, window_s=(8.0, 13.0), twist=(vx, 0, 0),
                                    standing_flag=(vx == 0.0), load_onset_s=1e9, action_delay_steps=dl, ff=ff, kd=kd,
                                    payload_kg=float(kg), attach_t=3.0, release_t=13.0,
                                    tags={"ctrl": cid, "ff": ff, "kd": kd, "kg": kg, "vx": vx, "delay_ms": 20 * dl}))
    for dl in (0, 1):
        cmp.append(Cond(f"CA0_m2_v0.0_d{dl}", duration_s=18.0, window_s=(8.0, 13.0), load_onset_s=1e9, action_delay_steps=dl,
                        ff="arm", kd="nominal", payload_kg=2.0, attach_t=3.0, release_t=13.0,
                        tags={"ctrl": "CA0", "ff": "arm", "kd": "nominal", "kg": 2, "vx": 0.0, "delay_ms": 20 * dl}))
    g["CMP"] = cmp
    # LAT: which loop is latency-fragile? 20 ms delay on all / upper (waist+arms) / lower (legs) actions.
    lat = []
    for kg in (0, 2):
        for cid, (ff, kd) in (("C00", ("off", "nominal")), ("C11", ("chain", "retuned"))):
            for dj in ("all", "upper", "lower"):
                lat.append(Cond(f"{cid}_m{kg}_d1_{dj}", duration_s=18.0, window_s=(8.0, 13.0), load_onset_s=1e9,
                                action_delay_steps=1, delay_joints=dj, ff=ff, kd=kd, payload_kg=float(kg),
                                attach_t=3.0, release_t=13.0,
                                tags={"ctrl": cid, "kg": kg, "delay_ms": 20, "delay_joints": dj}))
    g["LAT"] = lat
    # WHY: why does chain FF make 4 kg fall? onset transient (ramp) vs the policy using arm sag as its load cue (mask).
    why = []
    for kg in (3, 4):
        for vx in (0.0, 0.3):
            for nm, kw in (("C00", dict(ff="off")), ("C10", dict(ff="chain")), ("C10ramp", dict(ff="chain", ff_ramp_s=1.0)),
                           ("C10mask", dict(ff="chain", obs_mask_ff=True)), ("C10rampmask", dict(ff="chain", ff_ramp_s=1.0, obs_mask_ff=True))):
                why.append(Cond(f"{nm}_m{kg}_v{vx}", duration_s=18.0, window_s=(8.0, 13.0), twist=(vx, 0, 0),
                                standing_flag=(vx == 0.0), load_onset_s=1e9, payload_kg=float(kg), attach_t=3.0, release_t=13.0,
                                tags={"ctrl": nm, "kg": kg, "vx": vx}, **kw))
    g["WHY"] = why
    # GAIN: how much load compensation does the frozen lower body tolerate? chain FF gain sweep.
    g["GAIN"] = [Cond(f"g{gn}_m{kg}_v{vx}", duration_s=18.0, window_s=(8.0, 13.0), twist=(vx, 0, 0), standing_flag=(vx == 0.0),
                      load_onset_s=1e9, payload_kg=float(kg), attach_t=3.0, release_t=13.0, ff="chain" if gn > 0 else "off",
                      ff_gain=gn if gn > 0 else 1.0, tags={"ff_gain": gn, "kg": kg, "vx": vx})
                 for kg in (2, 3) for vx in (0.0, 0.3) for gn in (0.0, 0.25, 0.5, 0.75, 1.0)]
    # ACC (milestone step 1): pelvis fixed, 3x3 target grid; current upper body (policy, + chain FF at 2 kg) vs the
    # reference upper body (IK + gravity comp incl. payload + Cartesian integral feedback). 2 kg attached at 3 s,
    # settled carry window 5-13 s; unloaded trials use the same window.
    acc = []
    for x in (0.20, 0.275, 0.35):
        for z in (0.05, 0.20, 0.35):
            tg = dict(hand_left=(x, 0.15, z), hand_right=(x, -0.15, z))
            for up, kg in (("policy", 0), ("ref", 0), ("policy", 2), ("ref", 2)):
                acc.append(Cond(f"{up}_m{kg}_x{x}_z{z}", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9,
                                pin_base=True, upper=up, ff=("chain" if (up == "policy" and kg) else "off"),
                                payload_kg=float(kg), attach_t=3.0, release_t=13.0, **tg,
                                tags={"upper": up, "kg": kg, "x": x, "z": z}))
    g["ACC"] = acc
    # BAL (milestone step 2): same upper body + target + payload under fixed pelvis / free standing / walking 0.3.
    bal = []
    tgc = dict(hand_left=(0.275, 0.15, 0.20), hand_right=(0.275, -0.15, 0.20))
    for up in ("ref", "refarms", "policy"):
        for kg in (0, 2):
            for mode, vx, pin in (("fixed", 0.0, True), ("stand", 0.0, False), ("walk", 0.3, False)):
                for dl in (0, 1):
                    bal.append(Cond(f"{up}_m{kg}_{mode}_d{dl}", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9,
                                    twist=(vx, 0, 0), standing_flag=(vx == 0.0), pin_base=pin,
                                    upper=("ref" if up.startswith("ref") else up), ref_waist=("policy" if up == "refarms" else "ref"),
                                    ff=("chain" if (up == "policy" and kg) else "off"), ff_gain=(0.5 if up == "policy" else 1.0),
                                    action_delay_steps=dl, payload_kg=float(kg), attach_t=3.0, release_t=13.0, **tgc,
                                    tags={"upper": up, "kg": kg, "mode": mode, "delay_ms": 20 * dl}))
    # the policy's own mean upper-body targets at the centre target, held constant (does the walker need its
    # upper body actively in the balance loop?)
    HOLD = tuple(json.load(open(_REPO / "eval_out/partc/policy_mean_targets_center.json"))) \
        if (_REPO / "eval_out/partc/policy_mean_targets_center.json").exists() else None
    for mode, vx in (("stand", 0.0), ("walk", 0.3)):
        for sc in ("arms", "waist"):
            bal.append(Cond(f"hold{sc}_m0_{mode}_d0", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9,
                            twist=(vx, 0, 0), standing_flag=(vx == 0.0), upper="hold", override_scope=sc,
                            hold_targets=HOLD,
                            attach_t=3.0, release_t=13.0, **tgc, tags={"upper": f"hold_{sc}", "kg": 0, "mode": mode, "delay_ms": 0}))
        bal.append(Cond(f"hold_m0_{mode}_d0", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9, twist=(vx, 0, 0),
                        standing_flag=(vx == 0.0), upper="hold", hold_targets=tuple([0.00800000037997961, 0.008999999612569809, -0.33239999413490295, -0.23849999904632568, 0.211899995803833, -0.006800000090152025, 0.16140000522136688, -0.03869999945163727, -0.07429999858140945, -0.07450000196695328, -0.23849999904632568, -0.25679999589920044, -0.012799999676644802, 0.16140000522136688, 0.049400001764297485, -0.025299999862909317, 0.024800000712275505]), attach_t=3.0, release_t=13.0,
                        **tgc, tags={"upper": "hold", "kg": 0, "mode": mode, "delay_ms": 0}))
    g["BAL"] = bal
    # ARMS: an external controller owns only the arms (the walker keeps its waist). What breaks balance: the IK posture,
    # gravity compensation, or the palm feedback?
    arms = []
    for kg in (0, 2):
        for mode, vx in (("stand", 0.0), ("walk", 0.3)):
            for nm, kw in (("ref", dict(ref_posture="ik")),                                   # IK + gc + feedback
                           ("ikonly", dict(ref_posture="ik", ref_gc=False, ref_ki=0.0)),       # IK posture only
                           ("holdgc", dict(ref_posture="hold", ref_ki=0.0)),                   # policy posture + gc
                           ("holdgcfb", dict(ref_posture="hold")),                             # policy posture + gc + feedback
                           ("hold", dict(ref_posture="hold", ref_gc=False, ref_ki=0.0))):      # policy posture only
                arms.append(Cond(f"{nm}_m{kg}_{mode}", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9,
                                 twist=(vx, 0, 0), standing_flag=(vx == 0.0), upper="ref", ref_waist="policy",
                                 hold_targets=HOLD, payload_kg=float(kg), attach_t=3.0, release_t=13.0, **tgc,
                                 tags={"arms": nm, "kg": kg, "mode": mode}, **kw))
    g["ARMS"] = arms
    # UNCAP: compensation as feedforward torque (no setpoint clamp) and a shared waist (walker keeps its waist setpoint,
    # payload torque added on top).
    unc = []
    for x, z in ((0.275, 0.20), (0.35, 0.20), (0.275, 0.35), (0.35, 0.35)):
        unc.append(Cond(f"refT_m2_fixed_x{x}_z{z}", duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9, pin_base=True,
                        upper="ref", ref_comp="torque", payload_kg=2.0, attach_t=3.0, release_t=13.0,
                        hand_left=(x, 0.15, z), hand_right=(x, -0.15, z), tags={"x": x, "z": z, "mode": "fixed"}))
    for kg in (0, 2):
        for mode, vx in (("stand", 0.0), ("walk", 0.3)):
            base = dict(duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9, twist=(vx, 0, 0), standing_flag=(vx == 0.0),
                        payload_kg=float(kg), attach_t=3.0, release_t=13.0, **tgc)
            unc.append(Cond(f"refT_m{kg}_{mode}", upper="ref", ref_comp="torque", tags={"v": "refT", "kg": kg, "mode": mode}, **base))
            unc.append(Cond(f"refarmsT_wff_m{kg}_{mode}", upper="ref", ref_waist="policy", ref_comp="torque", waist_payload_ff=True,
                            tags={"v": "refarmsT+waistFF", "kg": kg, "mode": mode}, **base))
            unc.append(Cond(f"policy_wff_m{kg}_{mode}", waist_payload_ff=True, tags={"v": "policy+waistFF", "kg": kg, "mode": mode}, **base))
    g["UNCAP"] = unc
    # VAL (checkpoint selection) and MILE (held-out test) for the milestone: 2 kg carry at 0.3 m/s, palms within 2 cm.
    # Payload attached at 3 s, released at 13 s, settled window 5-13 s. No controller changes (ff off): the walker
    # under test supplies everything it has (the uncapped walker includes its own gravity compensation).
    T = dict(duration_s=18.0, window_s=(5.0, 13.0), load_onset_s=1e9, attach_t=3.0, release_t=13.0)
    val_tg = dict(hand_left=(0.30, 0.15, 0.15), hand_right=(0.30, -0.15, 0.15))
    g["VAL"] = [Cond("val_m1.5_walk_d0", twist=(0.3, 0, 0), standing_flag=False, payload_kg=1.5, **val_tg, **T, tags={"kg": 1.5, "mode": "walk", "delay_ms": 0}),
                Cond("val_m1.5_walk_d1", twist=(0.3, 0, 0), standing_flag=False, payload_kg=1.5, action_delay_steps=1, **val_tg, **T,
                     tags={"kg": 1.5, "mode": "walk", "delay_ms": 20}),
                Cond("val_m3_stand_d0", payload_kg=3.0, **val_tg, **T, tags={"kg": 3, "mode": "stand", "delay_ms": 0})]
    mile = []
    for kg in (0, 1, 2, 3, 4):
        for mode, vx in (("stand", 0.0), ("walk", 0.3)):
            for dl in (0, 1):
                mile.append(Cond(f"m{kg}_{mode}_d{dl}", twist=(vx, 0, 0), standing_flag=(vx == 0.0), payload_kg=float(kg),
                                 action_delay_steps=dl, **tgc, **T, tags={"set": "load", "kg": kg, "mode": mode, "delay_ms": 20 * dl}))
    for x in (0.20, 0.275, 0.35):
        for z in (0.05, 0.20, 0.35):
            mile.append(Cond(f"grid_x{x}_z{z}_m2_walk", twist=(0.3, 0, 0), standing_flag=False, payload_kg=2.0,
                             hand_left=(x, 0.15, z), hand_right=(x, -0.15, z), **T, tags={"set": "grid", "x": x, "z": z}))
    for j in (10, 20):
        for dn, dv in (("back", (-1, 0, 0)), ("lat", (0, 1, 0))):
            mile.append(Cond(f"push{j}_{dn}_m2_walk", twist=(0.3, 0, 0), standing_flag=False, payload_kg=2.0, torso_impulse_ns=j,
                             torso_impulse_dir=dv, torso_impulse_t=8.0, **tgc, **T, tags={"set": "push", "impulse_ns": j, "dir": dn}))
    g["MILE"] = mile
    # PRE: mid-episode mass attach vs the equivalent palm-site force step (pre-check 2); no controller change.
    g["PRE"] = [Cond("mass_attach_2kg", duration_s=18.0, window_s=(8.0, 13.0), load_onset_s=1e9, payload_kg=2.0,
                     attach_t=3.0, release_t=13.0, tags={"load": "mass"}),
                Cond("field_palm_step_2kg", duration_s=18.0, window_s=(8.0, 13.0), **carry(2, 0.5), load_onset_s=3.0,
                     load_ramp_s=STEP_DT, force_pos_ratio=1.0, attach_t=3.0, release_t=13.0, tags={"load": "field@palm"})]
    # H9 checkpoint curve: one condition (4 kg 50/50 standing + walking).
    g["H9"] = [Cond("m4_s50_v0.0", **carry(4, 0.5), tags={"kg": 4, "vx": 0.0}),
               Cond("m4_s50_v0.3", twist=(0.3, 0, 0), standing_flag=False, **carry(4, 0.5), tags={"kg": 4, "vx": 0.3})]
    return g


# ----------------------------------------------------------------------------- env / policy
def build(ckpt: str, num_envs: int, seed: int, video: bool = False):
    import humanoid_carry_mjlab.registry  # noqa: F401
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    task = "Humanoid-ForceReactive-Flat-Unitree-G1"
    env_cfg = load_env_cfg(task, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    if video:
        v = env_cfg.viewer
        v.width, v.height, v.distance, v.elevation, v.azimuth, v.max_extra_envs = 640, 480, 2.4, -12.0, -40.0, 0
    agent_cfg = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0", render_mode="rgb_array" if video else None)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(task)(venv, asdict(agent_cfg), device="cuda:0")
    return env, venv, runner


def load_policy(runner, ckpt: str):
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    return runner.get_inference_policy(device="cuda:0")


class Rig:
    """Handles into the live env used to pin commands and read signals."""

    def __init__(self, env):
        import mujoco
        self.env = env
        cm = env.command_manager
        self.twist = cm.get_term("twist")
        self.hand_pose = cm.get_term("hand_pose")
        self.wrench = cm.get_term("hand_wrench")
        self.field = cm.get_term("hand_disturbance")
        self.robot = env.scene["robot"]
        self.act = env.action_manager.get_term("joint_pos")
        jn = list(self.robot.joint_names)
        self.joint_names = jn
        self.arm_idx = [jn.index(f"{s}_{a}_joint") for s in ("left", "right") for a in ARM]
        self.waist_idx = [jn.index(n) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
        tn = list(self.act.target_names)
        self.act_arm_idx = [tn.index(f"{s}_{a}_joint") for s in ("left", "right") for a in ARM]
        self.act_names = tn
        an = list(self.robot.actuator_names)
        self.tau_arm_idx = [an.index(f"{s}_{a}_joint") for s in ("left", "right") for a in ARM]
        mjm = env.sim.mj_model
        lims = []
        for s in ("left", "right"):
            for a in ARM:
                i = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{s}_{a}_joint")
                if i < 0:
                    i = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_{a}_joint")
                lims.append(mjm.actuator_forcerange[i, 1])
        self.tau_lim = torch.tensor(lims, device=env.device, dtype=torch.float32)
        sids, _ = self.robot.find_sites(("left_hand_grasp", "right_hand_grasp"), preserve_order=True)
        self.site_ids = list(sids)
        tid, _ = self.robot.find_bodies(("torso_link",), preserve_order=True)
        self.torso_id = int(tid[0])
        self.contact = env.scene["feet_ground_contact"]
        self._setup_controllers()

    def _setup_controllers(self):
        """Feedforward + damping hooks. Expands the needed model fields once, before any rollout."""
        import mujoco
        from humanoid_carry_mjlab.mdp.torque_curriculum import HandJacobianComputer
        env, mjm, dev = self.env, self.env.sim.mj_model, self.env.device
        need = tuple(f for f in ("body_mass", "body_ipos", "actuator_biasprm") if f not in env.sim._expanded_fields)
        if need:
            env.sim.expand_model_fields(need)
        gid = lambda typ, n: mujoco.mj_name2id(mjm, typ, f"robot/{n}") if mujoco.mj_name2id(mjm, typ, f"robot/{n}") >= 0 else mujoco.mj_name2id(mjm, typ, n)
        W = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
        self.ff_sides = {}
        for side in ("left", "right"):
            names = list(W) + [f"{side}_{a}_joint" for a in ARM]
            jids = torch.tensor([self.joint_names.index(n) for n in names], device=dev, dtype=torch.long)
            aids = [gid(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
            K = torch.tensor([mjm.actuator_gainprm[a, 0] for a in aids], device=dev, dtype=torch.float32)
            self.ff_sides[side] = dict(jac=HandJacobianComputer(env, self.robot, jids), K=K,
                                       body=gid(mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link"),
                                       site=self.site_ids[0 if side == "left" else 1])
        # processed-target columns: [waist(3), left arm(7), right arm(7)]
        cols = list(W) + [f"{s}_{a}_joint" for s in ("left", "right") for a in ARM]
        self.ff_tidx = torch.tensor([self.act_names.index(n) for n in cols], device=dev, dtype=torch.long)
        jr = torch.tensor(np.array([mjm.jnt_range[gid(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cols]), device=dev, dtype=torch.float32)
        self.ff_lo, self.ff_hi = jr[:, 0], jr[:, 1]
        self.dq_ff = None
        self.ff_last_err = 0.0
        orig = self.act.process_actions

        def process_with_ff(actions, _orig=orig):
            _orig(actions)
            pa = self.act._processed_actions
            if getattr(self, "pin_legs", False):
                pa[:, self.lower_cols] = self.act._offset[:, self.lower_cols] if torch.is_tensor(self.act._offset) and self.act._offset.dim() == 2 else self.act._offset
            if getattr(self, "ref_targets", None) is not None:
                a_ = getattr(self, "ref_alpha", 1.0)
                sc = "arms" if getattr(self, "ref_arms_only", False) else getattr(self, "override_scope", "all")
                sl = {"all": slice(0, 17), "arms": slice(3, 17), "waist": slice(0, 3)}[sc]
                cols, src = self.ff_tidx[sl], self.ref_targets[:, sl]
                pa[:, cols] = (1.0 - a_) * pa[:, cols] + a_ * src
                return
            if self.dq_ff is not None:
                pa = self.act._processed_actions
                want = pa[:, self.ff_tidx] + self.dq_ff
                pa[:, self.ff_tidx] = torch.maximum(torch.minimum(want, self.ff_hi), self.ff_lo)
                self._ff_expected = want
        self.act.process_actions = process_with_ff
        # damping
        KD = {"shoulder_pitch": 4.0, "shoulder_roll": 2.8, "shoulder_yaw": 2.7, "elbow": 2.55, "wrist_pitch": 1.48, "wrist_yaw": 1.12}
        self.kd_aids, kd_new = [], []
        for s in ("left", "right"):
            for a, v in KD.items():
                self.kd_aids.append(gid(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_{a}_joint")); kd_new.append(v)
        self.kd_nominal = torch.tensor([-float(mjm.actuator_biasprm[a, 2]) for a in self.kd_aids], device=dev)
        self.kd_retuned = torch.tensor(kd_new, device=dev)
        self.kd_mode = "nominal"
        up = [i for i, n in enumerate(self.act_names) if n.startswith("waist") or any(k in n for k in ("shoulder", "elbow", "wrist"))]
        self.upper_cols = torch.tensor(up, device=dev, dtype=torch.long)
        self.lower_cols = torch.tensor([i for i in range(len(self.act_names)) if i not in up], device=dev, dtype=torch.long)
        assert len(up) == 17 and len(self.lower_cols) == 12, (len(up), len(self.lower_cols))
        # actor-obs columns of joint_pos (joint_pos_rel, entity joint order) for the 17 FF joints
        om = env.observation_manager
        names, dims = om.active_terms["actor"], om.group_obs_term_dim["actor"]
        off = 0
        for n_, d_ in zip(names, dims):
            if n_ == "joint_pos":
                break
            off += int(np.prod(d_))
        assert names[names.index("joint_pos")] == "joint_pos" and int(np.prod(dims[names.index("joint_pos")])) == len(self.joint_names)
        W3 = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
        cols = list(W3) + [f"{s_}_{a_}_joint" for s_ in ("left", "right") for a_ in ARM]
        self.body_gids = self.robot.indexing.body_ids
        fid, _ = self.robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)
        self.foot_ids = list(fid)
        self.obs_jp_cols = torch.tensor([off + self.joint_names.index(n_) for n_ in cols], device=dev, dtype=torch.long)

    def setup_ref(self, c: Cond):
        """Reference upper body: IK posture for the commanded palms (waist upright), gravity compensation of
        the whole chain from the simulator's bias forces (an attached payload is part of the model, so this is
        known-load compensation), integral Cartesian palm feedback through each arm's Jacobian."""
        import sys as _s
        _s.path.insert(0, str(_REPO / "analysis"))
        from g1_arm_model import ARM_JOINTS as _AJ, arm_qadr, compile_g1, default_qpos, solve_arm_ik
        from arm_load_budget import NOMINAL
        if not hasattr(self, "_ik_model"):
            self._ik_model = compile_g1(fixed_base=True, no_contacts=True)
        m = self._ik_model
        q = default_qpos(m)
        q[m.jnt_qposadr[m.joint("waist_pitch_joint").id]] = c.ref_waist_pitch
        errs = []
        for side, tgt in (("left", c.hand_left), ("right", c.hand_right)):
            q, e = solve_arm_ik(m, q, side, tgt, nominal=NOMINAL[side])
            errs.append(e)
        q_ik = [0.0, 0.0, c.ref_waist_pitch] + [float(q[a]) for side in ("left", "right") for a in arm_qadr(m, side)]
        if c.ref_posture == "hold":
            q_ik = list(c.hold_targets)
        dev = self.env.device
        self.ref_q_ik = torch.tensor(q_ik, device=dev)
        self.ref_ik_err = errs
        self.ref_off = torch.zeros(self.env.num_envs, 14, device=dev)
        if not hasattr(self, "ref_dofs"):
            L, R = self.ff_sides["left"], self.ff_sides["right"]
            self.ref_dofs = torch.cat([L["jac"]._joint_dof_ids, R["jac"]._joint_dof_ids[3:]])
            self.ref_K = torch.cat([L["K"], R["K"][3:]])
            import mujoco as _mj
            mjm = self.env.sim.mj_model
            W3 = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
            names = list(W3) + [f"{s_}_{a_}_joint" for s_ in ("left", "right") for a_ in ARM]
            aid = [_mj.mj_name2id(mjm, _mj.mjtObj.mjOBJ_ACTUATOR, f"robot/{n}") for n in names]
            aid = [a if a >= 0 else _mj.mj_name2id(mjm, _mj.mjtObj.mjOBJ_ACTUATOR, n) for a, n in zip(aid, names)]
            self.ref_lim = torch.tensor([mjm.actuator_forcerange[a, 1] for a in aid], device=dev, dtype=torch.float32)

    def compute_ref(self, c: Cond):
        from mjlab.utils.lab_api.math import quat_apply
        d = self.robot.data
        tau_g = self.env.sim.data.qfrc_bias[:, self.ref_dofs]                   # (N, 17) incl. payload
        dq_g = tau_g / self.ref_K if (c.ref_gc and c.ref_comp == "setpoint") else torch.zeros_like(tau_g)
        if c.ref_gc and c.ref_comp == "torque":
            tff = torch.clamp(tau_g, -self.ref_lim, self.ref_lim)
            if c.ref_waist == "policy":
                tff[:, :3] = 0.0                                                     # walker owns the waist
            self.ff_torque = tff
        pp, pq = d.root_link_pos_w, d.root_link_quat_w
        for i, (side, tgt) in enumerate((("left", c.hand_left), ("right", c.hand_right))):
            sd = self.ff_sides[side]
            x = d.site_pos_w[:, sd["site"], :]
            xc = pp + quat_apply(pq, torch.tensor(tgt, device=pp.device).expand_as(pp))
            e = xc - x
            J = sd["jac"].compute_jacp(sd["body"], x)[:, :, 3:]                    # arm columns (N, 3, 7)
            JJt = J @ J.transpose(1, 2) + 1e-3 * torch.eye(3, device=J.device)
            dq = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e.unsqueeze(-1))).squeeze(-1)
            self.ref_off[:, 7 * i:7 * i + 7] = torch.clamp(self.ref_off[:, 7 * i:7 * i + 7] + c.ref_ki * dq, -0.6, 0.6)
        tgt_all = self.ref_q_ik.unsqueeze(0) + dq_g
        tgt_all[:, 3:] += self.ref_off
        self.ref_targets = torch.maximum(torch.minimum(tgt_all, self.ff_hi), self.ff_lo)

    def apply_ff_torque(self, c: Cond, attached: bool):
        """Write feedforward joint torque (ref torque-mode compensation and/or shared-waist payload torque)."""
        if not hasattr(self, "ref_dofs"):
            self.setup_ref(c)
        tff = getattr(self, "ff_torque", None)
        tff = torch.zeros(self.env.num_envs, 17, device=self.env.device) if tff is None else tff.clone() * getattr(self, "ref_alpha", 1.0)
        if c.waist_payload_ff and attached and c.payload_kg > 0:
            F = torch.tensor([0.0, 0.0, -(c.payload_kg / 2) * G], device=self.env.device)
            d = self.robot.data
            for side in ("left", "right"):
                sd = self.ff_sides[side]
                J = sd["jac"].compute_jacp(sd["body"], d.site_pos_w[:, sd["site"], :])
                tff[:, :3] += -torch.einsum("nkj,k->nj", J, F)[:, :3]
            tff[:, :3] = torch.clamp(tff[:, :3], -self.ref_lim[:3], self.ref_lim[:3])
        qa = self.env.sim.data.qfrc_applied
        qa[:, self.ref_dofs] = tff
        self.ff_torque = None

    def clear_ff_torque(self):
        if hasattr(self, "ref_dofs"):
            self.env.sim.data.qfrc_applied[:, self.ref_dofs] = 0.0
        self.ff_torque = None

    def set_kd(self, mode: str):
        if mode == self.kd_mode:
            return
        kd = self.kd_retuned if mode == "retuned" else self.kd_nominal
        self.env.sim.model.actuator_biasprm[:, self.kd_aids, 2] = -kd
        self.kd_mode = mode

    def compute_ff(self, mode: str, kg_per_hand: float):
        """Known-load feedforward: tau = -J^T (m g) at the palm site, per hand; arm joints get their own share,
        the waist (chain mode) the sum over both hands. Returned as target offsets tau/K, columns as ff_tidx."""
        if mode == "off" or kg_per_hand <= 0.0:
            self.dq_ff = None
            return
        F = torch.tensor([0.0, 0.0, -kg_per_hand * G], device=self.env.device)
        d = self.robot.data
        tau_w = 0.0
        arm = []
        for side in ("left", "right"):
            sd = self.ff_sides[side]
            J = sd["jac"].compute_jacp(sd["body"], d.site_pos_w[:, sd["site"], :])     # (N, 3, 10)
            tau = -torch.einsum("nkj,k->nj", J, F)                                      # (N, 10)
            arm.append(tau[:, 3:] / sd["K"][3:])
            tau_w = tau_w + tau[:, :3]
        Kw = self.ff_sides["left"]["K"][:3]
        dqw = tau_w / Kw if mode == "chain" else torch.zeros_like(tau_w)
        self.dq_ff = torch.cat([dqw] + arm, dim=1)

    # -- pinning
    def pin(self, c: Cond, t: float):
        n = self.env.num_envs
        dev = self.env.device
        tw = torch.tensor(c.twist, device=dev, dtype=torch.float32)
        self.twist.vel_command_b[:] = tw
        zero_cmd = float(torch.linalg.norm(tw)) == 0.0
        self.twist.is_standing_env[:] = bool(c.standing_flag and zero_cmd)
        if hasattr(self.twist, "is_heading_env"):
            self.twist.is_heading_env[:] = False
        self.twist.time_left[:] = 1e9
        self.hand_pose.hand_pose_b[:, :3] = torch.tensor(c.hand_left, device=dev)
        self.hand_pose.hand_pose_b[:, 3:] = torch.tensor(c.hand_right, device=dev)
        if getattr(self.hand_pose, "torso_relative", False):
            self.hand_pose._convert_to_torso_frame(torch.arange(n, device=dev))
        self.hand_pose.time_left[:] = 1e9
        # load profile
        s = 0.0 if t < c.load_onset_s else min(1.0, (t - c.load_onset_s) / max(c.load_ramp_s, 1e-6))
        if c.release_t is not None and c.payload_kg == 0 and t >= c.release_t:   # field-step trials: release
            s = 0.0
        fl = torch.tensor(c.f_left_w, device=dev) * s
        fr = torch.tensor(c.f_right_w, device=dev) * s
        from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime
        f = self.field
        f.regime[:] = int(DisturbanceRegime.CARRY)          # world-frame, no rotation
        f._use_spring[:] = False
        f.target_force_b[:, 0, :] = fl
        f.target_force_b[:, 1, :] = fr
        f.ramp_duration[:] = STEP_DT
        f.hold_duration[:] = 1e9
        f.phase_timer[:] = 0.5                               # inside the hold phase -> schedule scale 1
        f._left_force_pos_ratio[:] = c.force_pos_ratio
        f._right_force_pos_ratio[:] = c.force_pos_ratio
        f.time_left[:] = 1e9
        # force / stiffness command seen by the policy
        w = self.wrench
        if c.f_cmd_mode == "load":
            w.force_stiffness_cmd[:, :3] = fl
            w.force_stiffness_cmd[:, 3:6] = fr
        else:
            w.force_stiffness_cmd[:, :6] = 0.0
        w.force_stiffness_cmd[:, 6:8] = c.k_cmd
        w.time_left[:] = 1e9
        return fl, fr

    def set_payload(self, left_kg: float, right_kg: float):
        """Rigid point mass at each palm site: add to the wrist_yaw_link mass, move its COM
        (inertia tensor left unchanged -- point-mass approximation), then set_const."""
        import mujoco
        from mjlab.managers.event_manager import RecomputeLevel
        sim = self.env.sim
        need = tuple(f for f in ("body_mass", "body_ipos") if f not in sim._expanded_fields)
        if need:
            sim.expand_model_fields(need)
        mjm = sim.mj_model
        if not hasattr(self, "_payload_default"):
            self._payload_default = {}
            for side in ("left", "right"):
                b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"robot/{side}_wrist_yaw_link")
                s_ = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, f"robot/{side}_hand_grasp")
                assert b >= 0 and s_ >= 0, "wrist body / grasp site not found"
                self._payload_default[side] = (b, float(mjm.body_mass[b]), mjm.body_ipos[b].copy(), mjm.site_pos[s_].copy())
        for side, kg in (("left", left_kg), ("right", right_kg)):
            b, m0, ip0, sp = self._payload_default[side]
            m1 = m0 + kg
            ip1 = (m0 * ip0 + kg * sp) / m1
            sim.model.body_mass[:, b] = m1
            sim.model.body_ipos[:, b] = torch.tensor(ip1, device=self.env.device, dtype=torch.float32)
        sim.recompute_constants(RecomputeLevel.set_const)
        self.payload = (left_kg, right_kg)

    def torso_push(self, c: Cond, t: float):
        on = c.torso_impulse_ns > 0 and c.torso_impulse_t <= t < c.torso_impulse_t + 0.1
        F = torch.zeros(self.env.num_envs, 1, 3, device=self.env.device)
        if on:
            u = torch.tensor(c.torso_impulse_dir, device=self.env.device, dtype=torch.float32)
            F[:, 0, :] = u / torch.linalg.norm(u) * (c.torso_impulse_ns / 0.1)
        self.robot.write_external_wrench_to_sim(F, torch.zeros_like(F), body_ids=[self.torso_id])

    # -- signals
    def hand_pos_b(self):
        from mjlab.utils.lab_api.math import quat_apply_inverse
        d = self.robot.data
        p = d.root_link_pos_w
        q = d.root_link_quat_w
        out = []
        for sid in self.site_ids:
            out.append(quat_apply_inverse(q, d.site_pos_w[:, sid, :] - p))
        return torch.stack(out, dim=1)  # (N, 2, 3)

    def measured_force(self):
        f = self.field
        if not getattr(f, "measured_readback_available", False) or getattr(f, "measured_force_w", None) is None:
            raise RuntimeError("force readback unavailable -- refusing to fall back to requested force")
        return f.measured_force_w.clone()  # (N, 2, 3) world


class VideoRecorderMulti:
    """Streams one mp4 per selected env (25 fps), with palm-target / payload markers and a HUD."""

    def __init__(self, env, rig, c: Cond, env_ids, out_dir: Path, tag: str):
        import imageio
        self.env, self.rig, self.c, self.ids, self.dir, self.tag = env, rig, c, list(env_ids), Path(out_dir), tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.paths = {i: self.dir / f"{tag}_{c.name}_env{i}.mp4" for i in self.ids}
        self.w = {i: imageio.get_writer(str(p), fps=25, codec="libx264", quality=7, macro_block_size=8) for i, p in self.paths.items()}
        self.fell = {i: None for i in self.ids}

    def frame(self, k: int, t: float, alive, payload_kg: float):
        import mujoco
        from PIL import Image, ImageDraw
        from mjlab.utils.lab_api.math import quat_apply
        if k % 2:
            return
        r = self.env._offline_renderer
        d = self.rig.robot.data
        hb = self.rig.hand_pos_b()
        cmd = torch.tensor([self.c.hand_left, self.c.hand_right], device=hb.device)
        err = torch.linalg.norm(hb - cmd, dim=-1)
        for i in self.ids:
            if not bool(alive[i]) and self.fell[i] is None:
                self.fell[i] = t
            r._cfg.env_idx = i
            r.update(self.env.sim.data, debug_vis_callback=None)
            sc = r.renderer.scene

            def ball(pos, rad, rgba):
                if sc.ngeom >= sc.maxgeom:
                    return
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]),
                                    np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
                sc.ngeom += 1
            pp, pq = d.root_link_pos_w[i], d.root_link_quat_w[i]
            for h, tg in enumerate((self.c.hand_left, self.c.hand_right)):
                tw = (pp + quat_apply(pq.unsqueeze(0), torch.tensor([tg], device=pp.device, dtype=pp.dtype))[0]).cpu().numpy()
                ball(tw, 0.02, (0.1, 0.9, 0.2, 0.9))
                sw = d.site_pos_w[i, self.rig.site_ids[h]].cpu().numpy()
                if payload_kg > 0:
                    ball(sw, 0.03 + 0.012 * payload_kg, (1.0, 0.55, 0.1, 0.85))
                else:
                    ball(sw, 0.015, (1.0, 0.2, 0.2, 0.9))
            img = Image.fromarray(r.render())
            dr = ImageDraw.Draw(img)
            ph = "pre-pickup" if (self.c.attach_t is not None and t < self.c.attach_t) else (
                "after release" if (self.c.release_t is not None and t >= self.c.release_t) else "carry")
            v = float(d.root_link_lin_vel_b[i, 0])
            lines = [f"{self.tag} | {self.c.name}",
                     f"t={t:5.2f}s  {ph}  payload {payload_kg:.1f} kg  cmd vx {self.c.twist[0]:.2f}  delay {20 * self.c.action_delay_steps} ms",
                     f"palm err L {100 * float(err[i, 0]):5.1f} cm  R {100 * float(err[i, 1]):5.1f} cm  vx {v:+.2f} m/s",
                     "green = commanded palm, orange = palm + payload"]
            if self.fell[i] is not None:
                lines.append(f"FELL at t={self.fell[i]:.2f}s (env auto-reset)")
            y = 6
            for ln in lines:
                dr.rectangle([4, y - 2, 8 + 6 * len(ln), y + 13], fill=(0, 0, 0))
                dr.text((8, y), ln, fill=(255, 80, 80) if ln.startswith("FELL") else (255, 255, 255))
                y += 17
            self.w[i].append_data(np.asarray(img))

    def close(self, per_env_outcome: dict):
        for i, w in self.w.items():
            w.close()
            o = per_env_outcome.get(i, "unknown")
            self.paths[i].rename(self.paths[i].with_name(self.paths[i].stem + f"_{o}.mp4"))


# ----------------------------------------------------------------------------- run one condition
def run_condition(env, venv, policy, rig: Rig, c: Cond, seed: int, n_raw: int = 3, video=None) -> tuple[dict, dict]:
    # Everything (payload edit, reset, pinning, rollout) inside one inference_mode: env buffers
    # touched in inference mode cannot be modified in place outside it afterwards.
    with torch.inference_mode():
        return _run_condition(env, venv, policy, rig, c, seed, n_raw, video)


def _run_condition(env, venv, policy, rig: Rig, c: Cond, seed: int, n_raw: int = 3, video=None) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if (c.payload_left_kg, c.payload_right_kg) != getattr(rig, "payload", (0.0, 0.0)):
        rig.set_payload(c.payload_left_kg, c.payload_right_kg)
    rig.set_kd(c.kd)
    rig.dq_ff = None
    rig.ref_targets = None
    if c.upper == "ref":
        rig.setup_ref(c)
    venv.reset()
    rig.pin(c, 0.0)
    pin_state = None
    rig.pin_legs = c.pin_base
    rig.ref_arms_only = (c.upper == "ref" and c.ref_waist == "policy")
    rig.override_scope = c.override_scope
    if c.pin_base:
        rd = rig.robot.data
        pos = rd.root_link_pos_w.clone(); pos[:, 2] += 0.05                     # feet off the ground
        pin_state = torch.cat([pos, rd.root_link_quat_w, torch.zeros_like(pos), torch.zeros_like(pos)], dim=-1).clone()
        pel, _ = rig.robot.find_bodies(("pelvis",), preserve_order=True)
        pel_id = int(pel[0])
    obs = venv.get_observations()  # first action sees post-reset commands for one step only
    N = env.num_envs
    T = int(round(c.duration_s / STEP_DT))
    dev = env.device
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell_t = torch.full((N,), float("nan"), device=dev)
    delay_q = []
    keep = {k: [] for k in ("t", "alive", "hand_b", "q_arm", "qd_arm", "tgt_arm", "act_arm", "tau_util",
                            "base_h", "contact", "vel_xy", "f_meas_w", "f_req_w", "q_waist", "tgt_waist",
                            "base_xy", "pitch", "yaw", "act_waist", "dq_ff_abs", "com_x_rel")}
    attached = False
    ff_err_max = 0.0
    wcols = [rig.act_names.index(rig.joint_names[i]) for i in rig.waist_idx]
    raw = {k: [] for k in ("q", "qd", "target", "action", "hand_b", "f_meas_w", "base_pos", "base_quat")}
    with torch.inference_mode():
        for k in range(T):
            t = k * STEP_DT
            fl, fr = rig.pin(c, t)
            rig.torso_push(c, t)
            if c.attach_t is not None:
                if not attached and c.attach_t <= t < c.release_t and c.payload_kg > 0:
                    rig.set_payload(c.payload_kg / 2, c.payload_kg / 2); attached = True
                if attached and t >= c.release_t:
                    rig.set_payload(0.0, 0.0); attached = False
                rig.compute_ff(c.ff if attached else "off", c.payload_kg / 2)
                if rig.dq_ff is not None and c.ff_gain != 1.0:
                    rig.dq_ff = rig.dq_ff * c.ff_gain
                if rig.dq_ff is not None and c.ff_ramp_s > 0:
                    rig.dq_ff = rig.dq_ff * min(1.0, (t - c.attach_t) / c.ff_ramp_s)
            if c.upper == "hold":
                rig.ref_targets = torch.tensor(c.hold_targets, device=dev).expand(env.num_envs, 17)
                rig.ref_alpha = min(1.0, t / c.ref_blend_s) if c.ref_blend_s > 0 else 1.0
            if c.upper == "ref":
                rig.compute_ref(c)
                rig.ref_alpha = min(1.0, t / c.ref_blend_s) if c.ref_blend_s > 0 else 1.0
            if (c.upper == "ref" and c.ref_comp == "torque") or c.waist_payload_ff:
                rig.apply_ff_torque(c, attached)
            if pin_state is not None:
                rig.robot.write_root_state_to_sim(pin_state)
                # cancel the whole robot's gravity wrench at the pelvis CoM so the base does not accelerate
                # between teleports (otherwise the arms feel reduced gravity and gravity compensation overshoots)
                dd = rig.robot.data
                mass = env.sim.model.body_mass[:, rig.body_gids]
                Mt = mass.sum(1, keepdim=True)
                com = (dd.body_com_pose_w[..., :3] * mass[..., None]).sum(1) / Mt
                Fw = torch.zeros(env.num_envs, 1, 3, device=dev); Fw[:, 0, 2] = Mt[:, 0] * G
                r = com - dd.body_com_pose_w[:, pel_id, :3]
                Tw = torch.cross(r, -Fw[:, 0], dim=-1).unsqueeze(1) * -1.0     # torque of the support force about pelvis CoM
                rig.robot.write_external_wrench_to_sim(Fw, Tw, body_ids=[pel_id])
            if c.obs_mask_ff and rig.dq_ff is not None:
                obs = obs.clone()
                obs["actor"][:, rig.obs_jp_cols] -= rig.dq_ff
            a = policy(obs)
            if c.action_delay_steps > 0:
                delay_q.append(a.clone())
                a_del = delay_q.pop(0) if len(delay_q) > c.action_delay_steps else torch.zeros_like(a)
                if c.delay_joints == "all":
                    a = a_del
                else:
                    upper = rig.upper_cols
                    sel = upper if c.delay_joints == "upper" else rig.lower_cols
                    a = a.clone(); a[:, sel] = a_del[:, sel]
            obs, _, dones, _ = venv.step(a)
            d = rig.robot.data
            done = dones.bool()
            newly = done & alive
            fell_t[newly] = t + STEP_DT
            alive = alive & ~done
            f_meas = rig.measured_force()
            tgt = rig.act._processed_actions
            if rig.dq_ff is not None:   # pre-check 3: what reached the actuators = clipped policy target + dq_ff
                pol = (torch.clamp(a, -1.0, 1.0) * rig.act._scale + rig.act._offset)[:, rig.ff_tidx]
                want = torch.maximum(torch.minimum(pol + rig.dq_ff, rig.ff_hi), rig.ff_lo)
                ff_err_max = max(ff_err_max, float((tgt[:, rig.ff_tidx] - want).abs().max()))
            keep["base_xy"].append(d.root_link_pos_w[:, :2].clone())
            qw = d.root_link_quat_w
            keep["pitch"].append(torch.asin(torch.clamp(2 * (qw[:, 0] * qw[:, 2] - qw[:, 3] * qw[:, 1]), -1, 1)))
            keep["yaw"].append(torch.atan2(2 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]), 1 - 2 * (qw[:, 2] ** 2 + qw[:, 3] ** 2)))
            keep["act_waist"].append(a[:, wcols].clone())
            # whole-body CoM (payload included: masses are the live per-env model values) relative to mid-foot,
            # along each env's heading
            mass = env.sim.model.body_mass[:, rig.body_gids]                          # (N, nb)
            com = (d.body_com_pose_w[..., :3] * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)
            mid = d.body_link_pos_w[:, rig.foot_ids, :2].mean(1)
            yw = keep["yaw"][-1]
            keep["com_x_rel"].append(((com[:, :2] - mid) * torch.stack([torch.cos(yw), torch.sin(yw)], -1)).sum(-1))
            keep["dq_ff_abs"].append(rig.dq_ff.abs().mean(0) if rig.dq_ff is not None else torch.zeros(17, device=dev))
            if video is not None:
                video.frame(k, t + STEP_DT, alive, c.payload_kg if attached else (c.payload_left_kg + c.payload_right_kg))
            keep["t"].append(t + STEP_DT)
            keep["alive"].append(alive.clone())
            keep["hand_b"].append(rig.hand_pos_b())
            keep["q_arm"].append(d.joint_pos[:, rig.arm_idx].clone())
            keep["qd_arm"].append(d.joint_vel[:, rig.arm_idx].clone())
            keep["tgt_arm"].append(tgt[:, rig.act_arm_idx].clone())
            keep["act_arm"].append(a[:, rig.act_arm_idx].clone())
            keep["tau_util"].append((d.actuator_force[:, rig.tau_arm_idx].abs() / rig.tau_lim))
            keep["base_h"].append(d.root_link_pos_w[:, 2].clone())
            keep["contact"].append((rig.contact.data.current_contact_time > 0).float().clone())
            keep["vel_xy"].append(d.root_link_lin_vel_b[:, :2].clone())
            keep["f_meas_w"].append(f_meas)
            keep["f_req_w"].append(torch.stack((fl.expand(N, 3), fr.expand(N, 3)), dim=1))
            keep["q_waist"].append(d.joint_pos[:, rig.waist_idx].clone())
            keep["tgt_waist"].append(tgt[:, [rig.act_names.index(rig.joint_names[i]) for i in rig.waist_idx]].clone())
            raw["q"].append(d.joint_pos[:n_raw].clone())
            raw["qd"].append(d.joint_vel[:n_raw].clone())
            raw["target"].append(tgt[:n_raw].clone())
            raw["action"].append(a[:n_raw].clone())
            raw["hand_b"].append(keep["hand_b"][-1][:n_raw])
            raw["f_meas_w"].append(f_meas[:n_raw])
            raw["base_pos"].append(d.root_link_pos_w[:n_raw].clone())
            raw["base_quat"].append(d.root_link_quat_w[:n_raw].clone())
    S = {k: (np.array(v) if k == "t" else torch.stack(v).cpu().numpy()) for k, v in keep.items()}   # (T, N, ...)
    R = {k: torch.stack(v).cpu().numpy() for k, v in raw.items()}
    R["joint_names"] = np.array(rig.joint_names)
    R["target_names"] = np.array(rig.act_names)
    R["alive"] = S["alive"][:, :n_raw]
    if attached:
        rig.set_payload(0.0, 0.0)
    rig.dq_ff = None
    rig.ref_targets = None
    rig.pin_legs = False
    rig.clear_ff_torque()
    if c.pin_base:
        z = torch.zeros(env.num_envs, 1, 3, device=dev)
        rig.robot.write_external_wrench_to_sim(z, z, body_ids=[pel_id])
    out = summarize(S, c, fell_t.cpu().numpy())
    if c.upper == "ref":
        out["ref_q_ik"] = rig.ref_q_ik.tolist()
        out["ref_ik_err_m"] = rig.ref_ik_err
    out["ff_delivery_err_max"] = ff_err_max
    out.update(summarize_task(S, c, fell_t.cpu().numpy()))
    if video is not None:
        video.close(_per_env_outcome(S, c, fell_t.cpu().numpy(), video.ids))
    if c.attach_t is not None:
        out.update(summarize_phases(S, c, fell_t.cpu().numpy()))
    return out, R


def summarize(S: dict, c: Cond, fell_t: np.ndarray) -> dict:
    t = S["t"]
    w = (t >= c.window_s[0]) & (t < c.window_s[1])
    alive = S["alive"][w]                                     # (Tw, N)
    N = alive.shape[1]
    fell_any = ~np.isnan(fell_t)
    out = {"cond": c.name, "tags": c.tags, "n_envs": int(N), "fall_rate": float(fell_any.mean()),
           "fall_rate_in_window": float((~alive[-1]).mean()) if alive.size else float("nan")}
    cmd = np.array([c.hand_left, c.hand_right])               # (2,3)
    hb = S["hand_b"][w]                                       # (Tw, N, 2, 3)
    err = np.linalg.norm(hb - cmd[None, None], axis=-1)       # (Tw, N, 2)
    m = alive[..., None].repeat(2, -1)
    ev = err[m]
    out["hand_err_mean"] = float(ev.mean()) if ev.size else float("nan")
    out["hand_err_p95"] = float(np.percentile(ev, 95)) if ev.size else float("nan")
    em = np.where(m, err, -np.inf).max(axis=(0, 2))           # per-env peak over window (pre-fall)
    out["hand_err_peak_mean"] = float(em[np.isfinite(em)].mean()) if np.isfinite(em).any() else float("nan")
    # error vs. the compliant target the reward uses: x_cmd + clamp((F_ext - F_cmd)/K, +-0.12)
    f_meas = S["f_meas_w"][w]                                 # world frame; pelvis ~ upright, yaw ~0
    f_cmd = f_meas if c.f_cmd_mode == "load" else np.zeros_like(f_meas)
    comp = np.clip((f_meas - f_cmd) / c.k_cmd, -0.12, 0.12)
    errc = np.linalg.norm(hb - (cmd[None, None] + comp), axis=-1)
    out["hand_err_vs_compliant_mean"] = float(errc[m].mean()) if ev.size else float("nan")
    out["hand_err_z_mean"] = float((hb[..., 2] - cmd[None, None, :, 2])[m].mean()) if ev.size else float("nan")
    # force delivery check (requested vs measured, world)
    # pre-fall samples only (a fallen env is reset and the field re-randomises its load)
    out["force_delivery_err_max"] = float(np.abs(S["f_meas_w"] - S["f_req_w"])[S["alive"]].max())
    out["applied_force_hand_mean"] = float(np.linalg.norm(f_meas, axis=-1)[m].mean()) if ev.size else float("nan")
    # base / gait
    out["base_h_mean"] = float(S["base_h"][w][alive].mean()) if alive.any() else float("nan")
    cont = S["contact"][w]                                    # (Tw, N, 2)
    sw = np.abs(np.diff(cont, axis=0)).sum(-1)               # (Tw-1, N)
    a2 = alive[1:] & alive[:-1]
    dur = a2.sum() * STEP_DT
    out["contact_switches_per_s"] = float(sw[a2].sum() / dur) if dur > 0 else float("nan")
    vxy = S["vel_xy"][w]
    out["vel_xy_err_mean"] = float(np.linalg.norm(vxy - np.array(c.twist[:2])[None, None], axis=-1)[alive].mean()) if alive.any() else float("nan")
    # torque utilisation
    tu = S["tau_util"][w]                                     # (Tw, N, 14)
    out["arm_sat_frac"] = float((tu.max(-1) >= 0.98)[alive].mean()) if alive.any() else float("nan")
    out["wrist_pitch_util_mean"] = float(tu[..., [5, 12]].mean(-1)[alive].mean()) if alive.any() else float("nan")
    out["arm_util_max_mean"] = float(tu.max(-1)[alive].mean()) if alive.any() else float("nan")
    # oscillation: spectrum of arm joint positions and actions over the window, survivors only
    surv = alive.all(0)
    out["n_survivors"] = int(surv.sum())
    for key in ("q_arm", "act_arm"):
        x = S[key][w][:, surv]                                # (Tw, Ns, 14)
        if x.shape[1] == 0 or x.shape[0] < 32:
            out[f"{key}_osc_rms"] = float("nan"); out[f"{key}_peak_hz"] = float("nan"); continue
        x = x - x.mean(0, keepdims=True)
        X = np.fft.rfft(x * np.hanning(x.shape[0])[:, None, None], axis=0)
        fr = np.fft.rfftfreq(x.shape[0], STEP_DT)
        P = (np.abs(X) ** 2).sum(-1).mean(-1)                 # summed over joints, mean over envs
        band = fr >= 0.5
        out[f"{key}_peak_hz"] = float(fr[band][np.argmax(P[band])])
        # RMS of the >0.5 Hz content (rad for q, action units for act)
        Xb = X.copy(); Xb[~band] = 0
        xb = np.fft.irfft(Xb, n=x.shape[0], axis=0)
        out[f"{key}_osc_rms"] = float(np.sqrt((xb ** 2).mean()))
        out[f"{key}_spectrum"] = {"hz": fr.tolist(), "power": P.tolist()}
    # H2 decomposition inputs saved separately (FK done offline)
    out["_decomp_inputs"] = {"q_arm": S["q_arm"][w][::5, :32], "tgt_arm": S["tgt_arm"][w][::5, :32],
                             "q_waist": S["q_waist"][w][::5, :32], "tgt_waist": S["tgt_waist"][w][::5, :32],
                             "hand_b": S["hand_b"][w][::5, :32], "alive": alive[::5, :32]}
    out["hold_offset_arm_rad"] = (S["tgt_arm"][w] - S["q_arm"][w])[alive].mean(0).tolist() if alive.any() else None
    return out


def _per_env_outcome(S, c, fell_t, ids, tol_cm=2.0, frac_req=0.95):
    t = S["t"]; w = (t >= c.window_s[0]) & (t < c.window_s[1])
    cmd = np.array([c.hand_left, c.hand_right])
    en = np.linalg.norm(S["hand_b"][w] - cmd[None, None], axis=-1).max(-1)
    out = {}
    for i in ids:
        if not np.isnan(fell_t[i]):
            out[i] = f"FELL{fell_t[i]:.1f}s"
        else:
            fr = float((en[:, i] <= tol_cm / 100).mean())
            out[i] = ("SUCCESS" if fr >= frac_req else "MISS") + f"_{int(100 * fr)}pct-within2cm_mean{100 * en[:, i].mean():.0f}cm"
    return out


def summarize_task(S: dict, c: Cond, fell_t: np.ndarray, tol_cm: float = 2.0, frac_req: float = 0.95) -> dict:
    """Task-level scoring over the settled window c.window_s. A trial succeeds only if the robot is upright for
    the whole trial, its achieved speed is within tolerance (walking: within 20 % of the command; standing:
    |v| < 0.06 m/s), and BOTH palms are simultaneously within tol_cm of their commands for >= frac_req of the
    window. Success fraction is over all trials. Also: per-hand signed errors (pelvis frame), palm error by
    gait phase."""
    t = S["t"]; alive = S["alive"]; N = alive.shape[1]
    w = (t >= c.window_s[0]) & (t < c.window_s[1])
    cmd = np.array([c.hand_left, c.hand_right])
    e = S["hand_b"][w] - cmd[None, None]                                   # (Tw, N, 2, 3) signed
    en = np.linalg.norm(e, axis=-1)                                        # (Tw, N, 2)
    upright = np.isnan(fell_t)
    within = (en.max(-1) <= tol_cm / 100.0)                                # both palms at once
    frac_within = within.mean(0)                                           # (N,)
    xy = S["base_xy"]; t1 = np.searchsorted(t, 1.0)
    yaw0 = S["yaw"][t1]; hd = np.stack([np.cos(yaw0), np.sin(yaw0)], -1)
    v = ((xy[-1] - xy[t1]) * hd).sum(-1) / (t[-1] - t[t1])                 # (N,) per-trial speed (upright trials)
    vx = c.twist[0]
    speed_ok = (np.abs(v - vx) <= 0.2 * vx) if vx > 0 else (np.abs(v) < 0.06)
    succ = upright & speed_ok & (frac_within >= frac_req)
    out = {"success_rate": float(succ.mean()), "upright_rate": float(upright.mean()),
           "speed_ok_rate_upright": float(speed_ok[upright].mean()) if upright.any() else float("nan"),
           "within2cm_ge95_rate_upright": float((frac_within[upright] >= frac_req).mean()) if upright.any() else float("nan"),
           "frac_time_within2cm_upright": float(frac_within[upright].mean()) if upright.any() else float("nan"),
           "achieved_v_upright": float(v[upright].mean()) if upright.any() else float("nan")}
    m = alive[w]
    for i, h in enumerate(("L", "R")):
        if m.any():
            out[f"err_{h}_cm"] = float(100 * en[..., i][m].mean())
            out[f"err_{h}_xyz_cm"] = (100 * e[:, :, i][m].mean(0)).round(2).tolist()
    # gait phase (contact: [left, right]) -> worst-palm error
    cont = S["contact"][w] > 0.5
    ph = {"double": cont[..., 0] & cont[..., 1], "left_stance": cont[..., 0] & ~cont[..., 1],
          "right_stance": ~cont[..., 0] & cont[..., 1], "flight": ~cont[..., 0] & ~cont[..., 1]}
    for k, mk in ph.items():
        mm = mk & m
        out[f"phase_frac_{k}"] = float(mm.sum() / max(m.sum(), 1))
        out[f"phase_err_{k}_cm"] = float(100 * en.max(-1)[mm].mean()) if mm.any() else float("nan")
    out["pitch_hold_deg_mean"] = float(np.degrees(S["pitch"][w][m].mean())) if m.any() else float("nan")
    out["pitch_hold_deg_std"] = float(np.degrees(S["pitch"][w][m].std())) if m.any() else float("nan")
    return out


def summarize_phases(S: dict, c: Cond, fell_t: np.ndarray) -> dict:
    """Onset / hold / release metrics for mid-episode payload trials. Fallen trials stay in every rate's
    denominator; hand/torque metrics use pre-fall samples and are reported with the survival rate."""
    t = S["t"]; alive = S["alive"]; N = alive.shape[1]
    ta, tr, te = c.attach_t, c.release_t, c.duration_s
    cmd = np.array([c.hand_left, c.hand_right])
    hb = S["hand_b"]                                            # (T, N, 2, 3)
    W = lambda a, b: (t >= a) & (t < b)
    def env_mean(x, w):                                         # mean over window per env, alive-through-window envs
        ok = alive[w].all(0)
        return x[w].mean(0), ok
    out = {}
    fell = ~np.isnan(fell_t)
    out["fall_rate_all"] = float(fell.mean())
    out["fall_before_attach"] = float((fell_t < ta).mean())
    out["fall_during_hold"] = float(((fell_t >= ta) & (fell_t < tr)).mean())
    out["fall_after_release"] = float((fell_t >= tr).mean())
    pre, ok_pre = env_mean(hb, W(ta - 1.0, ta))
    hold, ok_hold = env_mean(hb, W(tr - 5.0, tr))
    post, ok_post = env_mean(hb, W(te - 2.0, te))
    ok = ok_pre & ok_hold
    out["survive_hold"] = float(ok_hold.mean())
    sag = hold - pre                                            # (N, 2, 3), load-induced within the trial
    out["sag_norm_cm"] = float(100 * np.linalg.norm(sag[ok], axis=-1).mean()) if ok.any() else float("nan")
    out["sag_z_cm"] = float(100 * sag[ok][..., 2].mean()) if ok.any() else float("nan")
    eh = np.linalg.norm(hb[W(tr - 5.0, tr)] - cmd[None, None], axis=-1)   # (Tw, N, 2)
    m = alive[W(tr - 5.0, tr)][..., None].repeat(2, -1)
    out["hold_hand_err_cm"] = float(100 * eh[m].mean()) if m.any() else float("nan")
    epre = np.linalg.norm(hb[W(ta - 1.0, ta)] - cmd[None, None], axis=-1)
    mp = alive[W(ta - 1.0, ta)][..., None].repeat(2, -1)
    out["pre_hand_err_cm"] = float(100 * epre[mp].mean()) if mp.any() else float("nan")
    def peak(t0, ref, okm):
        w = W(t0, t0 + 1.0); okw = okm & alive[w].all(0)
        if not okw.any():
            return float("nan")
        e = np.linalg.norm(hb[w] - ref[None], axis=-1).mean(-1)            # (Tw, N)
        return float(100 * e.max(0)[okw].mean())
    out["onset_peak_cm"] = peak(ta, pre, ok_pre)
    out["release_peak_cm"] = peak(tr, hold, ok_hold)
    # settling band: max(1 cm, 3x the env's own pre-attach hand jitter); error smoothed over 0.2 s
    jit = np.linalg.norm(hb[W(ta - 1.0, ta)] - pre[None], axis=-1).mean(-1).std(0)   # (N,)
    band = np.maximum(0.01, 3 * jit)
    out["settle_band_cm_median"] = float(100 * np.median(band[ok_pre])) if ok_pre.any() else float("nan")
    def settle(t0, t1, ref, okm):
        w = W(t0, t1); tw = t[w]; okw = okm & alive[w].all(0)
        if not okw.any():
            out_first.append(float("nan"))
            return float("nan"), float("nan")
        e = np.linalg.norm(hb[w] - ref[None], axis=-1).mean(-1)            # (Tw, N)
        k = 10
        e = np.stack([np.convolve(e[:, i], np.ones(k) / k, mode="same") for i in range(e.shape[1])], 1)
        outside = e > band[None]
        first_in = np.where((~outside).any(0), tw[np.argmax(~outside, 0)] - t0, np.nan)
        out_first.append(float(np.nanmedian(first_in[okw])) if np.isfinite(first_in[okw]).any() else float("nan"))
        last = np.where(outside.any(0), tw[np.minimum(outside.shape[0] - 1, outside.shape[0] - 1 - np.argmax(outside[::-1], 0))], t0)
        settled = last < t1 - 0.5
        st = (last - t0)[okw & settled]
        return (float(np.median(st)) if st.size else float("nan")), float((settled & okw).sum() / okw.sum())
    out_first = []
    out["settle_onset_s"], out["settled_onset_frac"] = settle(ta, tr, hold, ok_pre & ok_hold)
    out["settle_release_s"], out["settled_release_frac"] = settle(tr, te, post, ok_hold & ok_post)
    out["first_in_band_onset_s"], out["first_in_band_release_s"] = out_first
    # persistent fluctuation: std of the (both-hand mean) hand position about its own mean, pre vs hold
    def jitter(a, b, okm):
        w = W(a, b); okw = okm & alive[w].all(0)
        if not okw.any():
            return float("nan")
        x = hb[w][:, okw].mean(2)                                          # (Tw, n, 3)
        return float(100 * np.linalg.norm(x - x.mean(0, keepdims=True), axis=-1).mean())
    out["pre_jitter_cm"] = jitter(ta - 2.0, ta, ok_pre)
    out["hold_jitter_cm"] = jitter(tr - 5.0, tr, ok_hold)
    # oscillation near the shoulder mode: 1.0-2.5 Hz band RMS of shoulder pitch + elbow (both arms), hold window
    w = W(tr - 5.0, tr); okw = alive[w].all(0)
    if okw.any():
        x = S["q_arm"][w][:, okw][..., [0, 3, 7, 10]]
        x = x - x.mean(0, keepdims=True)
        X = np.fft.rfft(x * np.hanning(x.shape[0])[:, None, None], axis=0); f = np.fft.rfftfreq(x.shape[0], STEP_DT)
        X[~((f >= 1.0) & (f <= 2.5))] = 0
        out["band_rms_rad"] = float(np.sqrt((np.fft.irfft(X, n=x.shape[0], axis=0) ** 2).mean()))
        tu = S["tau_util"][w][:, okw]
        out["wrist_pitch_util_hold"] = float(tu[..., [5, 12]].mean())
        out["wrist_pitch_at_limit_hold"] = float((tu[..., [5, 12]] >= 0.98).mean())
        out["arm_at_limit_hold"] = float((tu.max(-1) >= 0.98).mean())
        aa = np.abs(S["act_arm"][w][:, okw])
        out["act_bound_shoulder_elbow_wristpitch"] = float((aa[..., [0, 3, 5, 7, 10, 12]] >= 1.0).mean())
        out["act_bound_waist_pitch"] = float((np.abs(S["act_waist"][w][:, okw][..., 2]) >= 1.0).mean())
        out["dq_ff_mean_abs_rad"] = S["dq_ff_abs"][w].mean(0).round(4).tolist()
    # stepping during hold (standing trials are the H1 measure)
    cont = S["contact"][w]; sw = np.abs(np.diff(cont, axis=0)).sum(-1); a2 = alive[w][1:] & alive[w][:-1]
    out["contact_switches_per_s_hold"] = float(sw[a2].sum() / (a2.sum() * STEP_DT)) if a2.any() else float("nan")
    # achieved speed over the whole trial (from 1 s), fallen trials keep the distance reached before the fall
    xy = S["base_xy"]; t1 = np.searchsorted(t, 1.0)
    last_idx = np.where(alive.all(0), len(t) - 1, np.argmax(~alive, 0) - 1)
    last_idx = np.maximum(last_idx, t1)
    yaw0 = S["yaw"][t1]                                       # each env's heading at t = 1 s
    heading = np.stack([np.cos(yaw0), np.sin(yaw0)], -1)      # (N, 2)
    dist = ((xy[last_idx, np.arange(N)] - xy[t1]) * heading).sum(-1)
    out["achieved_vx_mps"] = float(dist.mean() / (t[-1] - t[t1]))
    out["achieved_vx_ratio"] = float(out["achieved_vx_mps"] / c.twist[0]) if c.twist[0] > 0 else float("nan")
    # torso (pelvis) pitch excursion within 1 s of attach / release
    p = S["pitch"]
    def exc(t0, okm):
        w0 = W(t0 - 0.5, t0); w1 = W(t0, t0 + 1.0); okw = okm & alive[w1].all(0)
        if not okw.any():
            return float("nan")
        return float(np.degrees(np.abs(p[w1] - p[w0].mean(0, keepdims=True)).max(0)[okw].mean()))
    out["pitch_exc_onset_deg"] = exc(ta, ok_pre)
    fl = fell & (fell_t >= ta)
    out["falls_within_1s_of_attach"] = float(((fell_t >= ta) & (fell_t < ta + 1.0)).mean())
    out["falls_1s_to_release"] = float(((fell_t >= ta + 1.0) & (fell_t < tr)).mean())
    if fl.any():
        li = np.clip(np.searchsorted(t, fell_t[fl]) - 2, 0, len(t) - 1)
        pitch_at = p[li, np.where(fl)[0]]
        out["falls_forward_frac"] = float((pitch_at > 0).mean())
        out["median_fall_time_after_attach_s"] = float(np.median(fell_t[fl] - ta))
    wpre, whold = W(ta - 1.0, ta), W(tr - 5.0, tr)
    okh = ok_pre & ok_hold
    cx = S["com_x_rel"]
    out["com_x_pre_cm"] = float(100 * cx[wpre][:, ok_pre].mean()) if ok_pre.any() else float("nan")
    w1 = W(ta + 0.5, ta + 1.0); ok1 = alive[w1].all(0)
    out["com_x_0.5_1s_cm"] = float(100 * cx[w1][:, ok1].mean()) if ok1.any() else float("nan")
    out["com_x_hold_cm"] = float(100 * cx[whold][:, okh].mean()) if okh.any() else float("nan")
    if fl.any():
        li2 = np.clip(np.searchsorted(t, fell_t[fl]) - 10, 0, len(t) - 1)   # 0.2 s before the fall
        out["com_x_0.2s_before_fall_cm"] = float(100 * cx[li2, np.where(fl)[0]].mean())
    out["hold_lean_deg"] = float(np.degrees((p[whold].mean(0) - p[wpre].mean(0))[okh].mean())) if okh.any() else float("nan")
    out["pitch_exc_release_deg"] = exc(tr, ok_hold)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--group", required=True, choices=list(groups()))
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--only", default="", help="comma list of condition names")
    ap.add_argument("--ckpt-list", default="", help="json file [[global_iter, path], ...] (H9): loop checkpoints")
    ap.add_argument("--video-conds", default="", help="comma list of condition names to film")
    ap.add_argument("--video-envs", default="0,1,2,3", help="env indices to film in those conditions")
    ap.add_argument("--video-tag", default="", help="label for video files / HUD")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vconds = [x for x in a.video_conds.split(",") if x]
    env, venv, runner = build(a.ckpt, a.num_envs, a.seed, video=bool(vconds))
    rig = Rig(env)
    conds = [c for c in groups()[a.group] if not a.only or c.name in a.only.split(",")]
    ckpts = json.load(open(a.ckpt_list)) if a.ckpt_list else [[None, a.ckpt]]
    results = []
    for it, ck in ckpts:
        policy = load_policy(runner, ck)
        for c in conds:
            tc = time.time()
            vid = None
            if c.name in vconds:
                vid = VideoRecorderMulti(env, rig, c, [int(i) for i in a.video_envs.split(",")], out / "videos",
                                         a.video_tag or Path(ck).parent.name)
            summ, raw = run_condition(env, venv, policy, rig, c, a.seed, video=vid)
            dec = summ.pop("_decomp_inputs")
            sfx = "" if it is None else f"_it{it}"
            if it is None:
                np.savez_compressed(out / f"{a.group}_{c.name}_raw3.npz", **raw)
                np.savez_compressed(out / f"{a.group}_{c.name}_decomp.npz", **dec)
            summ["cond_cfg"] = asdict(c)
            summ["ckpt"] = ck
            summ["global_iter"] = it
            summ["wall_s"] = time.time() - tc
            results.append(summ)
            partial = {"meta": {"ckpt": str(a.ckpt), "group": a.group, "partial": True}, "results": results}
            json.dump(partial, open(out / f"{a.group}.partial.json", "w"), default=float)
            print(json.dumps({k: v for k, v in summ.items()
                              if not k.endswith("_spectrum") and k not in ("cond_cfg", "hold_offset_arm_rad")}), flush=True)
    meta = {"ckpt": str(a.ckpt), "group": a.group, "num_envs": a.num_envs, "seed": a.seed,
            "git": os.popen(f"git -C {_REPO} rev-parse --short HEAD").read().strip(),
            "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")},
            "wall_s": time.time() - t0}
    json.dump({"meta": meta, "results": results}, open(out / f"{a.group}.json", "w"), indent=1, default=float)
    (out / f"{a.group}.partial.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
