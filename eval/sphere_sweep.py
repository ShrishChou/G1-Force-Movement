#!/usr/bin/env python
"""Full-sphere force-capacity map: slow force ramp per (force direction, walking direction) (EXPERIMENT_LOG §8.7).

Every env gets one force direction (both hands the same vector, heading frame, force ON the hand) from a near-uniform
sphere grid (rings every --el-step deg, ~--el-step spacing in azimuth on each ring, both poles), and one walking
condition: stand, or walk at --cmd-speed along one of --cmd-dirs (heading frame, 0 fwd, 90 left). The force is zero
until t = 3 s, then ramps linearly at --rate N/s per hand up to --fmax and holds there to the end. The force at
which each failure first happens is the capacity in that direction ("ramp to failure"), one env per cell, so the
grid can be dense. The hand targets are the fixed milestone carry targets.

Failures, each recorded as the per-hand force magnitude when it first happens (fmax + 1 if never):
  fall    the episode terminates (fell over)
  abs2/5  max over the two hands of the palm position error (pelvis frame, EMA tau 0.5 s) > 2 / 5 cm
  sep1/2  change of the distance between the palms (EMA) > 1 / 2 cm   (bar / box: squeeze or stretch)
  rel2    error of the left-minus-right palm vector, pelvis frame (EMA) > 2 cm   (bar tilt + stretch)
  com5    error of the palm midpoint (common mode, EMA) > 5 cm   (where both hands go together)
  stall   walking only: along-command speed (EMA tau 1 s) < 50 % of the command
Snapshots at the moment the force crosses each of --snap N (only while upright): abs / common / relative /
separation error (cm), along-command speed, pelvis pitch / roll.

Usage: python eval/sphere_sweep.py --ckpt <model.pt> --out <dir> [--trials 2] [--el-step 15] [--rate 2.0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--obs", type=int, default=1)
ap.add_argument("--ff", type=int, default=1)
ap.add_argument("--trials", type=int, default=2)
ap.add_argument("--el-step", type=float, default=15.0)
ap.add_argument("--rate", type=float, default=2.0, help="N/s per hand")
ap.add_argument("--fmax", type=float, default=90.0)
ap.add_argument("--cmd-dirs", default="0;45;90;135;180;225;270;315")
ap.add_argument("--stand", type=int, default=1, help="also the standing condition")
ap.add_argument("--cmd-speed", type=float, default=0.3)
ap.add_argument("--snap", default="0;10;20;30;40;50")
ap.add_argument("--seed", type=int, default=4321)
A = ap.parse_args()

os.environ["CARRY_UNCAPPED"] = "1"
os.environ["CARRY_PALM_WRENCH"] = "1"
os.environ["CARRY_PALM_WRENCH_SCHEDULE"] = "0"
os.environ["CARRY_PALM_WRENCH_FF"] = str(A.ff)
os.environ["CARRY_PALM_WRENCH_OBS"] = str(A.obs)
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "eval"))
import baseline_eval as be  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DT = be.STEP_DT
T_ON = 3.0
HAND_L, HAND_R = (0.275, 0.15, 0.20), (0.275, -0.15, 0.20)
SEP0 = HAND_L[1] - HAND_R[1]


def sphere_dirs(step):
    out = [(0.0, -90.0), (0.0, 90.0)]
    for el in np.arange(-90 + step, 90 - 1e-6, step):
        n = max(1, int(round(360.0 / step * np.cos(np.radians(el)))))
        out += [(float(az), float(el)) for az in np.arange(n) * 360.0 / n]
    return out


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def main():
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = sphere_dirs(A.el_step)
    walks = ([None] if A.stand else []) + [float(c) for c in A.cmd_dirs.replace(",", ";").split(";") if c != ""]
    C = [(az, el, w) for w in walks for az, el in dirs]
    N = len(C)
    snaps = [float(s) for s in A.snap.split(";")]
    t_end = T_ON + A.fmax / A.rate + 3.0
    T = int(round(t_end / DT))
    t0 = time.time()
    env, venv, runner = be.build(A.ckpt, N, A.seed)
    env.cfg.episode_length_s = 10 * t_end                      # no time-out inside the ramp
    rig = be.Rig(env)
    policy = be.load_policy(runner, A.ckpt)
    act = env.action_manager.get_term("joint_pos")
    assert hasattr(act, "set_force_h"), "palm-wrench action not active"
    dev = env.device
    U = torch.tensor(np.array([unit(az, el) for az, el, _ in C]), device=dev, dtype=torch.float32)
    stand = torch.tensor([w is None for *_, w in C], device=dev)
    CMDU = torch.tensor([[0.0, 0.0] if w is None else [np.cos(np.radians(w)), np.sin(np.radians(w))] for *_, w in C],
                        device=dev, dtype=torch.float32)
    CMD = CMDU * A.cmd_speed
    cond = be.Cond(name="sphere", twist=(A.cmd_speed, 0.0, 0.0), standing_flag=False,
                   hand_left=HAND_L, hand_right=HAND_R, load_onset_s=1e9)
    cmd = torch.tensor([HAND_L, HAND_R], device=dev)
    BIG = A.fmax + 1.0
    keys = ("fall", "abs2", "abs5", "sep1", "sep2", "rel2", "com5", "stall")
    skeys = ("abs", "com", "rel", "sep", "v", "pitch", "roll")
    res = {k: [] for k in keys}
    snap_res = {k: [] for k in skeys}
    snap_up = []
    torch.manual_seed(A.seed)
    for tr in range(A.trials):
        with torch.inference_mode():            # buffers were created under inference mode in trial 0
            venv.reset()
            rig.pin(cond, 0.0)
            obs = venv.get_observations()
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        first = {k: torch.full((N,), BIG, device=dev) for k in keys}
        ema = {k: torch.zeros(N, device=dev) for k in ("abs", "com", "rel", "sep")}
        v_ema = torch.full((N,), A.cmd_speed, device=dev)
        S = {k: torch.full((N, len(snaps)), float("nan"), device=dev) for k in skeys}
        S_up = torch.zeros(N, len(snaps), dtype=torch.bool, device=dev)
        pre = {k: torch.zeros(N, device=dev) for k in skeys}
        npre = 0
        a_e, a_v = DT / 0.5, DT / 1.0
        with torch.inference_mode():
            for k in range(T):
                t = k * DT
                rig.pin(cond, t)
                rig.twist.vel_command_b[:, :2] = CMD
                rig.twist.is_standing_env[:] = stand
                fmag = min(max(t + DT - T_ON, 0.0) * A.rate, A.fmax)
                act.set_force_h((U * fmag).unsqueeze(1).expand(N, 2, 3).contiguous())
                obs, _, dones, _ = venv.step(policy(obs))
                done = dones.bool()
                first["fall"][done & alive] = torch.minimum(first["fall"][done & alive],
                                                            torch.tensor(fmag, device=dev))
                alive = alive & ~done
                hb = rig.hand_pos_b()                                       # (N, 2, 3)
                e = hb - cmd
                d = hb[:, 0] - hb[:, 1]
                inst = {"abs": torch.linalg.norm(e, dim=-1).max(-1).values,
                        "com": torch.linalg.norm(e.mean(1), dim=-1),
                        "rel": torch.linalg.norm(d - (cmd[0] - cmd[1]), dim=-1),
                        "sep": (torch.linalg.norm(d, dim=-1) - SEP0).abs()}
                for kk in ema:
                    ema[kk] = ema[kk] + a_e * (inst[kk] - ema[kk])
                rd = rig.robot.data
                w, x, y, z = rd.root_link_quat_w.unbind(-1)
                yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                cy, sy = torch.cos(yaw), torch.sin(yaw)
                vw = rd.root_link_lin_vel_w[:, :2]
                vh = torch.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], -1)
                vpar = (vh * CMDU).sum(-1)
                v_ema = v_ema + a_v * (vpar - v_ema)
                pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1, 1))
                roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                if t + DT <= T_ON:                                          # ignore the settling transient
                    if t + DT >= 1.5:
                        cur = {"abs": ema["abs"], "com": ema["com"], "rel": ema["rel"], "sep": ema["sep"],
                               "v": v_ema, "pitch": pitch, "roll": roll}
                        for kk in skeys:
                            pre[kk] += cur[kk]
                        npre += 1
                    continue
                F = torch.tensor(fmag, device=dev)
                for kk, (src, thr) in {"abs2": ("abs", 0.02), "abs5": ("abs", 0.05), "sep1": ("sep", 0.01),
                                        "sep2": ("sep", 0.02), "rel2": ("rel", 0.02), "com5": ("com", 0.05)}.items():
                    hit = alive & (ema[src] > thr) & (first[kk] >= BIG)
                    first[kk][hit] = F
                if t + DT >= T_ON + 2.0:                                    # speed EMA has seen the load
                    hit = alive & ~stand & (v_ema < 0.5 * A.cmd_speed) & (first["stall"] >= BIG)
                    first["stall"][hit] = F
                for j, s in enumerate(snaps):
                    if s > 0 and fmag - A.rate * DT < s <= fmag:
                        cur = {"abs": ema["abs"], "com": ema["com"], "rel": ema["rel"], "sep": ema["sep"],
                               "v": v_ema, "pitch": pitch, "roll": roll}
                        for kk in skeys:
                            S[kk][:, j] = torch.where(alive, cur[kk], torch.nan)
                        S_up[:, j] = alive
        for kk in skeys:                                                     # snapshot 0 N = pre-load average
            if snaps[0] == 0:
                S[kk][:, 0] = pre[kk] / max(npre, 1)
        S_up[:, 0] = True if snaps[0] == 0 else S_up[:, 0]
        for kk in keys:
            # a failure after the fall does not exist; a fall also counts as every other failure
            res[kk].append(torch.minimum(first[kk], first["fall"]).cpu().numpy().tolist())
        for kk in skeys:
            snap_res[kk].append(S[kk].cpu().numpy().tolist())
        snap_up.append(S_up.cpu().numpy().tolist())
        print(f"trial {tr}: fell {float((first['fall'] < BIG).float().mean()):.2f}, "
              f"median fall force {float(first['fall'].median()):.0f} N, t {time.time() - t0:.0f}s", flush=True)
    meta = {"ckpt": A.ckpt, "N": N, "trials": A.trials, "rate": A.rate, "fmax": A.fmax, "t_on": T_ON,
            "snaps": snaps, "cmd_speed": A.cmd_speed, "hand_l": HAND_L, "hand_r": HAND_R, "big": BIG,
            "wall_s": time.time() - t0, "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")}}
    cells = {"az": [c[0] for c in C], "el": [c[1] for c in C], "walk": [(-1.0 if c[2] is None else c[2]) for c in C]}
    json.dump({"meta": meta, "cells": cells, "first": res, "snap": snap_res, "snap_up": snap_up},
              open(out / "sphere.json", "w"))
    print(f"wrote {out / 'sphere.json'}: {N} cells x {A.trials} trials, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
