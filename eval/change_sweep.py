"""Changing loads while walking (EXPERIMENT_LOG §12, evaluation D): how fast does the walker restore its hands and its
walking after the load on its palms changes? Prescribed palm force (heading frame, both hands), walking 0.3 m/s from
t = 3 s (forward or left), load on from t = 1 s (ramped over 2 s), the change at T_EV = 8 s, end 16 s.

Scenarios (force per hand; down = a carried weight; "resist" = pushes the hands back against the walking direction):
  pickup        0 -> 15 N down (step)            release      15 N down -> 0
  increase      10 -> 20 N down                  asym         30 N down shared 50/50 -> 70/30
  reversal      10 N resist -> 10 N pull         friction     5 -> 15 N resist
  obstruction   5 N resist, 1 s spike to 40 N    osc05/osc1/osc2  15 N down + 10 N sin(2 pi f t), f = 0.5 / 1 / 2 Hz
  comshift      30 N down, left share 50 +- 20 % at 0.5 Hz      cmdturn  15 N down, command forward -> left (90 deg)
Recovery time: the first time after the change from which, for 1 s, the worst palm error is below max(2.5 cm,
1.5 x its pre-change median) and the speed along the (current) command is at least 70 % of its pre-change value.
Falls after the change and unrecovered episodes are counted separately.

    python eval/change_sweep.py --ckpt <model.pt> --out eval_out/change/<walker>/seed0 [--trials 4]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--trials", type=int, default=4)
ap.add_argument("--seed", type=int, default=4321)
ap.add_argument("--speed", type=float, default=0.3)
ap.add_argument("--scenarios", default="", help="override, ; separated, e.g. asym:20;asymc:20;asymfix:20 (total N)")
A = ap.parse_args()
os.environ.update({"CARRY_UNCAPPED": "1", "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_SCHEDULE": "0",
                   "CARRY_PALM_WRENCH_FF": os.environ.get("CARRY_PALM_WRENCH_FF", "1"), "CARRY_PALM_WRENCH_OBS": "1"})
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "eval"))
import baseline_eval as be  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DT = be.STEP_DT
T_LOAD, T_WALK, T_EV, T_END = 1.0, 3.0, 8.0, 16.0
HAND_L, HAND_R = (0.275, 0.15, 0.20), (0.275, -0.15, 0.20)
SCEN = ("pickup", "release", "increase", "asym", "reversal", "friction", "obstruction", "osc05", "osc1", "osc2",
        "comshift", "cmdturn")
DIRS = (0.0, 90.0)


def force(name: str, t: float, ramp: float) -> tuple:
    """(left, right) force ON each hand, heading frame, at time t (ramp: 0 -> 1 over the initial load phase)."""
    ev = t >= T_EV
    dn = lambda f: (0.0, 0.0, -f)                                         # noqa: E731
    rs = lambda f: (-f, 0.0, 0.0)                                         # noqa: E731
    if name == "pickup":
        f = dn(15.0 if ev else 0.0); return f, f
    if name == "release":
        f = dn(0.0 if ev else 15.0 * ramp); return f, f
    if name == "increase":
        f = dn(20.0 if ev else 10.0 * ramp); return f, f
    if name == "asym":
        tot = 60.0 * ramp
        sh = 0.7 if ev else 0.5
        return dn(tot * sh), dn(tot * (1 - sh))
    if name == "reversal":
        f = rs(-10.0 if ev else 10.0 * ramp); return f, f
    if name == "friction":
        f = rs(15.0 if ev else 5.0 * ramp); return f, f
    if name == "obstruction":
        f = rs(40.0 if (ev and t < T_EV + 1.0) else 5.0 * ramp); return f, f
    if name.startswith("osc"):
        fr = {"osc05": 0.5, "osc1": 1.0, "osc2": 2.0}[name]
        f = dn(15.0 * ramp + (10.0 * math.sin(2 * math.pi * fr * (t - T_EV)) if ev else 0.0)); return f, f
    if name == "comshift":
        tot = 60.0 * ramp
        sh = 0.5 + (0.2 * math.sin(2 * math.pi * 0.5 * (t - T_EV)) if ev else 0.0)
        return dn(tot * sh), dn(tot * (1 - sh))
    if name == "cmdturn":
        f = dn(15.0 * ramp); return f, f
    if ":" in name:                                   # magnitude sweep: asym (50/50 -> 70/30 at T_EV), asymc (50/50
        kind, tot = name.split(":")                    # throughout), asymfix (70/30 throughout); tot = total N
        tot = float(tot) * ramp
        sh = {"asym": 0.7 if ev else 0.5, "asymc": 0.5, "asymfix": 0.7}[kind]
        return dn(tot * sh), dn(tot * (1 - sh))
    raise ValueError(name)


def main():
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    scen = tuple(A.scenarios.replace(",", ";").split(";")) if A.scenarios else SCEN
    C = [(s, d, tr) for s in scen for d in DIRS for tr in range(A.trials)]
    N = len(C)
    t0 = time.time()
    env, venv, runner = be.build(A.ckpt, N, A.seed, video=False)
    rig = be.Rig(env)
    policy = be.load_policy(runner, A.ckpt)
    act = env.action_manager.get_term("joint_pos")
    dev = env.device
    cond = be.Cond(name="change", twist=(0.0, 0.0, 0.0), standing_flag=True, hand_left=HAND_L, hand_right=HAND_R,
                   load_onset_s=1e9)
    dir0 = torch.tensor([math.radians(c[1]) for c in C], device=dev)
    turn = torch.tensor([c[0] == "cmdturn" for c in C], device=dev)
    torch.manual_seed(A.seed)
    venv.reset()
    rig.pin(cond, 0.0)
    obs = venv.get_observations()
    T = int(round(T_END / DT))
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell_t = torch.full((N,), float("nan"), device=dev)
    cmdh = torch.tensor([HAND_L, HAND_R], device=dev)
    E, V, TL = [], [], []
    with torch.inference_mode():
        for k in range(T):
            t = k * DT
            rig.pin(cond, t)
            walking = t >= T_WALK
            ang = dir0 + torch.where(turn & (t >= T_EV), torch.full_like(dir0, math.pi / 2), torch.zeros_like(dir0))
            u = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
            rig.twist.vel_command_b[:, :2] = u * (A.speed if walking else 0.0)
            rig.twist.vel_command_b[:, 2] = 0.0
            rig.twist.is_standing_env[:] = not walking
            ramp = min(max((t - T_LOAD) / 2.0, 0.0), 1.0)
            F = torch.tensor([force(c[0], t + DT / 2, ramp) for c in C], device=dev, dtype=torch.float32)
            act.set_force_h(F)
            obs, _, dones, _ = venv.step(policy(obs))
            done = dones.bool()
            fell_t[done & alive] = t + DT
            alive = alive & ~done
            d = rig.robot.data
            qw = d.root_link_quat_w
            w, x, y, z = qw.unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            vw = d.root_link_lin_vel_w[:, :2]
            vh = torch.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], -1)
            V.append((vh * u).sum(-1).clone())                                  # speed along the current command
            E.append(torch.linalg.norm(rig.hand_pos_b() - cmdh, dim=-1).amax(-1).clone())
            TL.append(t + DT)
    Ea, Va, t = torch.stack(E).cpu().numpy(), torch.stack(V).cpu().numpy(), np.array(TL)
    fell = fell_t.cpu().numpy()
    pre = (t >= T_EV - 2.0) & (t < T_EV)
    post = t >= T_EV
    hold = int(round(1.0 / DT))
    per = {"scenario": [c[0] for c in C], "dir": [c[1] for c in C], "trial": [c[2] for c in C],
           "fell": [], "fell_after_event": [], "recovered": [], "recovery_s": [], "peak_err_cm": [], "pre_err_cm": [],
           "pre_speed": [], "post_speed": [], "min_speed_ratio": [], "walking_after": []}
    for i in range(N):
        fe = not math.isnan(fell[i])
        per["fell"].append(bool(fe))
        per["fell_after_event"].append(bool(fe and fell[i] >= T_EV))
        e_pre = float(np.median(Ea[pre, i])) if pre.any() else 0.0
        v_pre = float(np.mean(Va[pre, i])) if pre.any() else 0.0
        tol_e = max(0.025, 1.5 * e_pre)
        ok = (Ea[:, i] <= tol_e) & (Va[:, i] >= 0.7 * max(v_pre, 0.05))
        alive_mask = np.ones_like(ok) if not fe else (t < fell[i])
        ok = ok & alive_mask
        idx = np.where(post)[0]
        rec = None
        for j in idx:
            if j + hold <= len(t) and ok[j:j + hold].all():
                rec = float(t[j] - T_EV)
                break
        per["recovered"].append(rec is not None)
        per["recovery_s"].append(rec if rec is not None else -1.0)
        seg = post & alive_mask
        per["peak_err_cm"].append(float(100 * Ea[seg, i].max()) if seg.any() else float("nan"))
        per["pre_err_cm"].append(100 * e_pre)
        per["pre_speed"].append(v_pre)
        per["post_speed"].append(float(np.mean(Va[seg, i])) if seg.any() else float("nan"))
        per["min_speed_ratio"].append(float(np.min(Va[seg, i]) / max(v_pre, 0.05)) if seg.any() else float("nan"))
        late = post & (t >= T_END - 3.0)                                 # still upright and walking at the end
        per["walking_after"].append(bool((not fe) and late.any() and np.mean(Va[late, i]) >= 0.5 * max(v_pre, 0.05)))
    meta = {"ckpt": A.ckpt, "N": N, "T_EV": T_EV, "speed": A.speed, "wall_s": time.time() - t0,
            "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")}}
    json.dump({"meta": meta, "per_env": per}, open(out / "change.json", "w"))
    sc = np.array(per["scenario"])
    for s in scen:
        m = sc == s
        r = np.array(per["recovery_s"])[m]
        print(f"[{s:11s}] fell {100 * np.mean(np.array(per['fell'])[m]):3.0f}% (after change "
              f"{100 * np.mean(np.array(per['fell_after_event'])[m]):3.0f}%), recovered "
              f"{100 * np.mean(np.array(per['recovered'])[m]):3.0f}%, median recovery "
              f"{np.median(r[r >= 0]) if (r >= 0).any() else float('nan'):.2f} s, peak palm err "
              f"{np.nanmedian(np.array(per['peak_err_cm'])[m]):.1f} cm", flush=True)
    print(f"wrote {out / 'change.json'}: {N} envs, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
