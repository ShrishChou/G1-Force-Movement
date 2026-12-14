"""Walking capability under hand loads (EXPERIMENT_LOG §14): what the walker can do independently of any object.

Each robot walks a commanded velocity from T_WALK; a load ramps on over 0.5 s at T_ON + phase (one of four points in
the 0.6 s gait cycle) and stays; metrics over WIN. A robot that survives by not walking fails: "success" needs
upright, speed along the command within 10 % (0.05 m/s at low speeds) and palms within 2 cm.

Sets:
  base    speeds x 8 headings x 14 force directions (6 axes + 8 diagonals) x magnitudes, symmetric (+ 0 N per
          speed/heading), 4 gait phases spread over the trials
  extras  0.5 m/s, 8 headings: asymmetric (70/30) and single-hand loads (down / forward / back / left) at 20 N; turning
          under load: yaw commands +-0.5 rad/s at 0.3 m/s with 0 N or 20 N down / forward / left
Metrics per robot: v_par, lateral drift, yaw-rate error, palm position error (mean, p95), palm orientation error,
upright, foot slip (mean foot speed in contact), step width, step frequency, torque saturation (fraction of time any
upper motor is at its rating; total torque incl. compensation).

    python eval/capability_sweep.py --ckpt <model.pt> --out eval_out/capability/<walker>/seed0 --set base --speeds 0,0.3
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--set", default="base", choices=("base", "extras", "orient"))
ap.add_argument("--vel-fb", default="", help="outer-loop velocity feedback 'kp:ki:max' (m/s): command = desired + kp e + "
                "ki int e, |correction| <= max, integrator frozen while the robot is blocked (< 30 %% of the desired speed)")
ap.add_argument("--yaw-fb", default="", help="heading feedback 'kp:max' (rad/s): yaw command = commanded + kp x heading "
                "error (heading held from T_WALK, plus the integral of the yaw command), |correction| <= max")
ap.add_argument("--tag", default="")
ap.add_argument("--speeds", default="0,0.3,0.5,1.0")
ap.add_argument("--mags", default="10,20,30")
ap.add_argument("--seed", type=int, default=777)
A = ap.parse_args()
os.environ.update({"CARRY_UNCAPPED": "1", "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_SCHEDULE": "0",
                   "CARRY_PALM_WRENCH_FF": os.environ.get("CARRY_PALM_WRENCH_FF", "1"), "CARRY_PALM_WRENCH_OBS": "1"})
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "eval"))
import baseline_eval as be  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DT = be.STEP_DT
T_WALK, T_ON, T_END = 1.0, 4.0, 15.0
WIN = (7.0, 15.0)
HAND_L, HAND_R = (0.275, 0.15, 0.20), (0.275, -0.15, 0.20)
HEAD = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
AXES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
DIAG = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
DNAME = {(1, 0, 0): "fwd", (-1, 0, 0): "back", (0, 1, 0): "left", (0, -1, 0): "right", (0, 0, 1): "up", (0, 0, -1): "down"}


def cells():
    C = []   # (speed, heading, dir(3), mag, dist, yaw, phase)
    if A.set == "base":
        sp = [float(x) for x in A.speeds.split(",")]
        mg = [float(x) for x in A.mags.split(",")]
        k = 0
        for s, h in itertools.product(sp, HEAD):
            C.append((s, h, (0, 0, 0), 0.0, "sym", 0.0, k % 4)); k += 1
            for d, m in itertools.product(AXES + DIAG, mg):
                C.append((s, h, d, m, "sym", 0.0, k % 4)); k += 1
    elif A.set == "orient":                                   # grip x hand position x speed x load
        k = 0
        for g, hx, hz, s, mgn in itertools.product(("inward", "up", "down", "forward"), (0.20, 0.275, 0.35),
                                                   (0.05, 0.20, 0.35), (0.0, 0.3), (0.0, 20.0)):
            C.append((s, 0.0, (0, 0, -1) if mgn else (0, 0, 0), mgn, "sym", 0.0, k % 4, g, hx, hz)); k += 1
    else:
        k = 0
        for h, d, dist in itertools.product(HEAD, [(0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0)], ("asym", "single")):
            C.append((0.5, h, d, 20.0, dist, 0.0, k % 4)); k += 1
        for yaw, d, tr in itertools.product((0.5, -0.5), [(0, 0, 0), (0, 0, -1), (1, 0, 0), (0, 1, 0)], range(4)):
            C.append((0.3, 0.0, d, 0.0 if d == (0, 0, 0) else 20.0, "sym", yaw, tr % 4)); k += 1
    return C


def main():
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    C = cells()
    N = len(C)
    t0 = time.time()
    env, venv, runner = be.build(A.ckpt, N, A.seed, video=False)
    from humanoid_carry_mjlab.mdp import hand_orient as HO          # after the env is built (import order)
    from humanoid_carry_mjlab.mdp.palm_balance import CONTACT_SENSOR
    rig = be.Rig(env)
    policy = be.load_policy(runner, A.ckpt)
    act = env.action_manager.get_term("joint_pos")
    dev = env.device
    cond = be.Cond(name="capability", twist=(0.0, 0.0, 0.0), standing_flag=True, hand_left=HAND_L, hand_right=HAND_R,
                   load_onset_s=1e9)
    sp = torch.tensor([c[0] for c in C], device=dev)
    hd = torch.tensor([math.radians(c[1]) for c in C], device=dev)
    U = torch.stack([torch.cos(hd), torch.sin(hd)], -1)
    yaw_cmd = torch.tensor([c[5] for c in C], device=dev)
    dv = torch.tensor([c[2] for c in C], device=dev, dtype=torch.float32)
    dv = dv / dv.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    mag = torch.tensor([c[3] for c in C], device=dev)
    share = torch.tensor([[0.5, 0.5] if c[4] == "sym" else ([0.7, 0.3] if c[4] == "asym" else [1.0, 0.0]) for c in C],
                         device=dev)
    F_full = dv.unsqueeze(1) * (2.0 * mag.view(-1, 1, 1) * share.unsqueeze(-1))   # per-hand = 2 x share x mag
    t_on = torch.tensor([T_ON + 0.15 * c[6] for c in C], device=dev)
    HLt = torch.tensor([[c[8], 0.15, c[9]] if len(c) > 7 else list(HAND_L) for c in C], device=dev)
    HRt = torch.tensor([[c[8], -0.15, c[9]] if len(c) > 7 else list(HAND_R) for c in C], device=dev)
    if A.set == "orient":
        nn = torch.tensor([[HO.GRIPS[c[7]][0], HO.GRIPS[c[7]][1]] for c in C], device=dev)
        ff = torch.tensor([[HO.GRIPS[c[7]][2], HO.GRIPS[c[7]][2]] for c in C], device=dev)
        HO.set_targets(env, nn, ff)
    fb = tuple(float(x) for x in A.vel_fb.split(":")) if A.vel_fb else None
    integ = torch.zeros(N, 2, device=dev)
    vh_prev = torch.zeros(N, 2, device=dev)
    LIMV = act._lim_v
    adof = (LIMV > 0).nonzero(as_tuple=False).flatten()
    upper = torch.tensor([i for i, k in enumerate(adof.tolist()) if int(k) in set(act._upper_dofs.tolist())], device=dev)
    torch.manual_seed(A.seed)
    venv.reset()
    rig.pin(cond, 0.0)
    obs = venv.get_observations()
    T = int(round(T_END / DT))
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell_t = torch.full((N,), float("nan"), device=dev)
    cmdh = torch.stack([HLt, HRt], 1)                                     # (N, 2, 3)
    rec = {k: [] for k in ("vpar", "vperp", "yawerr", "perr", "oerr", "ferr", "slip", "width", "contact", "sat", "evec",
                           "phase", "armdev", "armlim", "tqu")}
    yfb = tuple(float(x) for x in A.yaw_fb.split(":")) if A.yaw_fb else None
    psi_des = torch.zeros(N, device=dev)
    jn = list(rig.robot.joint_names)
    arm_j = torch.tensor([i for i, n in enumerate(jn) if any(k in n for k in ("shoulder", "elbow", "wrist"))], device=dev)
    q0 = rig.robot.data.default_joint_pos[:, arm_j]
    jl = rig.robot.data.soft_joint_pos_limits[:, arm_j]                    # (N, 14, 2)
    last_td = torch.full((N,), float("nan"), device=dev)                  # left-foot touchdown time, gait period
    period = torch.full((N,), 0.6, device=dev)
    prev_ct = torch.zeros(N, dtype=torch.bool, device=dev)
    tl = []
    sensor = env.scene[CONTACT_SENSOR]
    with torch.inference_mode():
        for k in range(T):
            t = k * DT
            rig.pin(cond, t)
            walking = t >= T_WALK
            rig.hand_pose.hand_pose_b[:, :3] = HLt
            rig.hand_pose.hand_pose_b[:, 3:] = HRt
            if getattr(rig.hand_pose, "torso_relative", False):
                rig.hand_pose._convert_to_torso_frame(torch.arange(N, device=dev))
            vdes = U * (sp.unsqueeze(-1) if walking else 0.0)
            if fb is not None and walking:                               # bounded PI outer loop on velocity
                e = vdes - vh_prev
                moving = (vh_prev * U).sum(-1) > 0.3 * sp
                integ = integ + torch.where(moving.unsqueeze(-1), e, torch.zeros_like(e)) * DT
                integ = integ.clamp(-fb[2] / max(fb[1], 1e-6), fb[2] / max(fb[1], 1e-6))
                corr = fb[0] * e + fb[1] * integ
                corr = corr * (fb[2] / corr.norm(dim=-1, keepdim=True).clamp(min=fb[2]))
                vdes = vdes + corr
            rig.twist.vel_command_b[:, :2] = vdes
            wcmd = yaw_cmd if walking else torch.zeros_like(yaw_cmd)
            if yfb is not None:                                          # bounded P loop on heading
                qw0 = rig.robot.data.root_link_quat_w
                w0, x0, y0, z0 = qw0.unbind(-1)
                psi = torch.atan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0))
                if not walking or k == int(round(T_WALK / DT)):
                    psi_des = psi.clone()
                else:
                    psi_des = psi_des + yaw_cmd * DT
                    err = torch.atan2(torch.sin(psi_des - psi), torch.cos(psi_des - psi))
                    wcmd = wcmd + (yfb[0] * err).clamp(-yfb[1], yfb[1])
            rig.twist.vel_command_b[:, 2] = wcmd
            rig.twist.is_standing_env[:] = ~(walking & ((sp > 0) | (yaw_cmd != 0)))
            ramp = ((t - t_on) / 0.5).clamp(0, 1)
            act.set_force_h(F_full * ramp.view(-1, 1, 1))
            obs, _, dones, _ = venv.step(policy(obs))
            done = dones.bool()
            fell_t[done & alive] = t + DT
            alive = alive & ~done
            d = rig.robot.data
            qw = d.root_link_quat_w
            w, x, y, z = qw.unbind(-1)
            yawb = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cy, sy = torch.cos(yawb), torch.sin(yawb)
            vw = d.root_link_lin_vel_w[:, :2]
            vh = torch.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], -1)
            vh_prev = vh.clone()
            rec["vpar"].append((vh * U).sum(-1))
            rec["vperp"].append((vh * torch.stack([-U[:, 1], U[:, 0]], -1)).sum(-1))
            rec["yawerr"].append(d.root_link_ang_vel_w[:, 2] - yaw_cmd)             # signed: net turn, not gait twist
            ev = rig.hand_pos_b() - cmdh
            rec["evec"].append(ev)
            rec["perr"].append(torch.linalg.norm(ev, dim=-1).amax(-1))
            _en, _ef = HO.angle_errors(env)
            rec["oerr"].append(torch.rad2deg(_en).amax(-1))                     # palm normal (original metric)
            rec["ferr"].append(torch.rad2deg(_ef).amax(-1))                     # finger direction (added §16)
            fp = d.body_link_pos_w[:, rig.foot_ids]
            fv = d.body_link_lin_vel_w[:, rig.foot_ids, :2].norm(dim=-1)
            ct = sensor.data.found > 0
            rec["slip"].append((fv * ct).sum(-1) / ct.sum(-1).clamp(min=1))
            rel = fp[:, 0, :2] - fp[:, 1, :2]
            rec["width"].append((-sy * rel[:, 0] + cy * rel[:, 1]).abs())
            rec["contact"].append(ct[:, 0].float())
            td = ct[:, 0] & ~prev_ct                                         # left touchdown: gait phase 0
            prev_ct = ct[:, 0].clone()
            dtd = (t + DT) - last_td
            period = torch.where(td & (dtd > 0.3) & (dtd < 1.5), dtd, period)
            last_td = torch.where(td, torch.full_like(last_td, t + DT), last_td)
            rec["phase"].append(torch.nan_to_num(((t + DT - last_td) / period).clamp(0, 0.999), nan=-1.0))
            tg = rig.robot.data.joint_pos_target[:, arm_j]
            rec["armdev"].append((tg - q0).abs().amax(-1))
            rec["armlim"].append(((tg <= jl[..., 0] + 0.05) | (tg >= jl[..., 1] - 0.05)).any(-1).float())
            tq = (env.sim.data.qfrc_actuator[:, adof] + env.sim.data.qfrc_applied[:, adof]).abs() / LIMV[adof]
            rec["sat"].append((tq[:, upper] >= 0.99).any(-1).float())
            rec["tqu"].append(tq[:, upper].mean(-1))
            tl.append(t + DT)
    S = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    t = np.array(tl)
    w = (t >= WIN[0]) & (t < WIN[1])
    fell = fell_t.cpu().numpy()
    upright = ~(fell <= WIN[1])
    lc = S["contact"][w]
    swaps = (np.abs(np.diff(lc, axis=0)) > 0.5).sum(0)
    per = {"speed": [c[0] for c in C], "heading": [c[1] for c in C], "dir": [list(c[2]) for c in C],
           "dirname": [DNAME.get(tuple(c[2]), "diag" if any(c[2]) else "none") for c in C], "mag": [c[3] for c in C],
           "dist": [c[4] for c in C], "yaw_cmd": [c[5] for c in C], "phase": [c[6] for c in C],
           "upright": upright.tolist(), "fell_t": np.nan_to_num(fell, nan=-1).tolist(),
           "v_par": S["vpar"][w].mean(0).tolist(), "v_perp": S["vperp"][w].mean(0).tolist(),
           "yaw_err": np.abs(S["yawerr"][w].mean(0)).tolist(), "yaw_osc": np.abs(S["yawerr"][w]).mean(0).tolist(), "pos_err_cm": (100 * S["perr"][w].mean(0)).tolist(),
           "pos_err_p95_cm": (100 * np.percentile(S["perr"][w], 95, axis=0)).tolist(),
           "ori_err_deg": S["oerr"][w].mean(0).tolist(), "finger_err_deg": S["ferr"][w].mean(0).tolist(), "slip": S["slip"][w].mean(0).tolist(),
           "step_width": S["width"][w].mean(0).tolist(), "step_freq": (swaps / (WIN[1] - WIN[0]) / 2).tolist(),
           "torque_sat": S["sat"][w].mean(0).tolist()}
    v = np.array(per["v_par"]); s_ = np.array(per["speed"])
    tol = np.maximum(0.1 * s_, 0.05)
    ew = S["evec"][w]                                                    # (T, N, 2, 3) palm error vectors
    mu = ew.mean(0)                                                      # constant bias per hand
    per["bias_cm"] = (100 * np.linalg.norm(mu, axis=-1).max(-1)).tolist()
    per["osc_cm"] = (100 * np.sqrt((np.linalg.norm(ew - mu[None], axis=-1) ** 2).mean(0)).max(-1)).tolist()
    per["common_cm"] = (100 * np.linalg.norm(mu.mean(1), axis=-1)).tolist()            # both hands together
    per["relative_cm"] = (100 * np.linalg.norm(mu[:, 0] - mu[:, 1], axis=-1)).tolist()  # left minus right
    # gait-phase-locked part of the palm error: mean over 10 bins of the left-foot cycle
    ph = S["phase"][w]
    dev_ = np.linalg.norm(ew - mu[None], axis=-1).max(-1)                # (T, N) deviation about the bias, worse hand
    pb = np.full((ph.shape[1], 10), np.nan)
    for b in range(10):
        m = (ph >= b / 10) & (ph < (b + 1) / 10)
        cnt = m.sum(0)
        pb[:, b] = np.where(cnt > 0, (dev_ * m).sum(0) / np.maximum(cnt, 1), np.nan)
    per["phase_dev_cm"] = np.nan_to_num(100 * pb, nan=-1).tolist()
    evm = ew - mu[None]                                                  # phase-locked fraction of the oscillation
    frac = []
    for i in range(ph.shape[1]):
        v_ = evm[:, i].reshape(evm.shape[0], -1)
        tot = (v_ ** 2).sum(-1).mean()
        if not np.isfinite(tot) or tot <= 0 or (ph[:, i] < 0).all():
            frac.append(-1.0); continue
        mb = np.zeros_like(v_)
        for b in range(10):
            m = (ph[:, i] >= b / 10) & (ph[:, i] < (b + 1) / 10)
            if m.any():
                mb[m] = v_[m].mean(0)
        frac.append(float((mb ** 2).sum(-1).mean() / tot))
    per["osc_phase_frac"] = frac
    per["arm_dev_max_rad"] = S["armdev"][w].max(0).tolist()
    per["arm_dev_p95_rad"] = np.percentile(S["armdev"][w], 95, axis=0).tolist()
    per["arm_at_limit"] = S["armlim"][w].mean(0).tolist()
    per["upper_tq_util"] = S["tqu"][w].mean(0).tolist()
    per["grip"] = [c[7] if len(c) > 7 else "inward" for c in C]
    per["hand_x"] = [c[8] if len(c) > 7 else HAND_L[0] for c in C]
    per["hand_z"] = [c[9] if len(c) > 7 else HAND_L[2] for c in C]
    sp_ok = np.abs(v - s_) <= tol
    hd_ok = np.array(per["pos_err_cm"]) <= 2.0
    or_ok = np.array(per["ori_err_deg"]) <= 10.0
    yw_ok = np.array(per["yaw_err"]) <= 0.1
    dr_ok = np.abs(np.array(per["v_perp"])) <= 0.05
    per["speed_ok"], per["hand_ok"], per["ori_ok"] = (upright & sp_ok).tolist(), (upright & hd_ok).tolist(), (upright & or_ok).tolist()
    per["yaw_ok"], per["drift_ok"] = (upright & yw_ok).tolist(), (upright & dr_ok).tolist()
    per["success"] = (upright & sp_ok & hd_ok).tolist()
    per["success_6d"] = (upright & sp_ok & hd_ok & or_ok & yw_ok & dr_ok).tolist()
    fo_ok = or_ok & (np.array(per["finger_err_deg"]) <= 10.0)                  # added §16: normal AND finger <= 10 deg
    per["ori_full_ok"] = (upright & fo_ok).tolist()
    per["success_6d_full"] = (upright & sp_ok & hd_ok & fo_ok & yw_ok & dr_ok).tolist()
    meta = {"ckpt": A.ckpt, "set": A.set, "N": N, "window": WIN, "t_on": T_ON, "wall_s": time.time() - t0,
            "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")}}
    nm = f"capability_{A.set}_{A.speeds.replace(',', '_')}" + (f"_{A.tag}" if A.tag else "")
    json.dump({"meta": meta, "per_env": per}, open(out / f"{nm}.json", "w"))
    up = np.array(per["upright"])
    print(f"wrote {out}: {N} robots, upright {up.mean():.2f}, success {np.mean(per['success']):.2f}, "
          f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
