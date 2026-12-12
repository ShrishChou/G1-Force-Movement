#!/usr/bin/env python
"""Palm-force sweep over all directions (EXPERIMENT_LOG §8): one rollout, every env its own force.

Each env gets a force per hand (both hands the same vector, heading frame, force ON the hand) from a direction grid
(azimuth x elevation, incl. straight up / down) x magnitude grid (N per hand) x trials. Profile: 0 until t=3 s,
linear ramp to full by 4 s, hold to 13 s, ramp out by 14 s, run to 16 s. The palm targets and the walking command are
fixed (milestone target; vx = 0 stand or 0.3 walk). The policy gets "all the information" the checkpoint supports:
-J^T F feedforward on the waist + arms (CARRY_PALM_WRENCH_FF, default on) and, if the checkpoint was trained with it,
the oracle force observation (--obs).

Per env, over the settled hold window 5-13 s: upright (alive through 14 s), palm error (mean, p95, time <= 2 cm),
palm oscillation (std about the window mean and RMS velocity, pelvis frame), walking speed (heading frame), lean
(pelvis pitch / roll) and CoM shift from the pre-force stance, onset peak error (3-5 s), and the waist/arm torque
the feedforward needed (x rating, information only).

Usage: python eval/wrench_sweep.py --ckpt <model.pt> --out <dir> [--mode walk|stand] [--ff 1] [--obs 0]
       [--video-dir <dir>] [--tag name]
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
ap.add_argument("--mode", default="walk", choices=("walk", "stand"))
ap.add_argument("--ff", type=int, default=1)
ap.add_argument("--obs", type=int, default=0)
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--mags", default="0,10,20,30,45,60,80")
ap.add_argument("--az-step", type=float, default=45)
ap.add_argument("--els", default="-60,-30,0,30,60")
ap.add_argument("--delay", type=int, default=0, help="action delay steps (20 ms each)")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--video-dir", default="")
ap.add_argument("--video-mag", type=float, default=30.0)
ap.add_argument("--tag", default="")
ap.add_argument("--cmd-dirs", default="0", help="walking directions in the heading frame, deg (0 fwd, 90 left), ; separated")
ap.add_argument("--cmd-speed", type=float, default=0.3)
A = ap.parse_args()

os.environ["CARRY_UNCAPPED"] = "1"
os.environ["CARRY_PALM_WRENCH"] = "1"
os.environ["CARRY_PALM_WRENCH_SCHEDULE"] = "0"
os.environ["CARRY_PALM_WRENCH_FF"] = str(A.ff)
os.environ["CARRY_PALM_WRENCH_OBS"] = str(A.obs)
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "eval"))
import baseline_eval as be  # noqa: E402  (sets the harness env vars, src path)
import numpy as np  # noqa: E402
import torch  # noqa: E402

DT = be.STEP_DT
T_ON, T_FULL, T_OFF0, T_OFF1, T_END = 3.0, 4.0, 13.0, 14.0, 16.0
WIN = (5.0, 13.0)
HAND_L, HAND_R = (0.275, 0.15, 0.20), (0.275, -0.15, 0.20)


def cells():
    els = [float(e) for e in A.els.replace(";", ",").split(",")]
    dirs = [(0.0, -90.0), (0.0, 90.0)] + [(float(az), el) for el in els for az in np.arange(0, 360, A.az_step)]
    mags = [float(m) for m in A.mags.replace(";", ",").split(",")]
    out = []
    cds = [float(c) for c in A.cmd_dirs.replace(";", ",").split(",")]
    for tr in range(A.trials):
        for az, el in dirs:
            for m in mags:
                for cd in cds:
                    out.append((az, el, m, tr, cd))
    return out


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def profile(t):
    if t < T_ON:
        return 0.0
    if t < T_FULL:
        return (t - T_ON) / (T_FULL - T_ON)
    if t < T_OFF0:
        return 1.0
    if t < T_OFF1:
        return (T_OFF1 - t) / (T_OFF1 - T_OFF0)
    return 0.0


class Video:
    def __init__(self, env, rig, ids, labels, out_dir, tag):
        import imageio
        self.env, self.rig, self.ids, self.labels = env, rig, ids, labels
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        self.paths = {i: Path(out_dir) / f"{tag}_{labels[i]}.mp4" for i in ids}
        self.w = {i: imageio.get_writer(str(p), fps=25, codec="libx264", quality=7, macro_block_size=8)
                  for i, p in self.paths.items()}
        self.fell = {i: None for i in ids}

    def frame(self, k, t, alive, f_w, err):
        import mujoco
        from PIL import Image, ImageDraw
        from mjlab.utils.lab_api.math import quat_apply
        if k % 2:
            return
        r = self.env._offline_renderer
        d = self.rig.robot.data
        for i in self.ids:
            if not bool(alive[i]) and self.fell[i] is None:
                self.fell[i] = t
            r._cfg.env_idx = i
            r.update(self.env.sim.data, debug_vis_callback=None)
            sc = r.renderer.scene

            def add(kind, size, pos, rgba):
                if sc.ngeom >= sc.maxgeom:
                    return None
                g = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten(),
                                    np.asarray(rgba, np.float32))
                sc.ngeom += 1
                return g
            pp, pq = d.root_link_pos_w[i], d.root_link_quat_w[i]
            for h, tg in enumerate((HAND_L, HAND_R)):
                tw = (pp + quat_apply(pq.unsqueeze(0), torch.tensor([tg], device=pp.device, dtype=pp.dtype))[0]).cpu().numpy()
                add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.02, 0, 0], tw, (0.1, 0.9, 0.2, 0.9))
                sw = d.site_pos_w[i, self.rig.site_ids[h]].cpu().numpy()
                add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], sw, (1.0, 0.2, 0.2, 0.9))
                F = f_w[i, h].cpu().numpy()
                n = np.linalg.norm(F)
                if n > 0.5:                                   # arrow ends at the palm, length 1 cm per N (max 0.6 m)
                    tail = sw - F / n * min(0.6, 0.01 * n)
                    g = add(mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], sw, (1.0, 0.85, 0.0, 1.0))
                    if g is not None:
                        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, tail, sw)
            img = Image.fromarray(r.render())
            dr = ImageDraw.Draw(img)
            v = float(d.root_link_lin_vel_b[i, 0])
            lines = [f"{A.tag} | {self.labels[i]} | {A.mode} cmd vx {0.3 if A.mode == 'walk' else 0.0:.1f} | ff {A.ff} obs {A.obs}",
                     f"t={t:5.2f}s  force/hand {float(np.linalg.norm(f_w[i, 0].cpu().numpy())):5.1f} N (yellow arrow = force ON the hand)",
                     f"palm err L {100 * float(err[i, 0]):5.1f} cm  R {100 * float(err[i, 1]):5.1f} cm  vx {v:+.2f} m/s",
                     "green = commanded palm, red = palm"]
            if self.fell[i] is not None:
                lines.append(f"FELL at t={self.fell[i]:.2f}s")
            y = 6
            for ln in lines:
                dr.rectangle([4, y - 2, 8 + 6 * len(ln), y + 13], fill=(0, 0, 0))
                dr.text((8, y), ln, fill=(255, 80, 80) if ln.startswith("FELL") else (255, 255, 255))
                y += 17
            self.w[i].append_data(np.asarray(img))

    def close(self, outcome):
        for i, w in self.w.items():
            w.close()
            self.paths[i].rename(self.paths[i].with_name(self.paths[i].stem + f"_{outcome[i]}.mp4"))


def main():
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    C = cells()
    N = len(C)
    t0 = time.time()
    env, venv, runner = be.build(A.ckpt, N, A.seed, video=bool(A.video_dir))
    rig = be.Rig(env)
    policy = be.load_policy(runner, A.ckpt)
    act = env.action_manager.get_term("joint_pos")
    assert hasattr(act, "set_force_h"), "palm-wrench action not active"
    dev = env.device
    U = torch.tensor(np.array([unit(az, el) for az, el, *_ in C]), device=dev, dtype=torch.float32)
    CMDU = torch.tensor([[np.cos(np.radians(c[4])), np.sin(np.radians(c[4]))] for c in C], device=dev, dtype=torch.float32)
    CMD = CMDU * A.cmd_speed
    MAG = torch.tensor([c[2] for c in C], device=dev, dtype=torch.float32)
    F_full = (U * MAG.unsqueeze(-1)).unsqueeze(1).expand(N, 2, 3).contiguous()
    cond = be.Cond(name=f"wrench_{A.mode}", twist=(0.3 if A.mode == "walk" else 0.0, 0.0, 0.0),
                   standing_flag=(A.mode == "stand"), hand_left=HAND_L, hand_right=HAND_R, load_onset_s=1e9)
    vid = None
    if A.video_dir:
        want = [(0, -90), (0, 90), (0, 0), (180, 0), (90, 0), (0, -30), (180, -30), (180, 30), (45, 0), (135, 30)]
        ids, labels = [], {}
        for az, el in want:
            for i, (a2, e2, m, tr, cd) in enumerate(C):
                if a2 == az and e2 == el and abs(m - A.video_mag) < 1e-6 and tr == 0:
                    ids.append(i); labels[i] = f"az{az:g}_el{el:g}_{m:g}N"
                    break
        vid = Video(env, rig, ids, labels, A.video_dir, A.tag or Path(A.ckpt).parent.name)
    torch.manual_seed(A.seed)
    venv.reset()
    rig.pin(cond, 0.0)
    obs = venv.get_observations()
    T = int(round(T_END / DT))
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell_t = torch.full((N,), float("nan"), device=dev)
    rec = {k: [] for k in ("hand_b", "vel", "pitch", "roll", "com", "ffu")}
    tl = []
    delay_q = []
    cmd = torch.tensor([HAND_L, HAND_R], device=dev)
    with torch.inference_mode():
        for k in range(T):
            t = k * DT
            rig.pin(cond, t)
            if A.mode == "walk":                                     # per-env walking direction
                rig.twist.vel_command_b[:, :2] = CMD
            act.set_force_h(F_full * profile(t + DT / 2))
            a = policy(obs)
            if A.delay > 0:
                delay_q.append(a.clone())
                a = delay_q.pop(0) if len(delay_q) > A.delay else torch.zeros_like(a)
            obs, _, dones, _ = venv.step(a)
            done = dones.bool()
            fell_t[done & alive] = t + DT
            alive = alive & ~done
            d = rig.robot.data
            hb = rig.hand_pos_b()
            qw = d.root_link_quat_w
            w, x, y, z = qw.unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            vw = d.root_link_lin_vel_w[:, :2]
            rec["vel"].append(torch.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], -1))
            rec["pitch"].append(torch.asin(torch.clamp(2 * (w * y - z * x), -1, 1)))
            rec["roll"].append(torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            mass = env.sim.model.body_mass[:, rig.body_gids]
            com = (d.body_com_pose_w[..., :3] * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)
            mid = d.body_link_pos_w[:, rig.foot_ids, :2].mean(1)
            rel = com[:, :2] - mid
            rec["com"].append(torch.stack([cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1]], -1))
            rec["hand_b"].append(hb.clone())
            rec["ffu"].append(act.ff_util.clone())
            tl.append(t + DT)
            if vid is not None:
                vid.frame(k, t + DT, alive, act.force_w, torch.linalg.norm(hb - cmd, dim=-1))
    S = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}       # (T, N, ...)
    t = np.array(tl)
    fell = fell_t.cpu().numpy()
    upright = ~(fell <= T_OFF1)
    w = (t >= WIN[0]) & (t < WIN[1])
    pre = (t >= 1.5) & (t < 3.0)
    ons = (t >= T_ON) & (t < 5.0)
    hb = S["hand_b"]                                                       # (T, N, 2, 3)
    err = np.linalg.norm(hb - cmd.cpu().numpy()[None, None], axis=-1)     # (T, N, 2)
    e_w = err[w]
    hw = hb[w]
    per = {
        "az": [c[0] for c in C], "el": [c[1] for c in C], "mag": [c[2] for c in C], "trial": [c[3] for c in C],
        "cmd_dir": [c[4] for c in C],
        "v_par": (S["vel"][w] * CMDU.cpu().numpy()[None]).sum(-1).mean(0).tolist(),
        "v_perp": (S["vel"][w] * np.stack([-CMDU.cpu().numpy()[:, 1], CMDU.cpu().numpy()[:, 0]], -1)[None]).sum(-1).mean(0).tolist(),
        "upright": upright.tolist(), "fell_t": np.nan_to_num(fell, nan=-1).tolist(),
        "err_mean_cm": (100 * e_w.mean((0, 2))).tolist(),
        "err_p95_cm": (100 * np.percentile(e_w.max(-1), 95, axis=0)).tolist(),
        "t_in_2cm": (e_w.max(-1) <= 0.02).mean(0).tolist(),
        "osc_std_cm": (100 * np.linalg.norm(hw.std(0), axis=-1).mean(-1)).tolist(),
        "osc_vel_cms": (100 * np.sqrt((np.linalg.norm(np.diff(hw, axis=0) / DT, axis=-1) ** 2).mean((0, 2)))).tolist(),
        "onset_peak_cm": (100 * err[ons].max((0, 2))).tolist(),
        "vx": S["vel"][w, :, 0].mean(0).tolist(), "vy": S["vel"][w, :, 1].mean(0).tolist(),
        "pitch_deg": np.degrees(S["pitch"][w].mean(0)).tolist(), "roll_deg": np.degrees(S["roll"][w].mean(0)).tolist(),
        "dcom_x_cm": (100 * (S["com"][w, :, 0].mean(0) - S["com"][pre, :, 0].mean(0))).tolist(),
        "dcom_y_cm": (100 * (S["com"][w, :, 1].mean(0) - S["com"][pre, :, 1].mean(0))).tolist(),
        "ff_util": S["ffu"][w].mean(0).tolist(),
    }
    outcome = {}
    for i in range(N):
        if not upright[i]:
            outcome[i] = f"FELL{fell[i]:.1f}s"
        else:
            outcome[i] = "HELD" if per["t_in_2cm"][i] >= 0.95 else f"in2cm{100 * per['t_in_2cm'][i]:.0f}pct"
    if vid is not None:
        vid.close(outcome)
    meta = {"ckpt": A.ckpt, "mode": A.mode, "ff": A.ff, "obs": A.obs, "delay": A.delay, "hand_l": HAND_L,
            "profile": [T_ON, T_FULL, T_OFF0, T_OFF1, T_END], "window": WIN, "N": N, "wall_s": time.time() - t0,
            "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")}}
    name = f"wrench_{A.mode}_ff{A.ff}_obs{A.obs}_d{A.delay}.json"
    json.dump({"meta": meta, "per_env": per}, open(out / name, "w"))
    up = np.array(per["upright"])
    print(f"wrote {out / name}: {N} envs, upright {up.mean():.2f}, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
