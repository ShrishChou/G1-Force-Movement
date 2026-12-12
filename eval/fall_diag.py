#!/usr/bin/env python
"""Why does the full-information walker fall? (EXPERIMENT_LOG §8.4)

Runs the s2w TRAINING env (random omnidirectional walking commands, random pushes, friction / CoM / encoder DR,
the palm-force schedule) with the force level rho_max FIXED, and records for every env a 1 s ring buffer. At each
fall the buffer is saved; non-fall windows are sampled for comparison. Offline (--analyse) every fall is classified.

Recorded per step (world frame unless noted): whole-body CoM, palm positions, palm forces (force ON the robot),
sole support (foot xy + yaw, contact flags), base velocity and walking command (heading frame), leg torque
utilisation, foot slip speed while in contact, and push events (detected as a base velocity jump > 0.25 m/s in one
step that no command explains).

Balance margin: force-aware capture point (extended ZMP, Murooka et al. arXiv 2505.24116): with
  zeta = m g, kappa = 1 - sum f_z / zeta, gamma = (1/zeta) sum[ p_z f_xy - p_xy f_z ]   (hand forces f at palms p)
the DCM xi = c + c_dot / omega (omega = sqrt(g / c_z)) obeys xi_dot = omega (xi - (kappa z - gamma)) for ZMP z, so
balance needs xi_f = (xi + gamma) / kappa inside the support polygon. Margin = signed distance (inside > 0).

Usage:
  python eval/fall_diag.py --ckpt <model.pt> --rho 0.4 [--no-push] [--seconds 40] --out <dir>
  python eval/fall_diag.py --analyse <dir>/*.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt")
ap.add_argument("--rho", type=float, default=0.4)
ap.add_argument("--no-push", action="store_true")
ap.add_argument("--seconds", type=float, default=40.0)
ap.add_argument("--num-envs", type=int, default=2048)
ap.add_argument("--out")
ap.add_argument("--tag", default="")
ap.add_argument("--analyse", nargs="*")
A = ap.parse_args()

REPO = Path(__file__).resolve().parents[1]
W = 50          # ring buffer length (1 s at 50 Hz)
G = 9.81


def run():
    for k, v in {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1",
                 "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_OBS": "1", "CARRY_VEL_CURRICULUM_STEP": "1000000000",
                 "CARRY_PALM_WRENCH_TABLE": str(REPO / "analysis/results/wholebody_limits/limit_carry_double.npz"),
                 "MUJOCO_GL": "egl"}.items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import torch
    import mujoco
    import humanoid_carry_mjlab.registry  # noqa: F401
    import mjlab.tasks  # noqa: F401
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from humanoid_carry_mjlab.mdp import palm_wrench

    task = "Humanoid-ForceReactive-Flat-Unitree-G1"
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = A.num_envs
    cfg.curriculum.pop("palm_wrench", None)                 # rho fixed
    if A.no_push:
        cfg.events.pop("push_robot", None)
    palm_wrench.STATE["rho_max"] = A.rho
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    agent = load_rl_cfg(task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(task)(venv, asdict(agent), device="cuda:0")
    runner.load(A.ckpt, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    dev = env.device
    N = env.num_envs
    robot = env.scene["robot"]
    act = env.action_manager.get_term("joint_pos")
    mjm = env.sim.mj_model
    # foot sole rectangle in the ankle_roll_link frame (capsule end points)
    soles = {}
    for side in ("left", "right"):
        b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"robot/{side}_ankle_roll_link")
        pts = []
        for g in range(mjm.ngeom):
            if mjm.geom_bodyid[g] == b and (mjm.geom_contype[g] or mjm.geom_conaffinity[g]):
                R = np.zeros(9); mujoco.mju_quat2Mat(R, mjm.geom_quat[g]); R = R.reshape(3, 3)
                for sg in (-1, 1):
                    pts.append(mjm.geom_pos[g] + sg * R[:, 2] * mjm.geom_size[g, 1])
        pts = np.array(pts)
        r = float(mjm.geom_size[[g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == b][0], 0])
        soles[side] = [pts[:, 0].min() - r, pts[:, 0].max() + r, pts[:, 1].min() - r, pts[:, 1].max() + r]
    foot_ids = [robot.find_bodies((f"{s}_ankle_roll_link",), preserve_order=True)[0][0] for s in ("left", "right")]
    site_ids = list(robot.find_sites(("left_hand_grasp", "right_hand_grasp"), preserve_order=True)[0])
    body_gids = robot.indexing.body_ids
    contact = env.scene["feet_ground_contact"]
    names = list(robot.joint_names)
    leg = [i for i, n in enumerate(names) if any(p in n for p in ("hip", "knee", "ankle"))]
    an = list(robot.actuator_names)
    leg_act = [an.index(names[i]) for i in leg]
    lim = torch.tensor([float(mjm.actuator_forcerange[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{names[i]}")
                                                      if mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{names[i]}") >= 0
                                                      else mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, names[i]), 1])
                        for i in leg], device=dev)
    lim_tab = act.table
    twist = env.command_manager.get_term("twist")
    F = 33  # fields
    ring = torch.zeros(W, N, F, device=dev)
    ptr = 0
    falls, samples = [], []
    prev_v = robot.data.root_link_lin_vel_w[:, :2].clone()
    obs = venv.get_observations()
    T = int(A.seconds / 0.02)
    with torch.inference_mode():
        for k in range(T):
            a = pol(obs)
            obs, _, dones, _ = venv.step(a)
            d = robot.data
            q = d.root_link_quat_w
            w_, x_, y_, z_ = q.unbind(-1)
            yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            mass = env.sim.model.body_mass[:, body_gids]
            com = (d.body_com_pose_w[..., :3] * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)
            vw = d.root_link_lin_vel_w[:, :2]
            jump = (vw - prev_v).norm(dim=-1)
            prev_v = vw.clone()
            vh = torch.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], -1)
            cmd = twist.command[:, :3]
            fp = d.body_link_pos_w[:, foot_ids, :2]
            fq = d.body_link_quat_w[:, foot_ids]
            fw, fx, fy, fz = fq.unbind(-1)
            fyaw = torch.atan2(2 * (fw * fz + fx * fy), 1 - 2 * (fy * fy + fz * fz))
            cont = (contact.data.current_contact_time > 0).float()[:, :2]
            fv = d.body_link_lin_vel_w[:, foot_ids, :2].norm(dim=-1) * cont
            tu = (d.actuator_force[:, leg_act].abs() / lim).amax(-1)
            hp = d.site_pos_w[:, site_ids]
            fwld = act.force_w
            fh = act.force_h
            frac = torch.stack([fh[:, h].norm(dim=-1) / lim_tab(fh[:, h] / fh[:, h].norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(min=1.0)
                                for h in range(2)], -1)
            rec = torch.cat([com, hp.reshape(N, 6), fwld.reshape(N, 6), fp.reshape(N, 4), fyaw, cont, vh, cmd,
                             tu.unsqueeze(-1), fv, jump.unsqueeze(-1), frac], -1)        # 3+6+6+4+2+2+2+3+1+2+1+2 = 34
            if k == 0:
                F = rec.shape[-1]
                ring = torch.zeros(W, N, F, device=dev)
            ring[ptr % W] = rec
            ptr += 1
            fell = env.termination_manager.get_term("fell_over").bool() & dones.bool()
            if ptr >= W and fell.any():
                order = [(ptr + i) % W for i in range(W)]
                buf = ring[order][:, fell].permute(1, 0, 2).cpu().numpy()   # (n, W, F)
                falls.append(buf)
            if ptr >= W and k % 100 == 0:
                idx = torch.randperm(N, device=dev)[:32]
                ok = ~dones.bool()[idx]
                order = [(ptr + i) % W for i in range(W)]
                samples.append(ring[order][:, idx[ok]].permute(1, 0, 2).cpu().numpy())
            if dones.any():
                prev_v[dones.bool()] = robot.data.root_link_lin_vel_w[dones.bool(), :2]
    import numpy as np
    falls = np.concatenate(falls) if falls else np.zeros((0, W, F))
    samples = np.concatenate(samples) if samples else np.zeros((0, W, F))
    total_ends = None
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    tag = A.tag or f"rho{A.rho}_{'nopush' if A.no_push else 'push'}"
    np.savez_compressed(out / f"falls_{tag}.npz", falls=falls, samples=samples, soles=json.dumps(soles),
                        meta=json.dumps({"ckpt": A.ckpt, "rho": A.rho, "push": not A.no_push, "N": N,
                                         "seconds": A.seconds, "mass": float(mass[0].sum())}))
    print(f"{tag}: {len(falls)} falls in {N} envs x {A.seconds:.0f} s = {len(falls) / (N * A.seconds / 60):.3f} falls/env-min",
          flush=True)


# --------------------------------------------------------------------------------------------- analysis
def analyse(paths):
    import numpy as np
    from scipy.spatial import ConvexHull

    def corners(fx, fy, fyaw, rect):
        x0, x1, y0, y1 = rect
        loc = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        c, s = np.cos(fyaw), np.sin(fyaw)
        R = np.array([[c, -s], [s, c]])
        return loc @ R.T + np.array([fx, fy])

    def margin(p, poly):
        """signed distance of p to convex polygon (inside > 0)."""
        if len(poly) < 3:
            return -1.0
        try:
            h = ConvexHull(poly)
        except Exception:
            return -1.0
        eq = h.equations                                   # a x + b y + c <= 0 inside, (a,b) unit
        dist = eq[:, :2] @ p + eq[:, 2]
        if (dist <= 0).all():
            return float(-dist.max())
        v = poly[h.vertices]
        best = 1e9
        for i in range(len(v)):
            a, b = v[i], v[(i + 1) % len(v)]
            t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
            best = min(best, np.linalg.norm(p - (a + t * (b - a))))
        return -best

    def series(buf, soles, mass):
        """per step: force-aware DCM margin, plain DCM margin"""
        com, hp, fw = buf[:, 0:3], buf[:, 3:9].reshape(-1, 2, 3), buf[:, 9:15].reshape(-1, 2, 3)
        fp, fyaw, cont = buf[:, 15:19].reshape(-1, 2, 2), buf[:, 19:21], buf[:, 21:23]
        cd = np.gradient(com[:, :2], 0.02, axis=0)
        om = np.sqrt(G / np.maximum(com[:, 2], 0.3))
        xi = com[:, :2] + cd / om[:, None]
        zeta = mass * G
        kap = 1 - fw[:, :, 2].sum(1) / zeta
        gam = ((hp[:, :, 2:3] * fw[:, :, :2]) - hp[:, :, :2] * fw[:, :, 2:3]).sum(1) / zeta
        xif = (xi + gam) / kap[:, None]
        mf, m0 = [], []
        for t in range(len(buf)):
            poly = []
            for h, side in enumerate(("left", "right")):
                if cont[t, h] > 0.5:
                    poly.append(corners(fp[t, h, 0], fp[t, h, 1], fyaw[t, h], soles[side]))
            poly = np.concatenate(poly) if poly else np.zeros((0, 2))
            mf.append(margin(xif[t], poly)); m0.append(margin(xi[t], poly))
        return np.array(mf), np.array(m0)

    rows = []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        meta, soles = json.loads(str(z["meta"])), json.loads(str(z["soles"]))
        falls, samples = z["falls"], z["samples"]
        mass = meta["mass"]
        res = {"file": Path(p).name, "rho": meta["rho"], "push": meta["push"], "n_falls": len(falls),
               "falls_per_env_min": len(falls) / (meta["N"] * meta["seconds"] / 60)}
        if len(falls):
            fh = falls
            pushed = (fh[:, :, 31] > 0.25).any(1)              # jump column
            fmag = np.linalg.norm(fh[:, -10:, 9:15].reshape(len(fh), 10, 2, 3), axis=-1).max((1, 2))
            frac = fh[:, -10:, 32:34].max((1, 2))
            cmd = fh[:, -1, 25:28]
            vh = fh[:, -1, 23:25]
            slip = fh[:, :, 28 + 1:28 + 3].max((1, 2)) if False else fh[:, :, 29:31].max((1, 2))
            tu = fh[:, :, 28].max(1)
            # force direction relative to the commanded walking direction (heading frame): angle between
            # mean horizontal force on the hands and the commanded planar velocity
            mfz = []
            mf_all, m0_all = [], []
            for i in range(min(len(fh), 400)):
                mf, m0 = series(fh[i], soles, mass)
                mf_all.append(mf); m0_all.append(m0)
            mf_all, m0_all = np.array(mf_all), np.array(m0_all)
            # sampled non-fall windows for reference
            sm = []
            for i in range(min(len(samples), 200)):
                sm.append(series(samples[i], soles, mass)[0].min())
            res.update({
                "frac_pushed_last_1s": float(pushed.mean()),
                "force_at_fall_N_median": float(np.median(fmag)), "force_frac_of_limit_median": float(np.median(frac)),
                "frac_force_lt_5N": float((fmag < 5).mean()), "frac_force_gt_0.5limit": float((frac > 0.5).mean()),
                "cmd_speed_median": float(np.median(np.linalg.norm(cmd[:, :2], axis=-1))),
                "frac_cmd_lateral_gt_0.3": float((np.abs(cmd[:, 1]) > 0.3).mean()),
                "frac_cmd_yaw_gt_0.5": float((np.abs(cmd[:, 2]) > 0.5).mean()),
                "leg_torque_util_max_median": float(np.median(tu)), "frac_leg_torque_sat": float((tu > 0.98).mean()),
                "foot_slip_max_median": float(np.median(slip)), "frac_slip_gt_0.2": float((slip > 0.2).mean()),
                "frac_xif_outside_0.5s_before": float((mf_all[:, -25] < 0).mean()),
                "frac_xif_outside_1s_before": float((mf_all[:, 0] < 0).mean()),
                "frac_xi_plain_outside_0.5s_before": float((m0_all[:, -25] < 0).mean()),
                "xif_margin_min_nonfall_p10_cm": float(100 * np.percentile(sm, 10)) if sm else None,
            })
        rows.append(res)
        print(json.dumps(res, indent=1))
    return rows


if __name__ == "__main__":
    if A.analyse:
        analyse(A.analyse)
    else:
        run()
