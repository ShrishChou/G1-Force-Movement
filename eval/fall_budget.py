#!/usr/bin/env python
"""Fall budget of a Stage-1 walker in its own TRAINING distribution (EXPERIMENT_LOG §8.8).

Why the per-direction curriculum stalls: are the falls it counts spread over ordinary conditions (the policy is the
bottleneck) or concentrated in samples that are physically out of reach (the sampling is the bottleneck)?

Runs the training env of stage s2w2 / s2w2c (random walking commands, pushes, friction / CoM DR, the palm-force
schedule incl. one-hand / two-hand / asymmetric loads and carried-mass episodes) with the per-band force levels
FIXED at a run's final values (its palm_state.json), curriculum off. Every step each env's condition is binned:

  fw    largest per-hand force / the WALKING (single-support) static limit for its direction   (feasibility)
  fd    the same / the STANDING (double-support) limit, which is what the training sampler scales by
  v     commanded planar speed;   mu   foot friction coefficient;   band   force-direction band (or none / mass)
  push  a push in the last 1 s (base speed jump > 0.25 m/s in one step that no command explains)

Exposure (env-seconds) is counted per joint bin; each fall is charged to the bin the env was in 0.5 s before the
fall. Output: budget.npz (exposure and falls per joint bin) + a printed summary; analysis in --analyse mode.

Usage: python eval/fall_budget.py --ckpt <model.pt> --state <run>.palm_state.json --out <dir> [--balance 1]
       python eval/fall_budget.py --analyse <dir>/budget.npz [...] [--md out.md]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt")
ap.add_argument("--state")
ap.add_argument("--out")
ap.add_argument("--balance", type=int, default=1)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--num-envs", type=int, default=2048)
ap.add_argument("--no-push", action="store_true")
ap.add_argument("--analyse", nargs="*")
ap.add_argument("--md", default="")
A = ap.parse_args()
REPO = Path(__file__).resolve().parents[1]
LIM = REPO / "analysis" / "results" / "wholebody_limits"

FW_EDGES = [0.25, 0.5, 0.75, 1.0, 1.5]           # bins: none, mass, <=.25, .25-.5, .5-.75, .75-1, 1-1.5, >1.5
V_EDGES = [0.1, 0.4, 0.7]                        # <0.1, 0.1-0.4, 0.4-0.7, >0.7 m/s
MU_EDGES = [0.45, 0.7, 0.95]
BAND = ["none", "mass", "down", "down_diag", "horiz_fb", "horiz_side", "up_diag", "up"]
FW_NAMES = ["none", "mass", "≤0.25", "0.25–0.5", "0.5–0.75", "0.75–1", "1–1.5", ">1.5"]
V_NAMES = ["<0.1", "0.1–0.4", "0.4–0.7", ">0.7"]
MU_NAMES = ["<0.45", "0.45–0.7", "0.7–0.95", "≥0.95"]
SHAPE = (8, 8, 4, 4, 8, 2)                       # fw, fd, v, mu, band, push


def run():
    env_vars = {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1",
                "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_OBS": "1", "CARRY_VEL_CURRICULUM_STEP": "1000000000",
                "CARRY_PALM_V2": "1", "CARRY_PALM_BALANCE": str(A.balance),
                "CARRY_PALM_WRENCH_TABLE": str(LIM / "limit_carry_double.npz"), "MUJOCO_GL": "egl"}
    for k, v in env_vars.items():
        os.environ[k] = v
    sys.path.insert(0, str(REPO / "src"))
    import mujoco
    import numpy as np
    import torch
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
    cfg.curriculum.pop("palm_wrench", None)
    if A.no_push:
        cfg.events.pop("push_robot", None)
    st = json.load(open(A.state))
    palm_wrench.STATE["rho_band"] = list(st["rho_band"])
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    agent = load_rl_cfg(task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(task)(venv, asdict(agent), device="cuda:0")
    runner.load(A.ckpt, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    dev, N = env.device, env.num_envs
    robot = env.scene["robot"]
    act = env.action_manager.get_term("joint_pos")
    twist = env.command_manager.get_term("twist")
    tab_d = palm_wrench.LimitTable(str(LIM / "limit_carry_double.npz"), dev)
    tab_w = palm_wrench.LimitTable(str(LIM / "limit_carry_walk.npz"), dev)
    gid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "robot/left_foot1_collision")
    down = torch.tensor([0.0, 0.0, -1.0], device=dev)
    fwE, vE, muE = (torch.tensor(e, device=dev) for e in (FW_EDGES, V_EDGES, MU_EDGES))
    strides = torch.tensor([int(np.prod(SHAPE[i + 1:])) for i in range(len(SHAPE))], device=dev)
    ncell = int(np.prod(SHAPE))
    expo = torch.zeros(ncell, device=dev, dtype=torch.float64)
    falls = torch.zeros(ncell, device=dev, dtype=torch.float64)
    LAG = 25
    ring = torch.zeros(LAG, N, dtype=torch.long, device=dev)
    since_push = torch.full((N,), 99.0, device=dev)
    prev_v = robot.data.root_link_lin_vel_w[:, :2].clone()
    obs = venv.get_observations()
    T = int(A.seconds / 0.02)
    nfall = 0
    with torch.inference_mode():
        for k in range(T):
            fh = act.force_h                                                  # (N, 2, 3) heading frame
            mag = fh.norm(dim=-1)
            u = fh / mag.unsqueeze(-1).clamp(min=1e-6)
            fw = (mag / tab_w(u).clamp(min=1.0)).amax(-1)
            fd = (mag / tab_d(u).clamp(min=1.0)).amax(-1)
            kg = env._palm_mass_kg.amax(-1)
            is_mass = kg > 0
            fw = torch.where(is_mass, kg * 9.81 / tab_w(down).clamp(min=1.0), fw)
            fd = torch.where(is_mass, kg * 9.81 / tab_d(down).clamp(min=1.0), fd)
            loaded = mag.amax(-1) > 1.0
            bw = torch.where(is_mass, 1, torch.where(loaded, 2 + torch.bucketize(fw, fwE), 0))
            bd = torch.where(is_mass, 1, torch.where(loaded, 2 + torch.bucketize(fd, fwE), 0))
            band = torch.where(is_mass, 1, torch.where(loaded & (act.band >= 0), 2 + act.band.clamp(min=0), 0))
            v = twist.command[:, :2].norm(dim=-1)
            mu = env.sim.model.geom_friction[:, gid, 0].expand(N)
            push = (since_push < 1.0).long()
            code = (bw * strides[0] + bd * strides[1] + torch.bucketize(v, vE) * strides[2]
                    + torch.bucketize(mu, muE) * strides[3] + band * strides[4] + push * strides[5])
            expo += torch.bincount(code, minlength=ncell).double() * 0.02
            old = ring[k % LAG].clone() if k >= LAG else code
            ring[k % LAG] = code
            obs, _, dones, _ = venv.step(pol(obs))
            d = robot.data
            vw = d.root_link_lin_vel_w[:, :2]
            jump = (vw - prev_v).norm(dim=-1)
            prev_v = vw.clone()
            since_push = torch.where(jump > 0.25, torch.zeros_like(since_push), since_push + 0.02)
            fell = env.termination_manager.get_term("fell_over").bool() & dones.bool()
            if fell.any():
                falls += torch.bincount(old[fell], minlength=ncell).double()
                nfall += int(fell.sum())
            if dones.any():
                since_push[dones.bool()] = 99.0
            if k % 500 == 0:
                print(f"step {k}/{T}: falls {nfall}, falls per env-min {nfall / max(expo.sum().item() / 60, 1e-9):.2f}",
                      flush=True)
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "budget.npz", expo=expo.cpu().numpy().reshape(SHAPE), falls=falls.cpu().numpy().reshape(SHAPE),
             meta=json.dumps({"ckpt": A.ckpt, "state": A.state, "rho_band": st["rho_band"], "N": N,
                              "seconds": A.seconds, "push": not A.no_push, "balance": A.balance}))
    print(f"wrote {out / 'budget.npz'}: {nfall} falls", flush=True)


def analyse(paths, md):
    import numpy as np
    L = []
    for p in paths:
        z = np.load(p)
        E, Fa = z["expo"] / 60.0, z["falls"]                                # env-minutes, falls
        meta = json.loads(str(z["meta"]))
        tot_r = Fa.sum() / E.sum()
        L.append(f"## {Path(p).parent.name} ({Path(meta['ckpt']).parent.name}/{Path(meta['ckpt']).name}, push "
                 f"{'on' if meta['push'] else 'off'}; levels {meta['rho_band']})\n")
        L.append(f"{Fa.sum():.0f} falls in {E.sum():.0f} env-minutes = **{tot_r:.2f} falls per env-minute**.\n")

        def table(axis, names, title):
            keep = tuple(i for i in range(6) if i != axis)
            e, f = E.sum(keep), Fa.sum(keep)
            L.append(f"| {title} | share of time | share of falls | falls per env-min |")
            L.append("|---|---|---|---|")
            for i, n in enumerate(names):
                if e[i] <= 0:
                    continue
                L.append(f"| {n} | {100 * e[i] / e.sum():.1f} % | {100 * f[i] / max(f.sum(), 1):.1f} % | "
                         f"{f[i] / e[i]:.2f} |")
            L.append("")
        table(0, FW_NAMES, "force / walking (one-foot) limit")
        table(1, FW_NAMES, "force / standing limit (what training scales)")
        table(2, V_NAMES, "commanded speed (m/s)")
        table(3, MU_NAMES, "foot friction")
        table(4, BAND, "force direction")
        table(5, ["no", "yes"], "push in the last 1 s")
        # joint: feasibility x speed
        e2, f2 = E.sum((1, 3, 4, 5)), Fa.sum((1, 3, 4, 5))
        L.append("Falls per env-minute by force / walking limit (rows) and commanded speed (columns):\n")
        L.append("| | " + " | ".join(V_NAMES) + " |")
        L.append("|---|" + "---|" * len(V_NAMES))
        for i, n in enumerate(FW_NAMES):
            if e2[i].sum() <= 0:
                continue
            L.append(f"| {n} | " + " | ".join(f"{f2[i, j] / e2[i, j]:.2f}" if e2[i, j] > 1 else "–"
                                               for j in range(len(V_NAMES))) + " |")
        L.append("")
        e3, f3 = E.sum((1, 2, 4, 5)), Fa.sum((1, 2, 4, 5))
        L.append("Falls per env-minute by force / walking limit (rows) and foot friction (columns):\n")
        L.append("| | " + " | ".join(MU_NAMES) + " |")
        L.append("|---|" + "---|" * len(MU_NAMES))
        for i, n in enumerate(FW_NAMES):
            if e3[i].sum() <= 0:
                continue
            L.append(f"| {n} | " + " | ".join(f"{f3[i, j] / e3[i, j]:.2f}" if e3[i, j] > 1 else "–"
                                               for j in range(len(MU_NAMES))) + " |")
        L.append("")
        over = E[6:].sum()
        fo = Fa[6:].sum()
        L.append(f"- Above the walking static limit (force / one-foot limit > 1): {100 * over / E.sum():.1f} % of the "
                 f"time, {100 * fo / max(Fa.sum(), 1):.1f} % of the falls. Fall rate without those moments: "
                 f"{(Fa.sum() - fo) / max(E.sum() - over, 1e-9):.2f} per env-minute.")
        fast = E[:, :, 3].sum()
        L.append(f"- Commanded speed > 0.7 m/s: {100 * fast / E.sum():.1f} % of the time, "
                 f"{100 * Fa[:, :, 3].sum() / max(Fa.sum(), 1):.1f} % of the falls.")
        nf = E[0].sum()
        L.append(f"- No load at all: {Fa[0].sum() / max(nf, 1e-9):.2f} falls per env-minute "
                 f"({100 * nf / E.sum():.0f} % of the time).\n")
    txt = "\n".join(L)
    print(txt)
    if md:
        Path(md).parent.mkdir(parents=True, exist_ok=True)
        Path(md).write_text("# Fall budget in the training distribution\n\n" + txt)


if __name__ == "__main__":
    if A.analyse:
        analyse(A.analyse, A.md)
    else:
        run()
