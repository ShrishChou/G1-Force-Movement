"""Training-load statistics (EXPERIMENT_LOG §14): are prescribed, changing and mechanical training loads comparable?
Runs a walker in its own training load stream (palm-wrench schedule ON, its final curriculum state restored via
CARRY_PALM_STATE_FILE, its CARRY_* switches exported by the caller), 512 robots for 30 s, walking 0.3 m/s in a random
heading redrawn every 4 s, and records the load actually applied: per-hand force magnitude, force rate, net moment
about the whole-body CoM, falls per robot-minute, and the fraction of time any upper motor is at its limit.
Play-mode environment: no pushes and no carried-mass episodes (those are identical across the compared runs).

    CARRY_PALM_STATE_FILE=logs/.../<run>.palm_state.json python eval/force_stats.py --ckpt <model.pt> --out <json>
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
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--seconds", type=float, default=30.0)
A = ap.parse_args()
os.environ.update({"CARRY_UNCAPPED": "1", "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_SCHEDULE": "1",
                   "CARRY_PALM_WRENCH_FF": os.environ.get("CARRY_PALM_WRENCH_FF", "1"), "CARRY_PALM_WRENCH_OBS": "1"})
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_eval as be  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    t0 = time.time()
    env, venv, runner = be.build(A.ckpt, A.n, 99, video=False)
    rig = be.Rig(env)
    policy = be.load_policy(runner, A.ckpt)
    act = env.action_manager.get_term("joint_pos")
    dev, N = env.device, A.n
    cond = be.Cond(name="stats", twist=(0.3, 0.0, 0.0), standing_flag=False, hand_left=(0.275, 0.15, 0.20),
                   hand_right=(0.275, -0.15, 0.20), load_onset_s=1e9)
    LIMV = act._lim_v
    up = act._upper_dofs
    venv.reset()
    rig.pin(cond, 0.0)
    obs = venv.get_observations()
    T = int(round(A.seconds / be.STEP_DT))
    mags, rates, moms, sat = [], [], [], []
    falls = 0
    prevF = None
    head = torch.rand(N, device=dev) * 2 * math.pi
    with torch.inference_mode():
        for k in range(T):
            t = k * be.STEP_DT
            if k % int(4.0 / be.STEP_DT) == 0:
                head = torch.rand(N, device=dev) * 2 * math.pi
            rig.pin(cond, t)
            rig.twist.vel_command_b[:, :2] = 0.3 * torch.stack([torch.cos(head), torch.sin(head)], -1)
            rig.twist.is_standing_env[:] = False
            obs, _, dones, _ = venv.step(policy(obs))
            falls += int(dones.sum())
            F = act.force_h.clone()                                   # (N, 2, 3) heading frame, as applied
            mags.append(F.norm(dim=-1).flatten().cpu())
            if prevF is not None:
                rates.append(((F - prevF).norm(dim=-1) / be.STEP_DT).flatten().cpu())
            prevF = F
            d = rig.robot.data
            mass = env.sim.model.body_mass[:, rig.body_gids]
            com = (d.body_com_pose_w[..., :3] * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)
            p = env.sim.data.site_xpos[:, act._site]
            Fw = act.force_w
            M = torch.cross(p - com.unsqueeze(1), Fw, dim=-1).sum(1).norm(dim=-1)
            moms.append(M.cpu())
            tq = (env.sim.data.qfrc_actuator[:, up] + env.sim.data.qfrc_applied[:, up]).abs() / LIMV[up]
            sat.append((tq >= 0.99).any(-1).float().cpu())
    mags, rates, moms, sat = (torch.cat(x).numpy() for x in (mags, rates, moms, sat))
    loaded = mags > 1.0
    pct = lambda a: {f"p{q}": float(np.percentile(a, q)) for q in (50, 90, 99)} if a.size else {}  # noqa: E731
    out = {"ckpt": A.ckpt, "env": {k: v for k, v in os.environ.items() if k.startswith("CARRY_")},
           "loaded_fraction": float(loaded.mean()), "force_N_when_loaded": pct(mags[loaded]),
           "force_rate_Nps": pct(rates[rates > 1e-3]), "net_moment_Nm": pct(moms),
           "falls_per_robot_minute": falls / (N * A.seconds / 60), "upper_motor_saturation_fraction": float(sat.mean()),
           "wall_s": time.time() - t0}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(A.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
