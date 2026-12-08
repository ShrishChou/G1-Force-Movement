#!/usr/bin/env python
"""Why did the fall-gated curriculum stall? Measure the gate's own statistic under alternative
hand-force distributions.

Runs a trained force-aware checkpoint in the TRAINING env (play=False: pushes, DR, 20 s episodes)
at a FIXED curriculum scale and reports the fall fraction of episode ends — exactly what the
gate compares against 0.10 (advance) / 0.25 (retreat) — under:
  head      HEAD sampling: direction uniform on the sphere, carry split f~U(0.3,0.7)
  down      task-shaped directions (carry -> -z world, push -> -x heading), HEAD split
  sym       sphere directions, both hands get the mean magnitude (v7 had only +-5 N asymmetry)
  down_sym  both
Actions: training-style Gaussian sampling around the policy mean with the policy's own std
(`--deterministic` for the mean action).

Usage: python eval/curriculum_diag.py --ckpt <model.pt> --out <json> [--scales 0.275,0.5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["CARRY_FORCE_CURRICULUM_MODE"] = "fixed"
os.environ.setdefault("CARRY_OBS_HISTORY", "1")
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import torch  # noqa: E402

MODE = {"dir": "sphere", "sym": False}


def patch_force_field():
    from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime, HandForceFieldCommand
    orig = HandForceFieldCommand._resample_command

    def patched(self, env_ids):
        orig(self, env_ids)
        if len(env_ids) == 0 or (MODE["dir"] == "sphere" and not MODE["sym"]):
            return
        f = self.target_force_b[env_ids]                      # (n, 2, 3)
        mag = torch.norm(f, dim=-1, keepdim=True)              # (n, 2, 1)
        direction = f / mag.clamp(min=1e-6)
        if MODE["dir"] == "down":
            carry = (self.regime[env_ids] == int(DisturbanceRegime.CARRY)).view(-1, 1, 1)
            down = torch.tensor([0.0, 0.0, -1.0], device=f.device).expand_as(f)
            back = torch.tensor([-1.0, 0.0, 0.0], device=f.device).expand_as(f)
            direction = torch.where(carry, down, back)
        if MODE["sym"]:
            both = (mag > 1e-6).all(dim=1, keepdim=True)
            mag = torch.where(both, mag.mean(dim=1, keepdim=True).expand_as(mag), mag)
        self.target_force_b[env_ids] = direction * mag

    HandForceFieldCommand._resample_command = patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="0.275,0.5")
    ap.add_argument("--modes", default="head,down,sym,down_sym")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    results = []
    for scale in [float(s) for s in a.scales.split(",")]:
        # curriculum scale is read from the cfg at build time in "fixed" mode -> rebuild per scale
        os.environ["CARRY_FORCE_CURRICULUM_START"] = str(scale)
        import humanoid_carry_mjlab.registry  # noqa: F401  (must precede env_cfg_stage2: circular import)
        import humanoid_carry_mjlab.env_cfg_stage2 as s2
        import mjlab.tasks  # noqa: F401
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
        patch_force_field()
        task = "Humanoid-ForceReactive-Flat-Unitree-G1"
        env_cfg = s2.unitree_g1_force_reactive_flat_env_cfg(play=False)
        env_cfg.scene.num_envs = a.num_envs
        env_cfg.seed = a.seed
        agent_cfg = load_rl_cfg(task)
        env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
        venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = load_runner_cls(task)(venv, asdict(agent_cfg), device="cuda:0")
        runner.load(a.ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        dist = runner.alg.get_policy().distribution
        std = (dist.std_param if dist.std_type == "scalar" else dist.log_std_param.exp()).detach().clone().to("cuda:0")
        print("policy action std mean", float(std.mean()), flush=True)
        field = env.command_manager.get_term("hand_disturbance")
        assert abs(field._curriculum_scale() - scale) < 1e-6, field._curriculum_scale()
        for mode in a.modes.split(","):
            MODE["dir"] = "down" if mode.startswith("down") else "sphere"
            MODE["sym"] = mode.endswith("sym")
            torch.manual_seed(a.seed)
            t0 = time.time()
            with torch.inference_mode():
                venv.reset()
                obs = venv.get_observations()
                ends = falls = 0
                fmag = []
                T = int(a.seconds / env.step_dt)
                for k in range(T):
                    act = policy(obs)
                    if not a.deterministic:
                        act = act + std * torch.randn_like(act)
                    obs, _, dones, extras = venv.step(act)
                    d = dones.bool()
                    to = extras.get("time_outs")
                    to = to.bool() if to is not None else torch.zeros_like(d)
                    if k * env.step_dt >= 5.0:                 # skip the reset transient
                        ends += int(d.sum())
                        falls += int((d & ~to).sum())
                    if k % 10 == 0:
                        fmag.append(torch.norm(field.applied_force_b, dim=-1).mean().item())
            r = {"scale": scale, "mode": mode, "episode_ends": ends, "falls": falls,
                 "fall_fraction": falls / max(ends, 1),
                 "falls_per_env_min": falls / a.num_envs / ((a.seconds - 5) / 60),
                 "mean_applied_force_n": sum(fmag) / len(fmag), "stochastic": not a.deterministic,
                 "wall_s": time.time() - t0}
            print(json.dumps(r), flush=True)
            results.append(r)
        env.close()
        del env, venv, runner
        torch.cuda.empty_cache()
    json.dump({"ckpt": a.ckpt, "results": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
