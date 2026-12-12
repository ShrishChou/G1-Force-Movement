#!/usr/bin/env python
"""Debug: build the s2w TRAINING env, step it with the warm-start policy, report the first NaN (obs term / state)."""
import os
import sys
from pathlib import Path

for k, v in {"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1", "CARRY_PALM_WRENCH": "1",
             "CARRY_PALM_WRENCH_OBS": "1", "CARRY_VEL_CURRICULUM_STEP": "1000000000",
             "CARRY_PALM_WRENCH_TABLE": str(Path(__file__).resolve().parents[1] / "analysis/results/wholebody_limits/limit_carry_double.npz"),
             "MUJOCO_GL": "egl"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402
import humanoid_carry_mjlab.registry  # noqa: E402,F401
import mjlab.tasks  # noqa: E402,F401
from dataclasses import asdict  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

task = "Humanoid-ForceReactive-Flat-Unitree-G1"
cfg = load_env_cfg(task, play=False)
cfg.scene.num_envs = 256
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
agent = load_rl_cfg(task)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(task)(venv, asdict(agent), device="cuda:0")
runner.load(sys.argv[1], load_cfg={"actor": True}, strict=False, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")
obs = venv.get_observations()
om = env.observation_manager
act = env.action_manager.get_term("joint_pos")


def report(tag):
    bad = []
    for g in ("actor", "critic"):
        for name, term in zip(om.active_terms[g], om._group_obs_term_cfgs[g]):
            v = term.func(env, **term.params)
            if not torch.isfinite(v).all():
                bad.append(f"{g}/{name} ({int((~torch.isfinite(v)).any(-1).sum())} envs)")
    d = env.sim.data
    st = {k: int((~torch.isfinite(getattr(d, k))).reshape(env.num_envs, -1).any(-1).sum())
          for k in ("qpos", "qvel", "qfrc_applied", "qfrc_bias", "xfrc_applied", "xaxis", "xanchor")}
    print(tag, "bad obs:", bad, "| nonfinite envs:", st, "| force_h:", int((~torch.isfinite(act.force_h)).any(-1).any(-1).sum()), flush=True)
    return bool(bad) or any(st.values())


report("init")
with torch.inference_mode():
    for k in range(300):
        a = pol(obs)
        obs, r, d, _ = venv.step(a)
        o = obs["actor"] if isinstance(obs, dict) or hasattr(obs, "keys") else obs
        if not torch.isfinite(o).all() or k % 50 == 0:
            if report(f"step {k}") and not torch.isfinite(o).all():
                break
print("done", flush=True)
