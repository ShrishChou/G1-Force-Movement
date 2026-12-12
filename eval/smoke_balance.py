#!/usr/bin/env python
"""Sanity check of mdp/palm_balance.py (EXPERIMENT_LOG §8.6): robot held at its default pose (zero actions), known
forces on both palms; prints the balance observation and compares it with the closed-form shift 2 h F / (M g)."""
import os
import sys
from pathlib import Path

os.environ.update({"CARRY_OBS_HISTORY": "1", "CARRY_HAND_POSE_RAW_WEIGHT": "0", "CARRY_UNCAPPED": "1",
                   "CARRY_PALM_WRENCH": "1", "CARRY_PALM_WRENCH_OBS": "1", "CARRY_PALM_WRENCH_SCHEDULE": "0",
                   "CARRY_PALM_BALANCE": "1", "CARRY_PALM_V2": "1"})
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402


def main():
    import humanoid_carry_mjlab.registry  # noqa: F401
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from humanoid_carry_mjlab.mdp import palm_balance as pb

    cfg = load_env_cfg("Humanoid-ForceReactive-Flat-Unitree-G1", play=True)
    cfg.scene.num_envs = 4
    cfg.events.pop("push_robot", None)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    print("actor obs terms:", list(env.observation_manager.active_terms["actor"])[-3:])
    print("obs dims:", {k: v for k, v in env.observation_manager.group_obs_dim.items()})
    act = env.action_manager.get_term("joint_pos")
    env.reset()
    F = torch.zeros(4, 2, 3, device=env.device)
    F[1, :, 0] = 30.0      # pulled forward 30 N per hand
    F[2, :, 2] = -30.0     # 30 N down per hand
    F[3, :, 1] = 30.0      # pulled left
    a = torch.zeros(4, env.action_manager.total_action_dim, device=env.device)
    with torch.inference_mode():
        env.command_manager.get_term("twist").vel_command_b[:] = 0.0
        for k in range(10):
            act.set_force_h(F * min(1.0, k / 5))
            env.step(a)
        st = pb.balance_state(env)
        o = pb.balance_obs(env)
        pr = pb.balance_privileged(env)
        cp = pb.capture_point_support(env)
        sl = pb.foot_slip_any(env)
    hz = env.sim.data.site_xpos[:, act._site[0], 2]
    for i, lab in enumerate(("none", "fwd 30", "down 30", "left 30")):
        print(f"{lab:8s} M={float(st['M'][i]):.1f} kappa={float(st['kappa'][i]):.3f} gamma={st['gamma'][i].tolist()} "
              f"hand_z={float(hz[i]):.2f} expect_shift={2 * float(hz[i]) * 30 / (float(st['M'][i]) * 9.81):.3f}")
        print(f"         obs={[round(x, 3) for x in o[i].tolist()]} priv={[round(x, 2) for x in pr[i].tolist()]} "
              f"cp_pen={float(cp[i]):.3f} slip={float(sl[i]):.4f} contact={st['contact'][i].tolist()}")
    assert torch.isfinite(o).all() and torch.isfinite(pr).all()
    print("SMOKE_BALANCE_OK")


if __name__ == "__main__":
    main()
