"""Interaction history for the actor (CARRY_INTERACTION_HISTORY=1, EXPERIMENT_LOG §12, run H0).

Five past snapshots, 0.08-0.40 s back (CARRY_HISTORY_OFFSETS, policy steps at 50 Hz, default 4,8,12,16,20), of:
joint positions (minus default) and velocities (x 0.05), previous actions, palm forces (/50 N) and torques (/5 N m),
hand position errors (m) and orientation errors, base angular velocity (x 0.25), gravity direction and the velocity
command. Appended LAST to the actor observation, so a history-free checkpoint warm-starts with these inputs
zero-weighted (the runner's prefix copy + zero-padded tail); the current step's values are already in the existing
terms, so only the past is added. Lets the policy tell apart situations with the same instantaneous force (a cart
starting to roll vs a wall, a spring vs a mass) from how the force responded to its own motion.
"""
from __future__ import annotations

import os

import torch

OFFSETS = tuple(int(x) for x in os.environ.get("CARRY_HISTORY_OFFSETS", "4,8,12,16,20").split(","))
DEPTH = max(OFFSETS) + 1


def _snapshot(env) -> torch.Tensor:
    from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE
    from humanoid_carry_mjlab.mdp import observations as O
    from humanoid_carry_mjlab.mdp import palm_wrench as PW
    robot = env.scene["robot"]
    d = robot.data
    N = env.num_envs
    parts = [d.joint_pos - d.default_joint_pos, 0.05 * d.joint_vel, env.action_manager.action,
             PW.palm_force_obs(env) / 50.0, PW.palm_torque_obs(env) / 5.0,
             O.hand_tracking_error_left(env, site_name=LEFT_HAND_SITE),
             O.hand_tracking_error_right(env, site_name=RIGHT_HAND_SITE)]
    st = getattr(env, "_hand_orient", None)
    if st is not None:
        from humanoid_carry_mjlab.mdp import hand_orient as HO
        parts.append(HO.orient_error_obs(env))
    else:
        parts.append(torch.zeros(N, 12, device=env.device))
    parts += [0.25 * d.root_link_ang_vel_b, d.projected_gravity_b, env.command_manager.get_command("twist")[:, :3]]
    return torch.nan_to_num(torch.cat(parts, -1)).clamp(-20.0, 20.0)


def interaction_history(env) -> torch.Tensor:
    """(N, len(OFFSETS) x D). Pushed once per policy step (guarded by the step counter); an env whose episode just
    started has its whole buffer filled with its current snapshot."""
    x = _snapshot(env)
    buf = getattr(env, "_ihist", None)
    if buf is None or buf.shape[1] != x.shape[1]:
        buf = x.unsqueeze(0).repeat(DEPTH, 1, 1)                  # (DEPTH, N, D), slot 0 = newest
        env._ihist, env._ihist_step = buf, -1
    step = int(getattr(env, "common_step_counter", 0))
    if step != env._ihist_step:
        env._ihist = torch.roll(env._ihist, 1, dims=0)
        env._ihist[0] = x
        env._ihist_step = step
    fresh = env.episode_length_buf <= 1
    if bool(fresh.any()):
        env._ihist[:, fresh] = x[fresh].unsqueeze(0)
    return torch.cat([env._ihist[k] for k in OFFSETS], -1)
