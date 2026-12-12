"""Stance under load (EXPERIMENT_LOG §10): the walker starts every episode standing (zero velocity) while the load
comes on, may move its body to wherever handles the force best, then follows the route.

CARRY_START_STAND="lo,hi": each episode begins with a zero velocity command for U(lo, hi) s (the palm load schedule
starts after its rest, so the first load arrives while standing); then the twist command is resampled as usual.

CARRY_POSE_LOAD_AWARE=1: the default-posture reward (mjlab variable_posture) with
  - walking_threshold 0.1 (mjlab: 0.5 on |v| + |w|; with commands of 0.1-0.4 m/s the walker was held to the standing
    tolerance, 0.05 rad on every joint, i.e. told not to move its legs at carrying speeds), and
  - while standing, a tolerance that opens with the load on the hands: std = std_standing + lam (std_walking -
    std_standing), lam = min(1, load / CARRY_POSE_LOAD_REF N), load = the larger hand's force (palm force + carried
    weight). Unloaded it stands in its default pose; loaded it may crouch, lean and widen its stance.
  The stand_still penalty (squared deviation from the default pose at zero command) fades out the same way.
"""
from __future__ import annotations

import os

import torch
from mjlab.tasks.velocity.mdp.rewards import variable_posture

_s = os.environ.get("CARRY_START_STAND", "")
START_STAND = tuple(float(x) for x in _s.split(",")) if _s else None
LOAD_REF = float(os.environ.get("CARRY_POSE_LOAD_REF", "40"))


def hand_load(env) -> torch.Tensor:
    """(N,) the larger hand's load magnitude (N): scheduled palm force plus the part of a carried mass on so far."""
    pw = getattr(env, "_palm_wrench", None)
    if pw is None:
        return torch.zeros(env.num_envs, device=env.device)
    f = pw.force_h.clone()
    kg = getattr(env, "_palm_mass_kg", None)
    if kg is not None:
        fr = getattr(env, "_palm_mass_frac", None)
        f[..., 2] -= 9.81 * kg * (fr.unsqueeze(-1) if fr is not None else 1.0)
    return f.norm(dim=-1).amax(-1)


class posture_load_aware(variable_posture):
    def __call__(self, env, std_standing, std_walking, std_running, asset_cfg, command_name,
                 walking_threshold: float = 0.1, running_threshold: float = 1.5, load_ref: float = LOAD_REF):
        del std_standing, std_walking, std_running
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        standing = (speed < walking_threshold).float().unsqueeze(1)
        walking = ((speed >= walking_threshold) & (speed < running_threshold)).float().unsqueeze(1)
        running = (speed >= running_threshold).float().unsqueeze(1)
        lam = (hand_load(env) / load_ref).clamp(0.0, 1.0).unsqueeze(1)
        std_stand = self.std_standing + lam * (self.std_walking - self.std_standing)
        std = std_stand * standing + self.std_walking * walking + self.std_running * running
        err = torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - self.default_joint_pos[:, asset_cfg.joint_ids])
        return torch.exp(-torch.mean(err / (std ** 2), dim=1))


def stand_still_load_aware(env, command_name: str, command_threshold: float = 0.1, asset_cfg=None,
                           load_ref: float = LOAD_REF) -> torch.Tensor:
    """g1_base stand_still (squared deviation from the default pose while commanded to stand), faded out with the hand
    load: x (1 - lam). A loaded robot standing still may hold a non-default stance."""
    from g1_base.mdp.rewards import stand_still
    kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
    lam = (hand_load(env) / load_ref).clamp(0.0, 1.0)
    return stand_still(env, command_name, command_threshold, **kw) * (1.0 - lam)


# ------------------------------------------------------------------------------------------------- start standing
def stand_reset(env, env_ids, **_):
    if START_STAND is None:
        return
    if not hasattr(env, "_stand_until"):
        env._stand_until = torch.zeros(env.num_envs, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = START_STAND
    env._stand_until[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)


def stand_step(env, env_ids=None, **_):
    """Every policy step (global interval event): hold the twist command at zero until the env's stand time, then
    resample it once."""
    if START_STAND is None or not hasattr(env, "_stand_until"):
        return
    cmd = env.command_manager.get_term("twist")
    t = env.episode_length_buf.float() * env.step_dt
    hold = t < env._stand_until
    cmd.is_standing_env |= hold
    cmd.vel_command_b[hold] = 0.0
    ended = ((t >= env._stand_until) & (t < env._stand_until + env.step_dt)).nonzero(as_tuple=False).flatten()
    if ended.numel():
        cmd._resample(ended)
