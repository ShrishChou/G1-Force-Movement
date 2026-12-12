"""Hand orientation targets (CARRY_HAND_ORIENT=1, EXPERIMENT_LOG §10): each hand gets a commanded palm orientation as
well as its position, to be held under the palm wrench. The policy is trained on force fields only; real objects are
evaluation (eval/tasks_sim.py commands the orientation a task needs: palms up under a box or tray, palms down over a
trolley bar, palms facing each other on the sides of a box).

Target per hand: palm normal n and finger axis f, unit vectors in the HEADING frame (yaw only: x forward, y left,
z up), so "palms up" means up with respect to gravity however the pelvis pitches. Hand frame (wrist_yaw_link): fingers
+x; palm normal -y on the left hand, +y on the right (the collision capsule's tip bends toward the palm).

Sampling (reset and every U(t_lo, t_hi) s): a canonical grip, then a random tilt of up to CARRY_HAND_ORIENT_CONE deg:
  inward   (sides of a box)       n_L = -y, n_R = +y, f = +x     p = 0.30
  up       (under a box / tray)   n = +z,             f = +x     p = 0.30
  down     (over a bar)           n = -z,             f = +x     p = 0.25
  forward  (pushing a surface)    n = +x,             f = +z     p = 0.15
"""
from __future__ import annotations

import math
import os

import torch

GRIPS = {  # name: (n_left, n_right, f)
    "inward": ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    "up": ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "down": ((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
    "forward": ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}
GRIP_NAMES = tuple(GRIPS)
GRIP_P = tuple(float(x) for x in os.environ.get("CARRY_HAND_ORIENT_P", "0.30,0.30,0.25,0.15").split(","))
CONE = math.radians(float(os.environ.get("CARRY_HAND_ORIENT_CONE", "25")))
T_RESAMPLE = tuple(float(x) for x in os.environ.get("CARRY_HAND_ORIENT_T", "4,10").split(","))
PALM_LOCAL = ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
FINGER_LOCAL = (1.0, 0.0, 0.0)


def _state(env):
    st = getattr(env, "_hand_orient", None)
    if st is None:
        N, dev = env.num_envs, env.device
        st = {"n": torch.zeros(N, 2, 3, device=dev), "f": torch.zeros(N, 2, 3, device=dev),
              "grip": torch.zeros(N, dtype=torch.long, device=dev), "timer": torch.zeros(N, device=dev),
              "next": torch.zeros(N, device=dev), "fixed": False}
        st["n"][:, 0, 1] = -1.0
        st["n"][:, 1, 1] = 1.0
        st["f"][..., 0] = 1.0
        env._hand_orient = st
        _cache(env)
    return st


def _cache(env):
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(("left_wrist_yaw_link", "right_wrist_yaw_link"), preserve_order=True)
    env._hand_orient["bodies"] = list(ids)


def _rand_rot(n: int, cone: float, dev) -> torch.Tensor:
    """Random rotations (axis uniform, angle U(0, cone)) as (n, 3, 3)."""
    ax = torch.randn(n, 3, device=dev)
    ax = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    th = torch.rand(n, device=dev) * cone
    K = torch.zeros(n, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(th).view(n, 1, 1), torch.cos(th).view(n, 1, 1)
    return torch.eye(3, device=dev).expand(n, 3, 3) + s * K + (1 - c) * (K @ K)


def sample(env, env_ids: torch.Tensor, grip: str | None = None, cone: float | None = None) -> None:
    """Draw new targets for env_ids (or set a named grip, eval)."""
    st = _state(env)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device
    if grip is None:
        k = torch.multinomial(torch.tensor(GRIP_P, device=dev), n, replacement=True)
    else:
        k = torch.full((n,), GRIP_NAMES.index(grip), dtype=torch.long, device=dev)
    tab = torch.tensor([[GRIPS[g][0], GRIPS[g][1], GRIPS[g][2]] for g in GRIP_NAMES], device=dev)   # (G, 3, 3)
    nl, nr, f = tab[k, 0], tab[k, 1], tab[k, 2]
    R = _rand_rot(n, CONE if cone is None else cone, dev)     # same tilt for both hands (one object)
    st["n"][env_ids, 0] = torch.einsum("nij,nj->ni", R, nl)
    st["n"][env_ids, 1] = torch.einsum("nij,nj->ni", R, nr)
    fr = torch.einsum("nij,nj->ni", R, f)
    st["f"][env_ids, 0] = fr
    st["f"][env_ids, 1] = fr
    st["grip"][env_ids] = k
    st["timer"][env_ids] = 0.0
    st["next"][env_ids] = T_RESAMPLE[0] + (T_RESAMPLE[1] - T_RESAMPLE[0]) * torch.rand(n, device=dev)


def set_targets(env, n: torch.Tensor, f: torch.Tensor) -> None:
    """Eval hook: targets (N, 2, 3) palm normals and finger axes in the heading frame; stops resampling."""
    st = _state(env)
    st["n"][:] = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    st["f"][:] = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    st["fixed"] = True


def _yaw_quat_inv_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors v (N, ..., 3) into the heading frame of root quat q (N, 4) (w, x, y, z)."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    shape = (-1,) + (1,) * (v.dim() - 2)
    c, s = c.view(shape), s.view(shape)
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def hand_axes_h(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Current palm normals and finger axes (N, 2, 3) in the heading frame."""
    from mjlab.utils.lab_api.math import quat_apply
    st = _state(env)
    robot = env.scene["robot"]
    q = robot.data.body_link_quat_w[:, st["bodies"]]                      # (N, 2, 4)
    N = q.shape[0]
    pl = torch.tensor(PALM_LOCAL, device=env.device).unsqueeze(0).expand(N, 2, 3)
    fl = torch.tensor(FINGER_LOCAL, device=env.device).view(1, 1, 3).expand(N, 2, 3)
    nw = quat_apply(q.reshape(-1, 4), pl.reshape(-1, 3)).view(N, 2, 3)
    fw = quat_apply(q.reshape(-1, 4), fl.reshape(-1, 3)).view(N, 2, 3)
    rq = robot.data.root_link_quat_w
    return _yaw_quat_inv_apply(rq, nw), _yaw_quat_inv_apply(rq, fw)


def angle_errors(env) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, 2) angles (rad) between current and target palm normal, and finger axis."""
    st = _state(env)
    n, f = hand_axes_h(env)
    en = torch.acos((n * st["n"]).sum(-1).clamp(-1.0, 1.0))
    ef = torch.acos((f * st["f"]).sum(-1).clamp(-1.0, 1.0))
    return en, ef


# ------------------------------------------------------------------------------------------------- events
def orient_reset(env, env_ids, **_):
    st = _state(env)
    if st["fixed"]:
        return
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sample(env, env_ids)


def orient_interval(env, env_ids, **_):
    """Interval event (mjlab per-env timers, U(CARRY_HAND_ORIENT_T) s): new targets for env_ids."""
    st = _state(env)
    if st["fixed"] or env_ids is None:
        return
    sample(env, env_ids)


def orient_play(env, env_ids, grip: str = "inward", **_):
    """Play/eval: a fixed named grip, no tilt (scripts may override with set_targets)."""
    st = _state(env)
    if st["fixed"]:
        return
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sample(env, env_ids, grip=grip, cone=0.0)


# ------------------------------------------------------------------------------------------------- observation
def orient_target_obs(env) -> torch.Tensor:
    """(N, 12): both hands' target palm normal and finger axis, heading frame."""
    st = _state(env)
    return torch.cat([st["n"], st["f"]], -1).reshape(env.num_envs, 12)


def orient_error_obs(env) -> torch.Tensor:
    """(N, 12): target minus current palm normal and finger axis (heading frame): the direction to rotate."""
    st = _state(env)
    n, f = hand_axes_h(env)
    return torch.cat([st["n"] - n, st["f"] - f], -1).reshape(env.num_envs, 12)


# ------------------------------------------------------------------------------------------------- rewards
def track_hand_orientation(env, std: float = 0.3, finger_weight: float = 0.5) -> torch.Tensor:
    """mean over hands of exp(-(e_n^2 + w e_f^2) / std^2)."""
    en, ef = angle_errors(env)
    return torch.exp(-(en ** 2 + finger_weight * ef ** 2) / std ** 2).mean(-1)


def palm_angular_steady(env, std: float = 1.0) -> torch.Tensor:
    """exp(-|w_rel|^2 / std^2) of the hands' angular velocity relative to the pelvis (mean over hands): the palm
    orientation should not wobble while walking under load."""
    st = _state(env)
    robot = env.scene["robot"]
    w = robot.data.body_link_ang_vel_w[:, st["bodies"]] - robot.data.root_link_ang_vel_w.unsqueeze(1)
    return torch.exp(-(w ** 2).sum(-1) / std ** 2).mean(-1)


def orientation_metrics(env) -> dict:
    en, ef = angle_errors(env)
    return {"palm_err_deg": float(torch.rad2deg(en).mean()), "finger_err_deg": float(torch.rad2deg(ef).mean())}
