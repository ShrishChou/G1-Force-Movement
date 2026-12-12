"""Balance terms for the palm-force walker, second Stage-1 run (docs/EXPERIMENT_LOG.md §8.6). CARRY_PALM_BALANCE=1.

Hand forces move the point where the feet must push (the ZMP). Murooka et al. (arXiv 2505.24116) give it in closed
form for quasi-static motion: with robot mass M (payload included), CoM c and forces f_h ON the hands at p_h,

    kappa = 1 - sum_h f_hz / (M g)
    gamma = sum_h [ (p_hz) f_hxy - (p_hxy - c_xy) f_hz ] / (M g)        (positions relative to the CoM; ground z = 0)
    ZMP_static - c_xy = gamma / kappa

and the force-aware divergent component of motion (capture point) is xi_f - c_xy = ((xi - c_xy) + gamma) / kappa,
xi = c_xy + v_xy / omega, omega = sqrt(g / c_z).  HULK (arXiv 2610.08970) keeps xi_f inside the support during
training; here the CoM velocity is taken relative to the commanded velocity, so walking at the commanded speed is
not penalised but being dragged (the failure in §8.4) is.

Terms:
  balance_obs            actor + critic: [2 (kappa - 1), 5 (ZMP_static - feet midpoint)_xy] in the heading frame
  balance_privileged     critic only: CoM - pelvis (3), CoM velocity (3), xi_f - nearest support point (2),
                         foot friction (1), payload per hand / 10 kg (1)
  capture_point_support  reward: 1 - exp(-max(d - margin, 0)^2 / std^2), d = distance of xi_f from the support
                         (segment between the feet in contact); use with a negative weight
  foot_slip_any          reward: sum over feet in contact of |v_foot,xy|^2, at every command (the stock term is off
                         below a 0.1 command, i.e. never while standing); use with a negative weight
"""
from __future__ import annotations

import torch

G = 9.81
FEET_SITES = ("left_foot", "right_foot")
CONTACT_SENSOR = "feet_ground_contact"


def _cache(env) -> dict:
    c = getattr(env, "_palm_balance_cache", None)
    if c is None:
        import mujoco
        robot = env.scene["robot"]
        mjm = env.sim.mj_model
        ids = robot.indexing.body_ids
        c = {"body_ids": ids if isinstance(ids, torch.Tensor) else torch.as_tensor(ids, device=env.device)}
        names = [n for n in robot.site_names] if hasattr(robot, "site_names") else None
        c["feet"] = [names.index(s) for s in FEET_SITES] if names else None
        g = []
        for side in ("left", "right"):
            i = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{side}_foot1_collision")
            g.append(i)
        c["foot_geoms"] = g
        env._palm_balance_cache = c
    return c


def _heading(env):
    from humanoid_carry_mjlab.mdp.palm_wrench import _yaw_rot
    return _yaw_rot(env.scene["robot"].data.root_link_quat_w)           # (N, 3, 3), heading -> world


def _to_h(R, v_w):
    """World xy(z) vector(s) into the heading frame. v_w (N, 2) or (N, 3)."""
    if v_w.shape[-1] == 2:
        v_w = torch.cat([v_w, torch.zeros_like(v_w[..., :1])], -1)
        return torch.einsum("nji,nj->ni", R, v_w)[..., :2]
    return torch.einsum("nji,nj->ni", R, v_w)


def balance_state(env, actor: bool = False) -> dict:
    """CoM, kappa, gamma, static ZMP, force-aware capture point and the support set, all world frame."""
    # not cached: rewards (before resets) and observations (after resets) see different states in the same step
    c = _cache(env)
    robot = env.scene["robot"]
    sim = env.sim
    bm = sim.model.body_mass
    bm = bm.unsqueeze(0) if bm.dim() == 1 else bm
    m = bm[:, c["body_ids"]].expand(env.num_envs, -1)                    # (N, B), payload included
    M = m.sum(-1)
    com = (m.unsqueeze(-1) * robot.data.body_com_pos_w).sum(1) / M.unsqueeze(-1)
    vcom = (m.unsqueeze(-1) * robot.data.body_com_lin_vel_w).sum(1) / M.unsqueeze(-1)
    pw = getattr(env, "_palm_wrench", None)
    gam = torch.zeros(env.num_envs, 2, device=env.device)
    fz = torch.zeros(env.num_envs, device=env.device)
    if pw is not None:
        for h in range(2):
            F = pw.force_w[:, h] * getattr(env, "_force_obs_gain", 1.0)   # eval hook: 0 = force-blind
            fa = getattr(env, "_actor_force_h", None) if actor else None
            if fa is not None:                                   # the actor's sensed force (sensing experiments);
                Rh = _heading(env)                               # it already includes a carried mass's weight
                F = torch.einsum("nij,nj->ni", Rh, fa[:, h])
                kg = getattr(env, "_palm_mass_kg", None)
                if kg is not None:                               # ... which force_w does not (that mass is in M)
                    fr = getattr(env, "_palm_mass_frac", None)
                    F = F.clone()
                    F[:, 2] += 9.81 * kg[:, h] * (fr if fr is not None else 1.0)
            p = sim.data.site_xpos[:, pw._site[h]]
            gam += p[:, 2:3] * F[:, :2] - (p[:, :2] - com[:, :2]) * F[:, 2:3]
            fz += F[:, 2]
    Mg = M * G
    kappa = (1.0 - fz / Mg).clamp(0.2, 3.0)
    gam = gam / Mg.unsqueeze(-1)
    zmp = com[:, :2] + gam / kappa.unsqueeze(-1)
    omega = torch.sqrt(G / com[:, 2].clamp(min=0.3))
    cmd = env.command_manager.get_command("twist")[:, :2]
    R = _heading(env)
    v_cmd_w = torch.einsum("nij,nj->ni", R[:, :2, :2], cmd)
    xi_rel = (vcom[:, :2] - v_cmd_w) / omega.unsqueeze(-1)
    xi_f = com[:, :2] + (xi_rel + gam) / kappa.unsqueeze(-1)
    feet = robot.data.site_pos_w[:, c["feet"], :2] if c["feet"] is not None else None
    contact = (env.scene[CONTACT_SENSOR].data.found > 0)                   # (N, 2), left, right
    return {"com": com, "vcom": vcom, "M": M, "kappa": kappa, "gamma": gam, "zmp": zmp, "xi_f": xi_f,
          "feet": feet, "contact": contact, "R": R}


def _dist_to_support(pt, feet, contact):
    """Distance from pt (N, 2) to the support: segment between both feet, the one foot in contact, or (flight)
    the segment. Returns (distance, nearest point)."""
    a, b = feet[:, 0], feet[:, 1]
    ab = b - a
    t = ((pt - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)
    t = t.clamp(0, 1)
    only_l = contact[:, 0] & ~contact[:, 1]
    only_r = contact[:, 1] & ~contact[:, 0]
    t = torch.where(only_l, torch.zeros_like(t), torch.where(only_r, torch.ones_like(t), t))
    q = a + t.unsqueeze(-1) * ab
    return (pt - q).norm(dim=-1), q


def balance_obs(env) -> torch.Tensor:
    st = balance_state(env, actor=True)
    mid = st["feet"].mean(1)
    d = _to_h(st["R"], st["zmp"] - mid)
    return torch.cat([2.0 * (st["kappa"] - 1.0).unsqueeze(-1), 5.0 * d], -1).clamp(-5, 5).nan_to_num()


def balance_privileged(env) -> torch.Tensor:
    st = balance_state(env)
    robot = env.scene["robot"]
    R = st["R"]
    com_rel = _to_h(R, st["com"] - robot.data.root_link_pos_w)
    vcom = _to_h(R, st["vcom"])
    _, q = _dist_to_support(st["xi_f"], st["feet"], st["contact"])
    xi_off = _to_h(R, st["xi_f"] - q)
    gf = env.sim.model.geom_friction
    gf = gf.unsqueeze(0) if gf.dim() == 2 else gf
    mu = gf[:, _cache(env)["foot_geoms"][0], 0].expand(env.num_envs).unsqueeze(-1)
    kg = getattr(env, "_palm_mass_kg", None)
    kg = kg.mean(-1, keepdim=True) if kg is not None else torch.zeros(env.num_envs, 1, device=env.device)
    fr = getattr(env, "_palm_mass_frac", None)           # CARRY_PALM_RATE: the part of the mass carried so far
    if fr is not None:
        kg = kg * fr.unsqueeze(-1)
    out = torch.cat([5.0 * com_rel, vcom, 5.0 * xi_off, mu, kg / 10.0], -1)
    return out.clamp(-10, 10).nan_to_num()


def capture_point_support(env, margin: float = 0.05, std: float = 0.10) -> torch.Tensor:
    st = balance_state(env)
    d, _ = _dist_to_support(st["xi_f"], st["feet"], st["contact"])
    x = (d - margin).clamp(min=0.0)
    r = 1.0 - torch.exp(-(x * x) / (std * std))
    fresh = env.episode_length_buf <= 1
    r = torch.where(fresh, torch.zeros_like(r), r).nan_to_num()
    env.extras.setdefault("log", {})["Metrics/xi_f_outside_support_m"] = x.mean()
    return r


def foot_slip_any(env) -> torch.Tensor:
    c = _cache(env)
    robot = env.scene["robot"]
    v = robot.data.site_lin_vel_w[:, c["feet"], :2].norm(dim=-1)
    contact = (env.scene[CONTACT_SENSOR].data.found > 0).float()
    return ((v * v) * contact).sum(-1)


__all__ = ["balance_state", "balance_obs", "balance_privileged", "capture_point_support", "foot_slip_any"]
