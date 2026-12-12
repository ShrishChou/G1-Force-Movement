"""Net external wrench observation (CARRY_NET_WRENCH=1, EXPERIMENT_LOG §13, run W1).

The same total force can need very different balance: 20 N down on each hand, 40 N on the left only and 40 N on the
right only all push down 40 N, but the moments differ. Appended last to the actor (zero-weighted at warm start), from
the force the actor senses (palm_wrench.actor_view, so the sensing experiments stay honest):
  net force F_L + F_R (/50 N) and net moment about the whole-body CoM, sum (p_i - c) x F_i + tau_i (/20 N m), heading
  frame; their recent change (minus a 0.2 s low-pass); foot contacts; feet relative to the CoM (heading frame, x2 per
  foot); the balance margin (distance of the force-aware capture point from the support, m, x5).
"""
from __future__ import annotations

import torch


def net_wrench_obs(env) -> torch.Tensor:
    from humanoid_carry_mjlab.mdp import palm_balance as PB
    from humanoid_carry_mjlab.mdp import palm_wrench as PW
    N, dev = env.num_envs, env.device
    pw = getattr(env, "_palm_wrench", None)
    if pw is None:
        return torch.zeros(N, 19, device=dev)
    fh = getattr(env, "_actor_force_h", None)
    if fh is None or fh.shape != (N, 2, 3):
        fh = PW.palm_force_obs(env, actor=True).view(N, 2, 3) * 1.0
    th = PW.palm_torque_obs(env, actor=True).view(N, 2, 3)
    st = PB.balance_state(env, actor=True)
    R = st["R"]                                                    # heading rotation (N, 3, 3), world <- heading
    p = env.sim.data.site_xpos[:, pw._site]                        # palms, world
    rel_h = torch.einsum("nji,nhj->nhi", R, p - st["com"].unsqueeze(1))   # palm - CoM, heading frame
    Fn = fh.sum(1)
    Tn = torch.cross(rel_h, fh, dim=-1).sum(1) + th.sum(1)
    x = torch.cat([Fn / 50.0, Tn / 20.0], -1)
    lp = getattr(env, "_nw_lp", None)
    step = int(getattr(env, "common_step_counter", 0))
    if lp is None or lp.shape != x.shape:
        env._nw_lp, env._nw_step = x.clone(), step
    elif step != env._nw_step:
        env._nw_lp = env._nw_lp + (env.step_dt / 0.2) * (x - env._nw_lp)
        env._nw_step = step
    fresh = env.episode_length_buf <= 1
    env._nw_lp[fresh] = x[fresh]
    dx = x - env._nw_lp
    feet = st["feet"]
    if feet is None:
        feet_h = torch.zeros(N, 4, device=dev)
        margin = torch.zeros(N, 1, device=dev)
    else:
        fr = feet - st["com"][:, None, :2]
        c, s = R[:, 0, 0].unsqueeze(-1), R[:, 1, 0].unsqueeze(-1)
        feet_h = torch.stack([c * fr[..., 0] + s * fr[..., 1], -s * fr[..., 0] + c * fr[..., 1]], -1).reshape(N, 4)
        d, _ = PB._dist_to_support(st["xi_f"], feet, st["contact"])
        margin = 5.0 * d.unsqueeze(-1)
    out = torch.cat([x, dx, st["contact"].float(), feet_h, margin], -1)
    return out.clamp(-10.0, 10.0).nan_to_num()
