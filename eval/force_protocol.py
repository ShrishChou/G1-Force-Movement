"""RAMPED FORCE PROTOCOL — settle / ramp / hold / release / recover.

Replaces the step-load sweep, which conflated load magnitude with impulse
severity, lack of settling, and no chance for anticipatory posture. Per user
critique 2026-07-25.

Timeline per rollout (15 s @ 50 Hz = 750 steps):
    settle   0.0- 2.0 s   F = 0            (establish PRE-FORCE baseline)
    ramp     2.0- 5.0 s   0 -> F_target    (matches training FORCE_RAMP_S=(2,4))
    hold     5.0-11.0 s   F = F_target     (steady-state load support)
    release 11.0-13.0 s   F -> 0
    recover 13.0-15.0 s   F = 0            (does it come back?)

Force levels, finer near the transition: 0, 5, 8, 11, 13, 15, 17 N per hand.
Force directions kept SEPARATE (asymmetric loads cause many real carry
failures, and symmetric-only would hide them):
    down        both hands -Z          (payload weight)
    back        both hands -X          (trolley push resistance)
    lat         both hands +Y          (side load)
    asym_oneL   LEFT hand only -Z      (one-sided payload)
    opposing    L -Y / R +Y            (pulling apart -- pure torque-ish)

WHY THE METRICS ARE WHAT THEY ARE
- `d_hand` = hand error during HOLD minus the same env's PRE-FORCE baseline.
  Absolute hand error is dominated by a large nominal offset that differs 2x
  between policies; the disturbance-rejection question is how much the force
  MOVES the hand, not where it already was.
- ALIVE-CONDITIONED. A policy that falls at t=6 s contributes only its early,
  low-error frames to a naive average and looks good. Every error metric here is
  masked to still-alive envs, and `t_fail` is reported alongside so a short
  survival cannot masquerade as accuracy.
- SUCCESS IS A CONJUNCTION: upright AND d_hand < 0.10 m AND |roll| < 15 deg.
  "Stayed standing while the box fell" is not carrying.
- APPLIED MOMENT about the torso, |sum r_hand x F|, not just |F| -- an extended
  arm turns the same force into a larger disturbance, which is one of the
  candidate explanations for the Track3 result.

Usage: force_protocol.py <ckpt> <out_prefix> [pw] [phys] [hand=carry]
"""

# --- standalone-repo path bootstrap ------------------------------------------
# Makes this script runnable directly (`python <script>`) from anywhere in the
# repo without an editable install. Harmless if the package is pip-installed.
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = next(
    (p for p in _Path(__file__).resolve().parents if (p / "pyproject.toml").exists()),
    _Path(__file__).resolve().parent,
)
for _p in (_REPO_ROOT / "src", _REPO_ROOT, _REPO_ROOT / "eval",
           _REPO_ROOT / "v1" / "scripts", _REPO_ROOT / "v2"):
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# -----------------------------------------------------------------------------
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ["CARRY_FORCE_CURRICULUM_MODE"] = "fixed"
os.environ["CARRY_FORCE_CURRICULUM_START"] = "1.0"

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from humanoid_carry_mjlab.env_cfg_archB import build_analytical_upper_env_cfg
from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime
from humanoid_carry_mjlab.mdp.observations import _ref_pose
from humanoid_carry_mjlab.rl.analytical_upper_env import FrozenAnalyticalUpperEnvWrapper
from humanoid_carry_mjlab.rl.analytical_upper_runner import AnalyticalUpperOnPolicyRunner
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply
from train_analytical_upper import build_lower_agent_cfg_dict

DEVICE = "cuda:0"
PER_CELL = 24
DT = 0.02
T_SETTLE, T_RAMP, T_HOLD, T_REL, T_REC = 2.0, 3.0, 6.0, 2.0, 2.0
T_TOTAL = T_SETTLE + T_RAMP + T_HOLD + T_REL + T_REC
LEVELS = [0.0, 5.0, 8.0, 11.0, 13.0, 15.0, 17.0]
DIRS = {                       # unit vector per hand: (left xyz, right xyz)
    "down":      ((0, 0, -1), (0, 0, -1)),
    "back":      ((-1, 0, 0), (-1, 0, 0)),
    "lat":       ((0, 1, 0), (0, 1, 0)),
    "asym_oneL": ((0, 0, -1), (0, 0, 0)),
    "opposing":  ((0, -1, 0), (0, 1, 0)),
}
HANDS = {"carry": ((0.35, 0.10, 0.10), (0.35, -0.10, 0.10)),
         "far":   ((0.45, 0.20, 0.05), (0.45, -0.20, 0.05))}
VCMD = (0.4, 0.0, 0.0)         # walking forward throughout
D_HAND_MAX, ROLL_MAX = 0.10, 15.0


def schedule(t):
    """Multiplier in [0,1] over the phase timeline."""
    if t < T_SETTLE:
        return 0.0
    if t < T_SETTLE + T_RAMP:
        return (t - T_SETTLE) / T_RAMP
    if t < T_SETTLE + T_RAMP + T_HOLD:
        return 1.0
    if t < T_SETTLE + T_RAMP + T_HOLD + T_REL:
        return 1.0 - (t - T_SETTLE - T_RAMP - T_HOLD) / T_REL
    return 0.0


def main():
    a = sys.argv[1:]
    ckpt, prefix = a[0], a[1]
    pw = float(a[2]) if len(a) > 2 else 0.03
    phys = bool(int(a[3])) if len(a) > 3 else True
    hand = a[4] if len(a) > 4 else "carry"
    torch.manual_seed(0)

    cells = [(lv, dn) for lv in LEVELS for dn in DIRS]
    N = len(cells) * PER_CELL
    steps = int(T_TOTAL / DT)
    print(f"{len(cells)} cells x {PER_CELL} = {N} envs, {steps} steps ({T_TOTAL}s), hand={hand}")

    cfg = build_analytical_upper_env_cfg(
        play=True, include_balance_observations=True, balance_reward_mode="no_balance_shaping")
    cfg.scene.num_envs = N
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    cfg.commands["hand_pose"].resampling_time_range = (1e6, 1e6)
    cfg.episode_length_s = T_TOTAL + 5.0        # no mid-protocol timeout reset
    raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw, clip_actions=1.0)
    w = FrozenAnalyticalUpperEnvWrapper(env, physical_arm_action=phys, posture_weight=pw)
    robot = env.unwrapped.scene["robot"]
    sim = env.unwrapped.sim
    ctl = w.analytical
    hp = env.unwrapped.command_manager.get_term("hand_pose")
    tw = env.unwrapped.command_manager.get_term("twist")
    fcmd = env.unwrapped.command_manager.get_term("hand_disturbance")
    lsid, rsid = ctl._left_site_id, ctl._right_site_id
    bal = getattr(w, "balance", None) or getattr(env.unwrapped, "_balance_computer", None)

    idx = {c: slice(i * PER_CELL, (i + 1) * PER_CELL) for i, c in enumerate(cells)}
    unit = torch.zeros(N, 2, 3, device=DEVICE)
    mag = torch.zeros(N, device=DEVICE)
    for (lv, dn), sl in idx.items():
        L, R = DIRS[dn]
        unit[sl, 0, :] = torch.tensor(L, device=DEVICE, dtype=torch.float32)
        unit[sl, 1, :] = torch.tensor(R, device=DEVICE, dtype=torch.float32)
        mag[sl] = lv
    HL, HR = HANDS[hand]

    def pin(t):
        s = schedule(t)
        fcmd.regime[:] = int(DisturbanceRegime.CARRY)
        fcmd._use_spring[:] = False
        fcmd.ramp_duration[:] = 0.5
        fcmd.hold_duration[:] = 1e9
        fcmd.phase_timer[:] = 1.0
        fcmd.target_force_b[:] = unit * (mag * s).view(N, 1, 1)
        tw.vel_command_b[:, 0], tw.vel_command_b[:, 1], tw.vel_command_b[:, 2] = VCMD
        tw.is_standing_env[:] = False
        if hasattr(tw, "is_heading_env"):
            tw.is_heading_env[:] = False
        hp.time_left[:] = 1e6
        for j in range(3):
            hp.hand_pose_torso[:, j] = HL[j]
            hp.hand_pose_torso[:, 3 + j] = HR[j]

    tc = {"num_steps_per_env": 24, "max_iterations": 1, "save_interval": 1000,
          "logger": "tensorboard", "upload_model": False, "lower": build_lower_agent_cfg_dict()}
    r = AnalyticalUpperOnPolicyRunner(w, tc, log_dir=None, device=DEVICE)
    r.load(ckpt, load_cfg={"actor": True, "critic": False, "optimizer": False,
                           "iteration": False}, lower_key="lower")
    r.lower.eval_mode()

    K = ("err", "roll", "pitch", "tilt", "alive", "Fmeas", "moment",
         "armtrk", "clip", "zmpm", "loaddiff")
    H = {k: [] for k in K}
    with torch.inference_mode():
        obs, _ = w.reset()
        pin(0.0)
        tm = env.unwrapped.termination_manager
        alive = torch.ones(N, dtype=torch.bool, device=DEVICE)
        t_fail = torch.full((N,), float("nan"), device=DEVICE)
        for i in range(steps):
            t = i * DT
            act = r.lower.actor(obs, stochastic_output=False)
            obs, _, dones, _ = w.step(act.to(DEVICE))
            if bool(dones.any()):
                newly = dones.bool() & tm.get_term("fell_over") & alive
                t_fail[newly] = t
                alive &= ~newly
            pin(t)
            if i % 5:
                continue
            rp, rq = _ref_pose(env.unwrapped, "hand_pose")
            q = robot.data.root_link_quat_w
            roll = torch.rad2deg(torch.atan2(2*(q[:,0]*q[:,1]+q[:,2]*q[:,3]),
                                             1-2*(q[:,1]**2+q[:,2]**2)))
            pitch = torch.rad2deg(torch.asin((2*(q[:,0]*q[:,2]-q[:,3]*q[:,1])).clamp(-1,1)))
            gz = robot.data.projected_gravity_b[:, 2].clamp(-1.0, 1.0)
            tl = rp + quat_apply(rq, hp.target_local(0))
            tr = rp + quat_apply(rq, hp.target_local(1))
            al = robot.data.site_pos_w[:, lsid, :]
            ar = robot.data.site_pos_w[:, rsid, :]
            F = fcmd.applied_force_b
            torso = robot.data.root_link_pos_w
            mom = (torch.cross(al - torso, F[:, 0, :], dim=-1)
                   + torch.cross(ar - torso, F[:, 1, :], dim=-1)).norm(dim=-1)
            qraw = ctl.last_q_cmd_arm
            an = (qraw - ctl._offset_arm) / ctl._scale_arm
            H["err"].append(((torch.norm(tl-al, dim=-1) + torch.norm(tr-ar, dim=-1))/2).cpu().numpy())
            H["roll"].append(roll.cpu().numpy()); H["pitch"].append(pitch.cpu().numpy())
            H["tilt"].append(torch.rad2deg(torch.acos(-gz)).cpu().numpy())
            H["alive"].append(alive.float().cpu().numpy())
            H["Fmeas"].append(F.norm(dim=-1).mean(dim=-1).cpu().numpy())
            H["moment"].append(mom.cpu().numpy())
            H["armtrk"].append(ctl.last_arm_tracking_error.abs().mean(dim=-1).cpu().numpy())
            H["clip"].append((an.abs() >= 0.999).float().mean(dim=-1).cpu().numpy())
            H["zmpm"].append((bal.last_zmp_margin if bal is not None
                              else torch.zeros(N, device=DEVICE)).cpu().numpy())
            H["loaddiff"].append(torch.zeros(N).numpy())

    Hh = {k: np.stack(v) for k, v in H.items()}
    tv = np.arange(Hh["err"].shape[0]) * 5 * DT
    pre = (tv >= 1.0) & (tv < T_SETTLE)                       # baseline window
    hold = (tv >= T_SETTLE + T_RAMP + 1.0) & (tv < T_SETTLE + T_RAMP + T_HOLD)
    rec = tv >= T_SETTLE + T_RAMP + T_HOLD + T_REL + 0.5
    tfail = t_fail.cpu().numpy()

    out = {"checkpoint": ckpt, "posture_weight": pw, "physical_arm_action": phys,
           "hand_config": hand, "vel_cmd": VCMD, "per_cell_envs": PER_CELL,
           "phases_s": {"settle": T_SETTLE, "ramp": T_RAMP, "hold": T_HOLD,
                        "release": T_REL, "recover": T_REC},
           "success_criteria": {"upright": True, "d_hand_max_m": D_HAND_MAX,
                                "roll_max_deg": ROLL_MAX},
           "cells": {}}
    for (lv, dn), sl in idx.items():
        A = Hh["alive"][:, sl]
        aliveH = A[hold].min(axis=0).astype(bool)             # alive through hold
        def am(arr, win):                                      # alive-conditioned mean
            v, m = arr[win][:, sl], A[win].astype(bool)
            return float(v[m].mean()) if m.any() else float("nan")
        base = np.array([Hh["err"][pre][:, sl][:, e].mean() for e in range(PER_CELL)])
        holdE = np.array([Hh["err"][hold][:, sl][:, e][A[hold][:, e] > 0].mean()
                          if (A[hold][:, e] > 0).any() else np.nan for e in range(PER_CELL)])
        d_hand = holdE - base
        ok = aliveH & (np.nan_to_num(d_hand, nan=9) < D_HAND_MAX) \
             & (np.abs(np.nan_to_num(np.array([Hh["roll"][hold][:, sl][:, e].mean()
                                               for e in range(PER_CELL)]))) < ROLL_MAX)
        tf = tfail[sl.start:sl.stop]
        out["cells"][f"{lv:g}N|{dn}"] = {
            "force_measured_N": round(am(Hh["Fmeas"], hold), 2),
            "moment_Nm": round(am(Hh["moment"], hold), 3),
            "survive_hold": round(float(aliveH.mean()), 3),
            "success_conj": round(float(ok.mean()), 3),
            "d_hand_m": round(float(np.nanmean(d_hand)), 4),
            "hand_err_pre": round(float(np.nanmean(base)), 4),
            "hand_err_hold_alive": round(float(np.nanmean(holdE)), 4),
            "hand_err_recover": round(am(Hh["err"], rec), 4),
            "t_fail_median_s": (round(float(np.nanmedian(tf)), 2)
                                if np.isfinite(tf).any() else None),
            "roll_hold": round(am(Hh["roll"], hold), 2),
            "pitch_hold": round(am(Hh["pitch"], hold), 2),
            "tilt_hold": round(am(Hh["tilt"], hold), 2),
            "armtrk_hold_rad": round(am(Hh["armtrk"], hold), 4),
            "clip_hold": round(am(Hh["clip"], hold), 4),
            "zmp_margin_hold": round(am(Hh["zmpm"], hold), 4),
        }
    json.dump(out, open(f"{prefix}_protocol.json", "w"), indent=2)

    # F50 per direction: linear interp of survive_hold crossing 0.5
    f50 = {}
    for dn in DIRS:
        xs = [(lv, out["cells"][f"{lv:g}N|{dn}"]["survive_hold"]) for lv in LEVELS]
        v = None
        for (l0, s0), (l1, s1) in zip(xs, xs[1:]):
            if s0 >= 0.5 > s1:
                v = l0 + (s0 - 0.5) / max(s0 - s1, 1e-9) * (l1 - l0); break
        f50[dn] = round(v, 2) if v is not None else (">17" if xs[-1][1] >= 0.5 else "<5")
    out["F50_per_direction_N"] = f50
    json.dump(out, open(f"{prefix}_protocol.json", "w"), indent=2)

    # ---- onset-aligned time series + survival curves ----
    fig, axes = plt.subplots(2, 3, figsize=(19, 9))
    show = [0.0, 8.0, 11.0, 15.0, 17.0]
    for ax, (fld, ttl) in zip(axes.ravel()[:5], [
            ("err", "hand error (m), alive-only"), ("roll", "roll (deg)"),
            ("tilt", "tilt (deg)"), ("alive", "fraction alive"),
            ("moment", "|applied moment| about torso (N·m)")]):
        for lv in show:
            sl = idx[(lv, "down")]
            A = Hh["alive"][:, sl].astype(bool)
            y = np.array([Hh[fld][t, sl][A[t]].mean() if A[t].any() else np.nan
                          for t in range(len(tv))]) if fld != "alive" \
                else Hh["alive"][:, sl].mean(axis=1)
            ax.plot(tv, y, label=f"{lv:g} N")
        for b in (T_SETTLE, T_SETTLE+T_RAMP, T_SETTLE+T_RAMP+T_HOLD,
                  T_SETTLE+T_RAMP+T_HOLD+T_REL):
            ax.axvline(b, color="k", lw=0.6, ls=":")
        ax.set_title(f"{ttl}  [dir=down]", fontsize=10); ax.set_xlabel("t (s)")
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    ax = axes.ravel()[5]
    for dn in DIRS:
        ax.plot(LEVELS, [out["cells"][f"{lv:g}N|{dn}"]["survive_hold"] for lv in LEVELS],
                marker="o", label=f"{dn} (F50={f50[dn]})")
        ax.plot(LEVELS, [out["cells"][f"{lv:g}N|{dn}"]["success_conj"] for lv in LEVELS],
                marker="x", ls="--", alpha=0.5)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_title("survive_hold (solid) vs success_conj (dashed)", fontsize=10)
    ax.set_xlabel("force per hand (N)"); ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.suptitle(f"{os.path.basename(ckpt)} | pw={pw} | hand={hand} | settle-ramp-hold-release",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(f"{prefix}_onset.png", dpi=105); plt.close(fig)

    print(f"F50 per direction (N): {f50}")
    print(f"{'cell':18} {'measF':>6} {'mom':>7} {'surv':>6} {'succ':>6} {'d_hand':>8} {'tfail':>7}")
    for dn in DIRS:
        for lv in LEVELS:
            c = out["cells"][f"{lv:g}N|{dn}"]
            print(f"{lv:g}N|{dn:11} {c['force_measured_N']:6.1f} {c['moment_Nm']:7.2f} "
                  f"{c['survive_hold']:6.3f} {c['success_conj']:6.3f} {c['d_hand_m']:8.4f} "
                  f"{str(c['t_fail_median_s']):>7}")
    print(f"WROTE {prefix}_protocol.json / _onset.png")


if __name__ == "__main__":
    main()
