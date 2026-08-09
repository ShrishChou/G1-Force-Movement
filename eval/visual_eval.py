"""STANDARD VISUAL EVALUATION — the artifact every checkpoint verdict must cite.

Why this exists (user directive, 2026-07-25): this project has repeatedly ruled
routes in or out from training-log scalars and aggregate eval JSONs, without
anyone ever watching the robot. That has produced verdicts that were literally
true and practically wrong -- e.g. a checkpoint reported as passing every gate
while 27% of its environments toppled, and a "+30% hand-error regression" that
turned out to be partly a stale frozen target after a mid-episode reset. Both
were obvious in one second of video and invisible in the tables.

So: one command, three artifacts, always produced together.

  <prefix>.mp4         rollout video of the WORST env (front|side, target
                       markers, live roll/pitch/tilt + per-hand error burned in)
  <prefix>_median.mp4  same for a TYPICAL env -- the worst env alone is not
                       representative and must never be shown on its own
  <prefix>_sheet.png   6 frames centred on peak tilt (NOT uniformly sampled --
                       uniform sampling walks straight past a 1 s topple)
  <prefix>_graphs.png  9-panel time series across ALL envs: median + IQR band,
                       so a failure that hits 3/64 envs is visible as a spread,
                       not averaged away
  <prefix>.json        per-env summary + the numbers quoted in any writeup

Condition setup is IMPORTED from the eval harness rather than reimplemented --
reimplementing a condition is a bug this project has already made once.

Usage:
  python3 visual_eval.py <ckpt> <condition> <out_prefix>
                         [posture_weight=0.03] [physical_arm_action=1] [steps=600]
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

os.environ.setdefault("MUJOCO_GL", "glfw")  # trap 8: egl/osmesa both fail here

import imageio.v3 as iio
import matplotlib
import mujoco
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from archB_ablation_eval import (
    freeze_hand_pose_resampling,
    pin_velocity,
    set_independent_targets,
    set_neutral_target,
    signed_roll_pitch_deg,
)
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
N = 64          # enough envs that a minority failure shows as a visible band
W, H = 560, 480
EVERY = 6


def draw_sphere(scene, pos, rgba, size=0.035):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                        np.asarray(pos, dtype=np.float64), np.eye(3).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def draw_line(scene, p0, p1, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008,
                         np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def label(img, lines):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 260, 12 + 13 * len(lines)], fill=(0, 0, 0))
    for i, t in enumerate(lines):
        d.text((6, 5 + 13 * i), t, fill=(255, 255, 255))
    return np.asarray(im)


def rollout(ckpt, condition, pw, phys, steps):
    torch.manual_seed(0)
    cfg = build_analytical_upper_env_cfg(
        play=True, include_balance_observations=True, balance_reward_mode="no_balance_shaping")
    cfg.scene.num_envs = N
    # MUST match archB_ablation_eval.py:182. The ArchB default is (3.0, 8.0) s,
    # so without this the TWIST command resamples to a random nonzero velocity
    # 3-8 s into every rollout. Omitting it made a commanded walk look like a
    # spontaneous "zero-velocity gait bug" and produced a whole false diagnosis.
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw, clip_actions=1.0)
    w = FrozenAnalyticalUpperEnvWrapper(env, physical_arm_action=phys, posture_weight=pw)
    robot = env.unwrapped.scene["robot"]
    sim = env.unwrapped.sim
    ctl = w.analytical
    hp = env.unwrapped.command_manager.get_term("hand_pose")
    lsid, rsid = ctl._left_site_id, ctl._right_site_id

    tc = {"num_steps_per_env": 24, "max_iterations": 1, "save_interval": 1000,
          "logger": "tensorboard", "upload_model": False, "lower": build_lower_agent_cfg_dict()}
    r = AnalyticalUpperOnPolicyRunner(w, tc, log_dir=None, device=DEVICE)
    r.load(ckpt, load_cfg={"actor": True, "critic": False, "optimizer": False,
                           "iteration": False}, lower_key="lower")
    r.lower.eval_mode()

    keys = ("qpos", "tgtL", "tgtR", "actL", "actR", "roll", "pitch", "tilt",
            "basez", "errL", "errR", "armsat", "amag", "done")
    hist = {k: [] for k in keys}

    with torch.inference_mode():
        obs, _ = w.reset()
        c = env.unwrapped.command_manager.get_term("hand_disturbance")
        c.regime[:] = int(DisturbanceRegime.CARRY); c._use_spring[:] = False
        c.target_force_b[:] = 0.0; c.ramp_duration[:] = env.unwrapped.step_dt
        c.hold_duration[:] = 1e6; c.phase_timer[:] = 0.0
        if condition == "fixed_symmetric_zero_vel":
            pin_velocity(env, 0.0, 0.0, 0.0, DEVICE)
            set_neutral_target(hp, robot, lsid, rsid, DEVICE); freeze_hand_pose_resampling(hp)
        elif condition == "vx_walking":
            pin_velocity(env, 0.2, 0.0, 0.0, DEVICE)
        elif condition == "independent_lr_hand":
            pin_velocity(env, 0.0, 0.0, 0.0, DEVICE)
            set_independent_targets(hp, DEVICE); freeze_hand_pose_resampling(hp)
        elif condition != "condition_D":
            raise ValueError(f"unknown condition {condition!r}")

        fr = torch.as_tensor(sim.mj_model.actuator_forcerange[:, 1],
                             device=DEVICE, dtype=torch.float32)
        for step in range(steps):
            act = r.lower.actor(obs, stochastic_output=False)
            obs, _, dones, _ = w.step(act.to(DEVICE))
            if step % EVERY:
                continue
            rp, rq = _ref_pose(env.unwrapped, "hand_pose")
            roll, pitch = signed_roll_pitch_deg(robot)
            gz = robot.data.projected_gravity_b[:, 2].clamp(-1.0, 1.0)
            tl = rp + quat_apply(rq, hp.target_local(0))
            tr = rp + quat_apply(rq, hp.target_local(1))
            al = robot.data.site_pos_w[:, lsid, :]
            ar = robot.data.site_pos_w[:, rsid, :]
            ids = ctl._arm_actuator_ids
            hist["qpos"].append(sim.data.qpos.clone().cpu().numpy())
            hist["tgtL"].append(tl.cpu().numpy()); hist["tgtR"].append(tr.cpu().numpy())
            hist["actL"].append(al.cpu().numpy()); hist["actR"].append(ar.cpu().numpy())
            hist["errL"].append(torch.norm(tl - al, dim=-1).cpu().numpy())
            hist["errR"].append(torch.norm(tr - ar, dim=-1).cpu().numpy())
            hist["roll"].append(roll.cpu().numpy()); hist["pitch"].append(pitch.cpu().numpy())
            hist["tilt"].append(torch.rad2deg(torch.acos(-gz)).cpu().numpy())
            hist["basez"].append(robot.data.root_link_pos_w[:, 2].cpu().numpy())
            hist["armsat"].append((sim.data.actuator_force[:, ids].abs()
                                   / fr[ids].clamp(min=1e-6)).mean(dim=-1).cpu().numpy())
            hist["amag"].append(act.abs().mean(dim=-1).cpu().numpy())
            hist["done"].append(dones.float().cpu().numpy())
    return {k: np.stack(v) for k, v in hist.items()}, sim.mj_model


def render(Hh, mj, e, prefix, tag, ckpt, condition, make_sheet):
    d = mujoco.MjData(mj)
    ren = mujoco.Renderer(mj, height=H, width=W)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
    T = Hh["qpos"].shape[0]
    frames = []
    for t in range(T):
        d.qpos[:] = Hh["qpos"][t][e]
        mujoco.mj_forward(mj, d)
        root = d.qpos[:3]
        tl, tr = Hh["tgtL"][t][e], Hh["tgtR"][t][e]
        al, ar = Hh["actL"][t][e], Hh["actR"][t][e]
        views = []
        for azi in (90.0, 0.0):
            cam.azimuth, cam.elevation, cam.distance = azi, -8.0, 2.6
            cam.lookat[:] = [root[0], root[1], root[2] - 0.10]
            ren.update_scene(d, camera=cam)
            draw_sphere(ren.scene, tl, (0.1, 1.0, 0.1, 0.95))
            draw_sphere(ren.scene, tr, (0.1, 1.0, 0.1, 0.95))
            draw_sphere(ren.scene, al, (1.0, 0.15, 0.15, 0.95), size=0.028)
            draw_sphere(ren.scene, ar, (1.0, 0.15, 0.15, 0.95), size=0.028)
            draw_line(ren.scene, tl, al, (1.0, 0.95, 0.1, 1.0))
            draw_line(ren.scene, tr, ar, (1.0, 0.95, 0.1, 1.0))
            views.append(ren.render())
        frames.append(label(np.concatenate(views, axis=1), [
            f"t={t*EVERY*0.02:5.2f}s  {os.path.basename(ckpt)} {condition} [{tag} env {e}]",
            f"roll {Hh['roll'][t][e]:+6.2f}  pitch {Hh['pitch'][t][e]:+6.2f}  tilt {Hh['tilt'][t][e]:5.2f}",
            f"handL {Hh['errL'][t][e]:.4f}  handR {Hh['errR'][t][e]:.4f}  (R-L {Hh['errR'][t][e]-Hh['errL'][t][e]:+.4f})",
            f"base_z {root[2]:.3f}          FRONT | SIDE",
        ]))
    ren.close()
    out = f"{prefix}.mp4" if tag == "worst" else f"{prefix}_{tag}.mp4"
    iio.imwrite(out, np.stack(frames), fps=12, codec="libx264")
    if make_sheet:
        tpk = int(np.argmax(Hh["tilt"][:, e]))
        lo = max(0, min(tpk - 3, T - 6))
        idx = list(range(lo, min(lo + 6, T)))
        Image.fromarray(np.concatenate(
            [np.concatenate([frames[i] for i in idx[:3]], axis=1),
             np.concatenate([frames[i] for i in idx[3:6]], axis=1)], axis=0)
        ).save(f"{prefix}_sheet.png")
    return out


def graphs(Hh, prefix, ckpt, condition):
    T = Hh["tilt"].shape[0]
    t = np.arange(T) * EVERY * 0.02
    panels = [
        ("hand error LEFT (m)", Hh["errL"]), ("hand error RIGHT (m)", Hh["errR"]),
        ("R - L hand error (m)", Hh["errR"] - Hh["errL"]),
        ("roll (deg)", Hh["roll"]), ("pitch (deg)", Hh["pitch"]), ("tilt (deg)", Hh["tilt"]),
        ("base height (m)", Hh["basez"]), ("arm torque fraction", Hh["armsat"]),
        ("|lower action| mean", Hh["amag"]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    for ax, (name, arr) in zip(axes.ravel(), panels):
        med = np.median(arr, axis=1)
        q1, q3 = np.percentile(arr, 25, axis=1), np.percentile(arr, 75, axis=1)
        lo, hi = arr.min(axis=1), arr.max(axis=1)
        ax.fill_between(t, lo, hi, alpha=0.15, color="tab:red", label="min-max")
        ax.fill_between(t, q1, q3, alpha=0.35, color="tab:blue", label="IQR")
        ax.plot(t, med, color="tab:blue", lw=1.6, label="median")
        if "R - L" in name or "roll" in name or "pitch" in name:
            ax.axhline(0.0, color="k", lw=0.6, ls=":")
        ax.set_title(name, fontsize=10); ax.set_xlabel("t (s)"); ax.grid(alpha=0.25)
    axes.ravel()[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{os.path.basename(ckpt)}  |  {condition}  |  {Hh['tilt'].shape[1]} envs "
                 f"(band = min-max across envs, so a minority failure is visible)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{prefix}_graphs.png", dpi=110)
    plt.close(fig)


def main():
    a = sys.argv[1:]
    ckpt, condition, prefix = a[0], a[1], a[2]
    pw = float(a[3]) if len(a) > 3 else 0.03
    phys = bool(int(a[4])) if len(a) > 4 else True
    steps = int(a[5]) if len(a) > 5 else 600

    Hh, mj = rollout(ckpt, condition, pw, phys, steps)
    peak = Hh["tilt"].max(axis=0)
    worst = int(np.argmax(peak))
    median = int(np.argsort(peak)[len(peak) // 2])

    render(Hh, mj, worst, prefix, "worst", ckpt, condition, make_sheet=True)
    render(Hh, mj, median, prefix, "median", ckpt, condition, make_sheet=False)
    graphs(Hh, prefix, ckpt, condition)

    summary = {
        "checkpoint": ckpt, "condition": condition, "n_envs": int(N),
        "posture_weight": pw, "physical_arm_action": phys,
        "peak_tilt_deg": {"worst_env": round(float(peak[worst]), 2),
                          "median_env": round(float(np.median(peak)), 2),
                          "n_envs_over_20deg": int((peak > 20).sum())},
        "hand_err_m": {"L_mean": round(float(Hh["errL"].mean()), 4),
                       "R_mean": round(float(Hh["errR"].mean()), 4),
                       "R_minus_L": round(float((Hh["errR"] - Hh["errL"]).mean()), 4)},
        "roll_deg": {"mean": round(float(Hh["roll"].mean()), 3),
                     "std": round(float(Hh["roll"].std()), 3)},
        "pitch_deg": {"mean": round(float(Hh["pitch"].mean()), 3),
                      "std": round(float(Hh["pitch"].std()), 3)},
        "resets_during_rollout": int(Hh["done"].sum()),
        "rendered_envs": {"worst": worst, "median": median},
    }
    with open(f"{prefix}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"WROTE {prefix}.mp4 / _median.mp4 / _sheet.png / _graphs.png / .json")


if __name__ == "__main__":
    main()
