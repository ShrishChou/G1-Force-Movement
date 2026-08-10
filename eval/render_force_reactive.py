"""Headless showcase renderer for the dual-agent force-reactive carry policy.

`play_dual_agent.py` drives the same checkpoints through an interactive Viser
viewer, which is the right tool at a desk and useless in a pipeline: it needs a
browser and a human. This is the offline counterpart -- one command, one mp4,
no GUI -- so the rollouts quoted in the README can be regenerated from a
checkpoint rather than described in prose.

What is drawn, and why each element is there:

  green sphere   commanded hand target (the *command* interface the whole
                 project is about -- a hand pose relative to the torso)
  red sphere     the hand's actual grasp site
  yellow line    the tracking error those two bracket
  cyan arrow     the external wrench physics actually delivered to that wrist,
                 read back out of `xfrc_applied` via `measured_force_w` rather
                 than from what the force field *asked* for
  HUD            commanded vs measured base velocity, per-hand error, per-hand
                 applied force magnitude, and trunk tilt

The camera tracks the pelvis, because the robot walks: a fixed camera renders
a policy that leaves frame after two seconds.

Two views are rendered side by side (front-quarter and side). The env shown is
the *median* peak-tilt env among those that survived, never the best one --
picking the prettiest env out of 64 is how you end up believing a policy is
better than it is.

Usage:
    pixi run -e humanoid-carry-mjlab python3 eval/render_force_reactive.py \\
        --checkpoint assets/dual_agent_checkpoints/model_3200_locked_reference.pt \\
        --regime carry --vx 0.2 --steps 600 --out /tmp/carry_walk.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")  # egl/osmesa both fail on this box

_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))

import imageio.v3 as iio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import humanoid_carry_mjlab.registry  # noqa: F401,E402
import mjlab.tasks  # noqa: F401,E402
from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE  # noqa: E402
from humanoid_carry_mjlab.env_cfg_stage2 import (  # noqa: E402
    _add_dual_agent_observations,
    _add_dual_agent_rewards,
    unitree_g1_force_reactive_flat_env_cfg,
)
from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime  # noqa: E402
from humanoid_carry_mjlab.mdp.observations import _ref_pose  # noqa: E402
from humanoid_carry_mjlab.rl.multi_agent_runner import (  # noqa: E402
    MultiAgentOnPolicyRunner,
    compose_action,
)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402
from play_dual_agent import build_dual_agent_train_cfg  # noqa: E402

DEVICE = "cuda:0"
W, H = 640, 540
EVERY = 4  # sim steps per rendered frame (0.02 s dt -> 12.5 fps at EVERY=4)
GREEN = (0.10, 0.95, 0.25, 0.95)
RED = (1.00, 0.20, 0.20, 0.95)
YELLOW = (1.00, 0.95, 0.10, 1.0)
CYAN = (0.15, 0.85, 1.00, 1.0)
FORCE_SCALE = 0.016  # metres of arrow per Newton (25 N cap -> a 40 cm arrow)

# PIL's built-in bitmap font is ~6 px tall and becomes unreadable the moment a
# clip is downscaled for a README. Fall back to it only if DejaVu is missing.
_FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")


def _font(size=17):
    for p in _FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _sphere(scene, pos, rgba, size=0.032):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
        np.asarray(pos, dtype=np.float64), np.eye(3).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _connector(scene, p0, p1, rgba, width=0.008):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
        np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _sky(img):
    """Paint a gradient over the render's background.

    The G1 MJCF carries no skybox, so everything above the horizon comes back
    exactly (0,0,0) and the clip reads as a robot in a void. The background is
    the only pure black in the frame, so masking on it is unambiguous -- and
    this runs before the HUD is drawn, which is itself deliberately black.
    """
    out = img.copy()
    bg = (out[:, :, 0] == 0) & (out[:, :, 1] == 0) & (out[:, :, 2] == 0)
    if not bg.any():
        return out
    h = out.shape[0]
    top = np.array([12, 18, 32], dtype=np.float32)
    bot = np.array([78, 96, 124], dtype=np.float32)
    ramp = (top[None, :] + (bot - top)[None, :] * (np.arange(h, dtype=np.float32) / max(h - 1, 1))[:, None])
    grad = np.repeat(ramp[:, None, :], out.shape[1], axis=1).astype(np.uint8)
    out[bg] = grad[bg]
    return out


def _hud(img, lines):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = _font(17)
    lh = 21
    d.rectangle([0, 0, im.width, 8 + lh * len(lines)], fill=(0, 0, 0))
    for i, t in enumerate(lines):
        d.text((10, 4 + lh * i), t, font=f, fill=(245, 245, 245))
    return np.asarray(im)


def rollout(ckpt, regime, vx, vy, wz, force_scale, steps, n_envs, seed):
    torch.manual_seed(seed)
    cfg = unitree_g1_force_reactive_flat_env_cfg(play=True)
    cfg.scene.num_envs = n_envs
    _add_dual_agent_observations(cfg)
    _add_dual_agent_rewards(cfg)
    cfg.commands["hand_pose"].torso_relative = True
    # Long resample windows: the point of this clip is one held command, not a
    # command that silently changes underneath the rollout (a resampling twist
    # once got read as a spontaneous gait bug -- see visual_eval.py's header).
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    # The disturbance curriculum defaults to gate_mode="falls" starting at scale
    # 0.0, which is correct for training and useless here: it makes a
    # "force-reactive" clip in which no force is ever applied. Pin the scale at
    # the value this checkpoint was actually validated at (0.275 for
    # model_3200_locked_reference -- see its sidecar .json) so the wrench in the
    # video is the wrench the policy was evaluated under, not an invented one.
    cfg.commands["hand_disturbance"].curriculum_gate_mode = "fixed"
    cfg.commands["hand_disturbance"].curriculum_start_scale = force_scale
    # Regime must be pinned HERE, not after reset: `_resample_command` draws the
    # per-hand magnitude from `carry_prob` at the first sample, so assigning
    # `dist.regime[:]` afterwards leaves the already-sampled magnitudes alone --
    # which silently produced carry and push clips with byte-identical force
    # peaks. carry_prob is the knob that actually selects the regime.
    cfg.commands["hand_disturbance"].carry_prob = 1.0 if regime == "carry" else 0.0

    raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw, clip_actions=1.0)
    runner = MultiAgentOnPolicyRunner(env, build_dual_agent_train_cfg(), log_dir=None, device=DEVICE)
    runner.load(ckpt, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    runner.lower.eval_mode()
    runner.upper.eval_mode()

    robot = raw.scene["robot"]
    sim = raw.sim
    lsid = robot.find_sites((LEFT_HAND_SITE,), preserve_order=True)[0][0]
    rsid = robot.find_sites((RIGHT_HAND_SITE,), preserve_order=True)[0][0]
    hp = raw.command_manager.get_term("hand_pose")
    dist = raw.command_manager.get_term("hand_disturbance")

    keys = ("qpos", "tgtL", "tgtR", "actL", "actR", "fL", "fR",
            "errL", "errR", "tilt", "velx", "vely", "basez", "alive")
    hist = {k: [] for k in keys}

    with torch.inference_mode():
        obs, _ = env.reset()
        twist = raw.command_manager.get_term("twist")
        twist.vel_command_b[:, 0] = vx
        twist.vel_command_b[:, 1] = vy
        twist.vel_command_b[:, 2] = wz
        twist.is_standing_env[:] = False
        if hasattr(twist, "is_heading_env"):
            twist.is_heading_env[:] = False
        # Belt and braces: pin the regime on any env already sampled at reset,
        # then re-draw so magnitudes match that regime from step 0.
        dist.regime[:] = int(DisturbanceRegime[regime.upper()])
        dist._resample_command(torch.arange(n_envs, device=DEVICE))  # noqa: SLF001
        dist.regime[:] = int(DisturbanceRegime[regime.upper()])
        dist.phase_timer[:] = 0.0

        for step in range(steps):
            act = compose_action(
                runner.lower.actor(obs, stochastic_output=False),
                runner.upper.actor(obs, stochastic_output=False),
            )
            obs, _, _, _ = env.step(act)
            if step % EVERY:
                continue
            rpos, rquat = _ref_pose(raw, "hand_pose")
            tl = rpos + quat_apply(rquat, hp.target_local(0))
            tr = rpos + quat_apply(rquat, hp.target_local(1))
            al = robot.data.site_pos_w[:, lsid, :]
            ar = robot.data.site_pos_w[:, rsid, :]
            fw = getattr(dist, "measured_force_w", None)
            if fw is None:
                fw = torch.zeros(n_envs, 2, 3, device=DEVICE)
            gz = robot.data.projected_gravity_b[:, 2].clamp(-1.0, 1.0)
            lin = robot.data.root_link_lin_vel_b
            hist["qpos"].append(sim.data.qpos.clone().cpu().numpy())
            hist["tgtL"].append(tl.cpu().numpy())
            hist["tgtR"].append(tr.cpu().numpy())
            hist["actL"].append(al.cpu().numpy())
            hist["actR"].append(ar.cpu().numpy())
            hist["fL"].append(fw[:, 0, :].cpu().numpy())
            hist["fR"].append(fw[:, 1, :].cpu().numpy())
            hist["errL"].append(torch.norm(tl - al, dim=-1).cpu().numpy())
            hist["errR"].append(torch.norm(tr - ar, dim=-1).cpu().numpy())
            hist["tilt"].append(torch.rad2deg(torch.acos(-gz)).cpu().numpy())
            hist["velx"].append(lin[:, 0].cpu().numpy())
            hist["vely"].append(lin[:, 1].cpu().numpy())
            hist["basez"].append(robot.data.root_link_pos_w[:, 2].cpu().numpy())
            hist["alive"].append((robot.data.root_link_pos_w[:, 2] > 0.4).cpu().numpy())

    out = {k: np.stack(v) for k, v in hist.items()}
    mj = sim.mj_model
    return out, mj


def render(Hh, mj, e, out_path, ckpt, regime, cmd):
    d = mujoco.MjData(mj)
    ren = mujoco.Renderer(mj, height=H, width=W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    T = Hh["qpos"].shape[0]
    frames = []
    for t in range(T):
        d.qpos[:] = Hh["qpos"][t][e]
        mujoco.mj_forward(mj, d)
        root = d.qpos[:3].copy()
        tl, tr = Hh["tgtL"][t][e], Hh["tgtR"][t][e]
        al, ar = Hh["actL"][t][e], Hh["actR"][t][e]
        fl, fr = Hh["fL"][t][e], Hh["fR"][t][e]
        views = []
        for azi, elev in ((125.0, -14.0), (90.0, -10.0)):
            cam.azimuth, cam.elevation, cam.distance = azi, elev, 2.2
            cam.lookat[:] = [root[0], root[1], root[2] - 0.02]
            ren.update_scene(d, camera=cam)
            for tgt, act, f in ((tl, al, fl), (tr, ar, fr)):
                _sphere(ren.scene, tgt, GREEN)
                _sphere(ren.scene, act, RED, size=0.026)
                _connector(ren.scene, tgt, act, YELLOW, width=0.007)
                if np.linalg.norm(f) > 1.0:
                    _connector(ren.scene, act, act + f * FORCE_SCALE, CYAN, width=0.013)
            views.append(_sky(ren.render().copy()))
        nl, nr = float(np.linalg.norm(fl)), float(np.linalg.norm(fr))
        frames.append(_hud(np.concatenate(views, axis=1), [
            f"G1 force-reactive locomotion   {Path(ckpt).name}   regime={regime}   median env {e}",
            f"t {t * EVERY * 0.02:5.2f}s   cmd vx {cmd[0]:+.2f}  ->  measured vx "
            f"{Hh['velx'][t][e]:+.2f} m/s   tilt {Hh['tilt'][t][e]:4.1f} deg",
            f"hand err  L {Hh['errL'][t][e] * 100:5.1f} cm   R {Hh['errR'][t][e] * 100:5.1f} cm"
            f"    applied wrench  L {nl:5.1f} N   R {nr:5.1f} N",
            "green = commanded hand target    red = hand    yellow = error    cyan = applied force",
        ]))
    ren.close()
    iio.imwrite(out_path, np.stack(frames), fps=12, codec="libx264",
                output_params=["-pix_fmt", "yuv420p"])
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--regime", default="carry", choices=["carry", "push"])
    ap.add_argument("--vx", type=float, default=0.2)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--force-scale", type=float, default=0.275,
                    help="disturbance curriculum scale to pin (0-1); 0.275 is the "
                         "validated scale of model_3200_locked_reference")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    Hh, mj = rollout(args.checkpoint, args.regime, args.vx, args.vy, args.wz,
                     args.force_scale, args.steps, args.num_envs, args.seed)

    alive = Hh["alive"].all(axis=0)
    peak = Hh["tilt"].max(axis=0)
    pool = np.flatnonzero(alive)
    if pool.size == 0:  # nothing survived the whole clip; fall back to all envs
        pool = np.arange(peak.size)
    median_env = int(pool[np.argsort(peak[pool])[pool.size // 2]])

    render(Hh, mj, median_env, args.out, args.checkpoint, args.regime,
           (args.vx, args.vy, args.wz))

    summary = {
        "checkpoint": args.checkpoint,
        "regime": args.regime,
        "command": {"vx": args.vx, "vy": args.vy, "wz": args.wz},
        "n_envs": args.num_envs,
        "seed": args.seed,
        "survival_rate": round(float(alive.mean()), 4),
        "rendered_env": median_env,
        "peak_tilt_deg": {"median_env": round(float(peak[median_env]), 2),
                          "across_envs_median": round(float(np.median(peak)), 2),
                          "worst_env": round(float(peak.max()), 2)},
        "hand_err_cm": {"L_mean": round(float(Hh["errL"].mean() * 100), 2),
                        "R_mean": round(float(Hh["errR"].mean() * 100), 2)},
        "applied_force_N": {
            "L_mean": round(float(np.linalg.norm(Hh["fL"], axis=-1).mean()), 2),
            "R_mean": round(float(np.linalg.norm(Hh["fR"], axis=-1).mean()), 2),
            "L_peak": round(float(np.linalg.norm(Hh["fL"], axis=-1).max()), 2),
            "R_peak": round(float(np.linalg.norm(Hh["fR"], axis=-1).max()), 2)},
        "measured_vx_mean": round(float(Hh["velx"].mean()), 4),
        "video": args.out,
    }
    side = Path(args.out).with_suffix(".json")
    side.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"WROTE {args.out} + {side}")


if __name__ == "__main__":
    main()
