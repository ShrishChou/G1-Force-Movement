"""Track C, Stage C0: shared benchmark protocol for comparing architectures
A (current dual PPO), B (analytical upper + learned lower), and C (+ upper
residual). Reused as-is by C1 (frozen-checkpoint baseline), C4 (analytical
+ frozen lower under force), and later C6/C8.

Force control: HandForceFieldCommand has no direct Newton-level cfg (see
investigation) -- target_force_b is set directly, regime pinned to CARRY
(world-frame pass-through, no yaw/torso rotation), ramp/hold durations
overridden so scale==1.0 is reached almost immediately and held for the
whole test window (no natural re-sample mid-test), curriculum pinned to
1.0 via cfg so the multiplier is a no-op. This gives an exact, deterministic
steady-state N-newton disturbance rather than the trained random regime.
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
import sys
import json

import torch


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse

from humanoid_carry_mjlab.env_cfg_stage2 import (
    _add_dual_agent_observations,
    _add_dual_agent_rewards,
    unitree_g1_force_reactive_flat_env_cfg,
    LEFT_HAND_SITE,
    RIGHT_HAND_SITE,
)
from humanoid_carry_mjlab.mdp.observations import _resolve_site_ids
from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE, LEFT_ARM_SLICE, RIGHT_ARM_SLICE

DEVICE = "cuda:0"
N_ENVS = 256
SEED = 12345
PRE_FORCE_STEPS = 150   # burn-in + pre-force baseline window
ONSET_STEPS = 200       # ~4s @ 50Hz, within official-analogue duration
POST_STEPS = 300        # long post-removal window (avoids the duration-artifact lesson from Track A)
FORCE_ZERO_S_OVERRIDE = 1e6  # effectively disable the natural re-sample loop during a test window


def build_env():
    cfg = unitree_g1_force_reactive_flat_env_cfg(play=True)
    cfg.scene.num_envs = N_ENVS
    _add_dual_agent_observations(cfg)
    _add_dual_agent_rewards(cfg)
    dist_cfg = cfg.commands["hand_disturbance"]
    dist_cfg.curriculum_gate_mode = "fixed"
    dist_cfg.curriculum_start_scale = 1.0
    # All 4 frozen checkpoints were trained with --hand-tracking-torso-relative
    # (default True in train_dual_agent.py; model_3200's own saved run_metadata
    # confirms "hand_tracking_frame": "torso"). play=True's base cfg leaves the
    # command term at its class default (torso_relative=False), which both
    # silently changes the actual frame `target_local`/`_ref_pose` operate in
    # AND trips MultiAgentOnPolicyRunner.load's frame-mismatch warning.
    cfg.commands["hand_pose"].torso_relative = True
    # play=True widens the twist command to lin_vel_x=(-0.5,1.0),
    # lin_vel_y=(-0.5,0.5), ang_vel_z=(-0.5,0.5) (g1_base/env_cfg.py) --
    # well outside the Track A-validated safe envelope (vx<=0.5, yaw<=0.1) and
    # randomized per env at reset. Left alone, this benchmark would be
    # confounding "does the checkpoint survive an aggressive random walking
    # command" with the force/hand-tracking comparison Track C actually wants.
    # Pin resampling off here; run_condition() sets the actual fixed value.
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    raw_env = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)
    robot = env.unwrapped.scene["robot"]
    torso_body_id = robot.find_bodies(("torso_link",), preserve_order=True)[0][0]
    left_site_id = _resolve_site_ids(robot, (LEFT_HAND_SITE,))[0]
    right_site_id = _resolve_site_ids(robot, (RIGHT_HAND_SITE,))[0]
    return env, robot, torso_body_id, left_site_id, right_site_id


def pin_deterministic_force(cmd, left_force_n, right_force_n, device):
    """left_force_n/right_force_n: (3,) world-frame Newton vectors, or None
    for zero. regime=CARRY gives an exact world-frame pass-through."""
    n = cmd.target_force_b.shape[0]
    cmd.regime[:] = int(DisturbanceRegime.CARRY)
    cmd._use_spring[:] = False
    lf = torch.zeros(3, device=device) if left_force_n is None else torch.as_tensor(left_force_n, device=device, dtype=torch.float32)
    rf = torch.zeros(3, device=device) if right_force_n is None else torch.as_tensor(right_force_n, device=device, dtype=torch.float32)
    cmd.target_force_b[:, 0, :] = lf
    cmd.target_force_b[:, 1, :] = rf
    cmd.ramp_duration[:] = cmd._env.step_dt  # reach scale=1.0 in ~1 step
    cmd.hold_duration[:] = FORCE_ZERO_S_OVERRIDE  # hold plateau effectively forever
    cmd.phase_timer[:] = 0.0


def pin_velocity_command(cmd, vx, vy, yaw, device):
    """Fixed vx/vy/yaw for the whole test window -- overrides whatever
    play-mode's wide random range sampled at reset, and disables the
    standing/heading override in _update_command so it isn't stomped on
    mid-episode."""
    n = cmd.vel_command_b.shape[0]
    cmd.vel_command_b[:, 0] = vx
    cmd.vel_command_b[:, 1] = vy
    cmd.vel_command_b[:, 2] = yaw
    cmd.is_standing_env[:] = False
    if hasattr(cmd, "is_heading_env"):
        cmd.is_heading_env[:] = False


def zero_force(cmd, device):
    pin_deterministic_force(cmd, None, None, device)
    # phase_timer left at 0 with scale ramping instantly to 1.0 over target_force_b=0 -> net force stays 0


def randomize_onset(cmd, device):
    """Per-env phase_timer randomized uniformly over the full disturbance
    cycle length right after reset -- this project's own established
    'RANDOM_ONSET' mechanism (PLAN_LOG.md 2026-07-22/23), reproduced here
    since the original ad hoc script isn't in the repo."""
    n = cmd.target_force_b.shape[0]
    cycle_len = 2.0 * cmd.ramp_duration + cmd.hold_duration + 0.5
    cmd.phase_timer[:] = torch.rand(n, device=device) * cycle_len


def hand_errors(env, robot, left_site_id, right_site_id):
    hand_pose_term = env.unwrapped.command_manager.get_term("hand_pose")
    left_target = hand_pose_term.target_local(0)
    right_target = hand_pose_term.target_local(1)
    # actual local position (torso- or pelvis-frame per term.torso_relative), matching _hand_error's own convention
    from humanoid_carry_mjlab.mdp.observations import _ref_pose
    ref_pos_w, ref_quat_w = _ref_pose(env.unwrapped)
    left_pos_w = robot.data.site_pos_w[:, left_site_id, :]
    right_pos_w = robot.data.site_pos_w[:, right_site_id, :]
    left_local = quat_apply_inverse(ref_quat_w, left_pos_w - ref_pos_w)
    right_local = quat_apply_inverse(ref_quat_w, right_pos_w - ref_pos_w)
    left_err = torch.norm(left_local - left_target, dim=-1)
    right_err = torch.norm(right_local - right_target, dim=-1)
    return left_err, right_err, left_pos_w, right_pos_w


def vel_errors(env, robot):
    twist = env.unwrapped.command_manager.get_command("twist")
    v_cmd = twist[:, :2]
    yaw_cmd = twist[:, 2] if twist.shape[-1] > 2 else torch.zeros_like(twist[:, 0])
    v_actual = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)[:, :2]
    yaw_actual = robot.data.root_link_ang_vel_b[:, 2]
    vx_err = (v_actual[:, 0] - v_cmd[:, 0]).abs()
    vy_err = (v_actual[:, 1] - v_cmd[:, 1]).abs()
    yaw_err = (yaw_actual - yaw_cmd).abs()
    return vx_err, vy_err, yaw_err


def tilt_deg(robot):
    """Lean-from-vertical only, via projected_gravity_b (this project's own
    convention, see rewards.py's body_orientation_l2) -- NOT the full
    quaternion-angle-from-identity, which conflates yaw with actual tipping
    (a robot yawing in place while perfectly upright would register as a
    large 'tilt' under that formula)."""
    g_b = robot.data.projected_gravity_b
    cos_tilt = (-g_b[:, 2]).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos_tilt))


def action_saturation_per_group(full_action):
    return {
        "left_arm": (full_action[:, LEFT_ARM_SLICE].abs() >= 1.0).float().mean().item(),
        "right_arm": (full_action[:, RIGHT_ARM_SLICE].abs() >= 1.0).float().mean().item(),
        "leg_waist": (full_action[:, LEG_WAIST_SLICE].abs() >= 1.0).float().mean().item(),
    }


def stance_width(robot):
    """Foot lateral separation, approximated via ankle_roll body y-positions
    in the pelvis frame (same convention used elsewhere in this project)."""
    left_id = robot.find_bodies(("left_ankle_roll_link",), preserve_order=True)[0][0]
    right_id = robot.find_bodies(("right_ankle_roll_link",), preserve_order=True)[0][0]
    left_pos = robot.data.body_link_pos_w[:, left_id, :]
    right_pos = robot.data.body_link_pos_w[:, right_id, :]
    return torch.norm((left_pos - right_pos)[:, :2], dim=-1)


def run_condition(action_fn, env, robot, torso_body_id, left_site_id, right_site_id,
                   force_spec, label, condition_type="fixed", vx_cmd=0.0):
    """force_spec: None (zero), (left_N, right_N) tuple, or 'randomized'.
    condition_type: 'fixed' | 'randomized_onset'. Returns a metrics dict."""
    device = env.device
    torch.manual_seed(SEED)
    cmd = env.unwrapped.command_manager.get_term("hand_disturbance")
    twist_cmd = env.unwrapped.command_manager.get_term("twist")
    with torch.inference_mode():
        obs, _ = env.reset()
        pin_velocity_command(twist_cmd, vx_cmd, 0.0, 0.0, device)

        if force_spec is None:
            zero_force(cmd, device)
        else:
            left_n, right_n = force_spec
            pin_deterministic_force(cmd, left_n, right_n, device)
        if condition_type == "randomized_onset":
            randomize_onset(cmd, device)

        tm = env.unwrapped.termination_manager
        upright_mask = torch.ones(N_ENVS, dtype=torch.bool, device=device)
        left_errs, right_errs, vx_errs, vy_errs, yaw_errs, tilts = [], [], [], [], [], []
        arm_sats, stance_widths = [], []
        pre_left_pos = pre_right_pos = None
        max_disp_left = torch.zeros(N_ENVS, device=device)
        max_disp_right = torch.zeros(N_ENVS, device=device)
        recovery_step = None
        baseline_left_err = baseline_right_err = None

        total_steps = PRE_FORCE_STEPS + ONSET_STEPS + POST_STEPS
        for step in range(total_steps):
            action = action_fn(obs)
            obs, _, dones, _ = env.step(action.to(device))
            if bool(dones.any()):
                dones_mask = dones.bool()
                fell = tm.get_term("fell_over")
                upright_mask[dones_mask & fell] = False

            left_err, right_err, left_pos, right_pos = hand_errors(env, robot, left_site_id, right_site_id)
            vx_err, vy_err, yaw_err = vel_errors(env, robot)
            t_deg = tilt_deg(robot)
            arm_sat = action_saturation_per_group(action)
            sw = stance_width(robot)

            if step == PRE_FORCE_STEPS - 1:
                pre_left_pos, pre_right_pos = left_pos.clone(), right_pos.clone()
                baseline_left_err, baseline_right_err = left_err.clone(), right_err.clone()
            if step >= PRE_FORCE_STEPS:
                if pre_left_pos is not None:
                    max_disp_left = torch.maximum(max_disp_left, torch.norm(left_pos - pre_left_pos, dim=-1))
                    max_disp_right = torch.maximum(max_disp_right, torch.norm(right_pos - pre_right_pos, dim=-1))
            if step >= PRE_FORCE_STEPS + ONSET_STEPS and recovery_step is None and baseline_left_err is not None:
                within_tol = ((left_err - baseline_left_err).abs() < 0.02).float().mean() > 0.8
                if within_tol:
                    recovery_step = step - (PRE_FORCE_STEPS + ONSET_STEPS)

            if step >= PRE_FORCE_STEPS:
                left_errs.append(left_err); right_errs.append(right_err)
                vx_errs.append(vx_err); vy_errs.append(vy_err); yaw_errs.append(yaw_err)
                tilts.append(t_deg); arm_sats.append(arm_sat); stance_widths.append(sw.mean().item())

        left_errs_t = torch.stack(left_errs); right_errs_t = torch.stack(right_errs)
        vx_t = torch.stack(vx_errs); vy_t = torch.stack(vy_errs); yaw_t = torch.stack(yaw_errs)
        tilt_t = torch.stack(tilts)

        result = {
            "label": label,
            "left_hand_err_mean": left_errs_t.mean().item(),
            "right_hand_err_mean": right_errs_t.mean().item(),
            "max_disp_left_mean": max_disp_left.mean().item(),
            "max_disp_right_mean": max_disp_right.mean().item(),
            "vx_err_mean": vx_t.mean().item(),
            "vy_err_mean": vy_t.mean().item(),
            "yaw_err_mean": yaw_t.mean().item(),
            "fall_rate": 1.0 - (upright_mask.float().mean().item()),
            "max_tilt_mean": tilt_t.max(dim=0).values.mean().item(),
            "final_tilt_mean": tilt_t[-1].mean().item(),
            "recovery_step": recovery_step,
            "mean_stance_width": sum(stance_widths) / len(stance_widths),
            "mean_arm_sat_left": sum(s["left_arm"] for s in arm_sats) / len(arm_sats),
            "mean_arm_sat_right": sum(s["right_arm"] for s in arm_sats) / len(arm_sats),
            "mean_leg_sat": sum(s["leg_waist"] for s in arm_sats) / len(arm_sats),
        }
        return result


CONDITIONS = [
    ("no_force", None, "fixed"),
    ("20N_left", ([0.0, 20.0, 0.0], None), "fixed"),
    ("40N_left", ([0.0, 40.0, 0.0], None), "fixed"),
    ("20N_symopp", ([0.0, 20.0, 0.0], [0.0, -20.0, 0.0]), "fixed"),
    ("40N_symopp", ([0.0, 40.0, 0.0], [0.0, -40.0, 0.0]), "fixed"),
    ("40N_left_random_onset", ([0.0, 40.0, 0.0], None), "randomized_onset"),
]


def run_all_conditions(action_fn, env, robot, torso_body_id, left_site_id, right_site_id, tag):
    results = {}
    for name, force_spec, cond_type in CONDITIONS:
        print(f"  running condition: {tag}/{name}")
        results[name] = run_condition(action_fn, env, robot, torso_body_id, left_site_id, right_site_id,
                                       force_spec, f"{tag}/{name}", condition_type=cond_type)
        print(f"    {results[name]}")
    return results
