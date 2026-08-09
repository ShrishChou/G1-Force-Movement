"""Architecture B (Track C) fresh-process ABLATION-evaluation worker
(balance-reward-mode ablation, 2026-07-24; the modes formerly labelled
A/B/C/D -- see DEPLOYMENT_CONTRACT.md) -- extends
V2 (2026-07-24): adds the remaining spec'd hand-tracking metrics --
steady-state hand error, max hand error after target resampling, and
world-frame hand displacement. NOTE on "torso-relative hand error":
that is ALREADY what left/right_hand_err_mean measure -- tcb.hand_errors
computes the error via _ref_pose, which resolves to the TORSO frame
whenever the hand_pose command term is torso_relative (which Architecture
B always sets). So it is re-exported here under an explicit
torso_relative_* alias rather than recomputed, to avoid implying a second,
different quantity exists.

Derived from archB_milestone_eval.py with the torso-bias diagnostic set requested
alongside the ZMP/capture-point work: ZMP lateral offset, CoM lateral
offset, L/R vertical load difference, hip/ankle action asymmetry (on top
of the already-present signed roll mean/std, foot-height asymmetry,
stance width). ALWAYS builds the env with include_balance_observations=
True (regardless of which ablation branch the checkpoint came from) so
these diagnostics are available uniformly across every balance-reward
mode -- only the
ACTOR is loaded from the checkpoint (critic skipped), since a plain-
Ablation-A checkpoint's critic is narrower (125-dim, no balance
observations) than this eval env's own critic (151-dim) and evaluation
never needs the critic anyway.

Usage: python3 archB_ablation_eval.py <checkpoint_path> <condition> <seed> <output_json_path>
  condition in {"condition_D", "fixed_symmetric_zero_vel", "vx_walking", "independent_lr_hand"}

All conditions run at ZERO external force (Stage 1: lower-policy
compatibility adaptation only, no force/estimator yet, per instruction).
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
import sys

import torch


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
import track_c_benchmark as tcb  # hand_errors/vel_errors/tilt_deg/stance_width/action_saturation_per_group
from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE
from humanoid_carry_mjlab.env_cfg_archB import build_analytical_upper_env_cfg
from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime
from humanoid_carry_mjlab.mdp.observations import _ref_pose, _resolve_site_ids
from humanoid_carry_mjlab.rl.analytical_upper_env import FrozenAnalyticalUpperEnvWrapper
from humanoid_carry_mjlab.rl.analytical_upper_runner import AnalyticalUpperOnPolicyRunner
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse

DEVICE = "cuda:0"
N_ENVS = 128
STEADY_STATE_MIN_STEPS = 50  # ~1.0s at 20ms step_dt
N_STEPS = 400  # ~8s @ 50Hz -- long enough to reveal a persistent lean/drift, short enough for a fast fresh-process eval

# --- D-01 -------------------------------------------------------------------
# Every aggregate except fall_rate used to average over ALL (timestep, env)
# pairs, which silently mixes in (a) the steps after an env fell and (b) the
# steps of the NEW episode mjlab auto-spawns in that same env slot. These
# helpers restrict an aggregate to the (timestep, env) pairs that were still
# inside the ORIGINAL upright episode, and always return the surviving sample
# count so a number computed from a handful of samples is visibly
# untrustworthy instead of silently confident.
NAN = float("nan")


def _masked_mean(series, alive_t):
    """D-01: mean over ALIVE (timestep, env) samples only.
    Returns (value, n_alive); value is NaN -- never 0.0, never a silent
    skip -- when no sample is alive."""
    x = torch.stack(series)
    n = int(alive_t.sum().item())
    if n == 0:
        return NAN, 0
    return x[alive_t].mean().item(), n


def _masked_std(series, alive_t):
    """D-01: std over ALIVE samples only; NaN with fewer than 2 samples."""
    x = torch.stack(series)
    n = int(alive_t.sum().item())
    if n < 2:
        return NAN, n
    return x[alive_t].std().item(), n


def _masked_per_env_max_mean(series, alive_t):
    """D-01: per-env max over that env's ALIVE timesteps, then mean over the
    envs that had at least one alive timestep. Returns (value, n_envs)."""
    x = torch.stack(series)
    has_any = alive_t.any(dim=0)
    if not bool(has_any.any()):
        return NAN, 0
    per_env_max = torch.where(alive_t, x, torch.full_like(x, float("-inf"))).max(dim=0).values
    return per_env_max[has_any].mean().item(), int(has_any.sum().item())


def _add_alive_metrics(result, series_map, std_keys, alive_t):
    """D-01: add "<key>_alive" / "<key>_n_alive" next to each pre-existing
    unmasked key. The original keys are deliberately left untouched so old and
    new numbers stay distinguishable and are never silently swapped."""
    for key, series in series_map.items():
        fn = _masked_std if key in std_keys else _masked_mean
        value, n = fn(series, alive_t)
        result[f"{key}_alive"] = value
        result[f"{key}_n_alive"] = n


def _cat_mean(chunks):
    """D-01: (mean, n) over a ragged list of 1-D tensors; NaN when empty."""
    if not chunks:
        return NAN, 0
    flat = torch.cat(chunks)
    return flat.mean().item(), int(flat.numel())


def pin_zero_force(env, device):
    cmd = env.unwrapped.command_manager.get_term("hand_disturbance")
    cmd.regime[:] = int(DisturbanceRegime.CARRY)
    cmd._use_spring[:] = False
    cmd.target_force_b[:] = 0.0
    cmd.ramp_duration[:] = env.unwrapped.step_dt
    cmd.hold_duration[:] = 1e6
    cmd.phase_timer[:] = 0.0


def pin_velocity(env, vx, vy, yaw, device):
    twist_cmd = env.unwrapped.command_manager.get_term("twist")
    twist_cmd.vel_command_b[:, 0] = vx
    twist_cmd.vel_command_b[:, 1] = vy
    twist_cmd.vel_command_b[:, 2] = yaw
    twist_cmd.is_standing_env[:] = False
    if hasattr(twist_cmd, "is_heading_env"):
        twist_cmd.is_heading_env[:] = False


def freeze_hand_pose_resampling(hand_pose_term):
    hand_pose_term.time_left[:] = 1e6


def set_neutral_target(hand_pose_term, robot, left_site_id, right_site_id, device):
    ref_pos_w, ref_quat_w = _ref_pose(hand_pose_term._env, "hand_pose")
    left_pos_w = robot.data.site_pos_w[:, left_site_id, :]
    right_pos_w = robot.data.site_pos_w[:, right_site_id, :]
    hand_pose_term.hand_pose_torso[:, :3] = quat_apply_inverse(ref_quat_w, left_pos_w - ref_pos_w)
    hand_pose_term.hand_pose_torso[:, 3:] = quat_apply_inverse(ref_quat_w, right_pos_w - ref_pos_w)


def set_independent_targets(hand_pose_term, device):
    """Deliberately ASYMMETRIC (not mirrored, not neutral) left/right
    targets, within HAND_WORKSPACE's validated-reachable range
    (x in [0.20,0.50], y in [-0.35,0.35] left+/right-, z in [-0.15,0.35]).
    Tests whether the lower policy can support independently-different
    per-hand demands, not just a symmetric/neutral pose."""
    n = hand_pose_term.hand_pose_torso.shape[0]
    left = torch.tensor([0.30, 0.25, 0.20], device=device).expand(n, 3)
    right = torch.tensor([0.25, -0.15, -0.05], device=device).expand(n, 3)
    hand_pose_term.hand_pose_torso[:, :3] = left
    hand_pose_term.hand_pose_torso[:, 3:] = right


def signed_roll_pitch_deg(robot):
    """Signed roll/pitch (degrees), NOT the magnitude-only tilt_deg --
    required to detect a persistent ONE-SIDED lean (a nonzero MEAN roll
    across the rollout), which an absolute-tilt metric cannot distinguish
    from symmetric side-to-side sway."""
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_link_quat_w)
    return torch.rad2deg(roll), torch.rad2deg(pitch)


def foot_height_asymmetry(robot):
    """Signed left-minus-right ankle height (m) -- a persistent nonzero
    mean indicates the policy systematically favors one leg (uneven
    weight-bearing), not just per-step noise."""
    left_id = robot.find_bodies(("left_ankle_roll_link",), preserve_order=True)[0][0]
    right_id = robot.find_bodies(("right_ankle_roll_link",), preserve_order=True)[0][0]
    return robot.data.body_link_pos_w[:, left_id, 2] - robot.data.body_link_pos_w[:, right_id, 2]


def lateral_offset_torso_frame(robot, world_xy):
    """Y-component (medial-lateral) of a world-frame (x,y) point,
    expressed relative to the robot's own torso centerline -- 0 means
    perfectly centered under the torso, nonzero means a persistent
    sideways offset (of ZMP or CoM) that a world-frame Y coordinate alone
    couldn't distinguish from the robot simply having turned to face a
    different way."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    torso_ids, _ = robot.find_bodies(("torso_link",), preserve_order=True)
    torso_id = int(torso_ids[0])
    torso_pos_xy = robot.data.body_link_pos_w[:, torso_id, :2]
    torso_quat = robot.data.body_link_quat_w[:, torso_id, :]
    rel_xy = world_xy - torso_pos_xy
    rel_xyz = torch.cat([rel_xy, torch.zeros_like(rel_xy[:, :1])], dim=-1)
    local = quat_apply_inverse(torso_quat, rel_xyz)
    return local[:, 1]


def foot_slip_speed(robot, left_contact, right_contact):
    """Horizontal (xy) speed of each foot WHILE that foot is in contact
    (m/s) -- a genuinely non-slipping stance foot should read ~0; masked
    to 0 for a non-contacting foot (no slip to speak of if it's not
    touching anything). Returns the mean over both feet, weighted by
    which is actually in contact this step."""
    left_id = robot.find_bodies(("left_ankle_roll_link",), preserve_order=True)[0][0]
    right_id = robot.find_bodies(("right_ankle_roll_link",), preserve_order=True)[0][0]
    left_speed = robot.data.body_link_lin_vel_w[:, left_id, :2].norm(dim=-1)
    right_speed = robot.data.body_link_lin_vel_w[:, right_id, :2].norm(dim=-1)
    left_masked = left_speed * left_contact.float()
    right_masked = right_speed * right_contact.float()
    n_contact = left_contact.float() + right_contact.float()
    return (left_masked + right_masked) / n_contact.clamp(min=1.0)


def hip_ankle_action_asymmetry(lower_action):
    """(hip_asym, ankle_asym): mean |left-right| action difference for
    the hip_pitch/roll/yaw triplet (indices 0:3 vs 6:9) and the
    ankle_pitch/roll pair (indices 4:6 vs 10:12), per
    residual_actor.LEG_WAIST_JOINT_NAMES' documented order. Knee (index
    3/9) deliberately excluded from both -- the request asks for "hip AND
    ankle" specifically, not the whole leg."""
    hip_asym = (lower_action[:, 0:3] - lower_action[:, 6:9]).abs().mean(dim=-1)
    ankle_asym = (lower_action[:, 4:6] - lower_action[:, 10:12]).abs().mean(dim=-1)
    return hip_asym, ankle_asym


def main():
    ckpt_path, condition, seed_s, out_path = sys.argv[1:5]
    seed = int(seed_s)
    torch.manual_seed(seed)

    # Always balance-observation-enabled (uniform diagnostics across all
    # every balance-reward mode); balance REWARD terms are irrelevant for eval
    # (deterministic rollout doesn't consume rewards), so left at "none".
    cfg = build_analytical_upper_env_cfg(
        play=True, include_balance_observations=True, balance_reward_mode="no_balance_shaping"
    )
    cfg.scene.num_envs = N_ENVS
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    raw_env = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)
    wrapped = FrozenAnalyticalUpperEnvWrapper(env)
    robot = env.unwrapped.scene["robot"]
    left_site_id = _resolve_site_ids(robot, (LEFT_HAND_SITE,))[0]
    right_site_id = _resolve_site_ids(robot, (RIGHT_HAND_SITE,))[0]
    hand_pose_term = env.unwrapped.command_manager.get_term("hand_pose")

    train_cfg = {
        "num_steps_per_env": 24, "max_iterations": 1, "save_interval": 1000, "logger": "tensorboard",
        "upload_model": False,
        "lower": None,  # unused for eval; runner just needs _build_agent's architecture, set below
    }
    from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
    from train_dual_agent import _agent_cfg_dict
    base = unitree_g1_ppo_runner_cfg()
    train_cfg["lower"] = _agent_cfg_dict(base, 0.8, 0.1, 1.0, 1e-4, 1e-4, 0.0, 0.0, base.algorithm.num_learning_epochs, base.algorithm.num_mini_batches)

    runner = AnalyticalUpperOnPolicyRunner(wrapped, train_cfg, log_dir=None, device=DEVICE)
    # actor ONLY -- this eval env's critic (151-dim, always balance-aware)
    # may not match an Ablation-A/B checkpoint's own (narrower) critic,
    # and evaluation never consumes the critic anyway.
    runner.load(ckpt_path, load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False}, lower_key="lower")
    runner.lower.eval_mode()

    with torch.inference_mode():
        obs, _ = wrapped.reset()
        pin_zero_force(env, DEVICE)

        if condition == "condition_D":
            pin_velocity(env, 0.0, 0.0, 0.0, DEVICE)
            # normal hand_pose resampling stays active (not frozen)
        elif condition == "fixed_symmetric_zero_vel":
            pin_velocity(env, 0.0, 0.0, 0.0, DEVICE)
            set_neutral_target(hand_pose_term, robot, left_site_id, right_site_id, DEVICE)
            freeze_hand_pose_resampling(hand_pose_term)
        elif condition == "vx_walking":
            pin_velocity(env, 0.2, 0.0, 0.0, DEVICE)
            # normal hand_pose resampling stays active
        elif condition == "independent_lr_hand":
            pin_velocity(env, 0.0, 0.0, 0.0, DEVICE)
            set_independent_targets(hand_pose_term, DEVICE)
            freeze_hand_pose_resampling(hand_pose_term)
        else:
            raise ValueError(f"unknown condition {condition!r}")

        tm = env.unwrapped.termination_manager
        upright_mask = torch.ones(N_ENVS, dtype=torch.bool, device=DEVICE)

        # D-01: per-(timestep, env) ALIVE mask. An env stops being alive at the
        # first step whose `dones` flag is set. `dones` is terminated|truncated
        # and mjlab auto-resets that slot inside step(), so from that step
        # onward every reading in this slot is a fresh-spawn transient
        # belonging to a DIFFERENT episode -- true both for a fall and for a
        # time-out. `fall_rate` deliberately keeps using `upright_mask` alone.
        alive_mask = torch.ones(N_ENVS, dtype=torch.bool, device=DEVICE)
        alive_flags = []
        first_fall_step = torch.full((N_ENVS,), -1, dtype=torch.long, device=DEVICE)

        rolls, pitches, tilts = [], [], []
        left_errs, right_errs, vx_errs, vy_errs, yaw_errs = [], [], [], [], []
        arm_track_errs, foot_asyms, stance_widths = [], [], []
        action_mags, action_deltas = [], []
        leg_sats, arm_sats = [], []
        load_diffs, zmp_lat_offs, com_lat_offs, hip_asyms, ankle_asyms = [], [], [], [], []
        zmp_margins, cp_margins, base_heights, double_support_flags, foot_slips = [], [], [], [], []
        # D-01: per-ENV counterparts of the three series that were only kept as
        # already-env-reduced python floats (stance width, leg/arm saturation).
        # tcb.action_saturation_per_group reduces over envs internally, so its
        # output cannot be alive-masked after the fact.
        stance_widths_env, leg_sats_env, arm_sats_env = [], [], []
        prev_action = None
        # V2 hand-tracking diagnostics. Resample detection: mjlab's
        # CommandManager decrements time_left by dt each step and resets it to a
        # fresh value on resample, so any INCREASE is unambiguously a resample
        # (same trick archB_roll_drift_diagnostic.py validated).
        steps_since_resample = torch.zeros(N_ENVS, device=DEVICE)
        prev_time_left = hand_pose_term.time_left.clone()
        post_resample_peak = torch.zeros(N_ENVS, device=DEVICE)  # running peak within current window
        post_resample_peaks = []   # finalized peaks, one per completed resample window
        steady_errs = []           # mean L/R err, only well after a resample
        prev_left_pos_w = None
        prev_right_pos_w = None
        world_disp = []            # per-step world-frame hand travel (L/R mean)
        # D-01: alive counterparts of the ragged/windowed V2 hand metrics --
        # these are collected at sample time (they cannot be masked afterwards
        # because their per-step length varies).
        steady_errs_alive = []
        world_disp_alive = []      # alive flags aligned 1:1 with world_disp
        post_resample_peaks_alive = []
        window_alive = torch.ones(N_ENVS, dtype=torch.bool, device=DEVICE)

        for step in range(N_STEPS):
            action = runner.lower.act(obs) if False else runner.lower.actor(obs, stochastic_output=False)
            obs, _, dones, _ = wrapped.step(action.to(DEVICE))
            if bool(dones.any()):
                dones_mask = dones.bool()
                fell = tm.get_term("fell_over")
                upright_mask[dones_mask & fell] = False
                # D-01: record the step of each env's FIRST fall while it is
                # still inside its original episode (time_to_failure), then
                # drop every done env -- fall or time-out -- from the alive
                # mask, since mjlab has already respawned that slot.
                newly_fell = dones_mask & fell & alive_mask
                first_fall_step[newly_fell] = step + 1
                alive_mask &= ~dones_mask

            roll_deg, pitch_deg = signed_roll_pitch_deg(robot)
            t_deg = tcb.tilt_deg(robot)
            left_err, right_err, left_pos_w, right_pos_w = tcb.hand_errors(env, robot, left_site_id, right_site_id)
            vx_err, vy_err, yaw_err = tcb.vel_errors(env, robot)
            arm_track_err = wrapped.analytical.last_arm_tracking_error.abs().mean(dim=-1)
            foot_asym = foot_height_asymmetry(robot)
            sw = tcb.stance_width(robot)

            # Full 29-dim composed action for saturation (matches
            # tcb.action_saturation_per_group's expected input); lower-only
            # slice for magnitude/change (this eval's own agent action).
            full_action = env.unwrapped.action_manager.action
            sat = tcb.action_saturation_per_group(full_action)
            # D-01: same quantities as `sat`, kept PER ENV so they can be
            # alive-masked (identical value once averaged over all envs).
            leg_sat_env = (full_action[:, tcb.LEG_WAIST_SLICE].abs() >= 1.0).float().mean(dim=-1)
            arm_sat_env = (
                (full_action[:, tcb.LEFT_ARM_SLICE].abs() >= 1.0).float().mean(dim=-1)
                + (full_action[:, tcb.RIGHT_ARM_SLICE].abs() >= 1.0).float().mean(dim=-1)
            ) / 2.0
            action_mag = action.abs().mean(dim=-1)
            action_delta = (action - prev_action).abs().mean(dim=-1) if prev_action is not None else torch.zeros_like(action_mag)
            prev_action = action.clone()

            b = wrapped.balance
            load_diff = b.last_left_grf_z - b.last_right_grf_z
            zmp_lat = lateral_offset_torso_frame(robot, b.last_zmp_xy)
            com_lat = lateral_offset_torso_frame(robot, b.last_com_pos[:, :2])
            hip_asym, ankle_asym = hip_ankle_action_asymmetry(action)
            from humanoid_carry_mjlab.rl.balance_computer import SUPPORT_DOUBLE
            double_support = (b.last_support_phase == SUPPORT_DOUBLE).float()
            slip = foot_slip_speed(robot, b.last_left_contact, b.last_right_contact)
            base_height = robot.data.root_link_pos_w[:, 2]

            # --- V2 hand diagnostics ---
            mean_err = (left_err + right_err) / 2.0
            resampled = hand_pose_term.time_left > prev_time_left
            prev_time_left = hand_pose_term.time_left.clone()
            # Close out the window that just ended: its peak is a completed
            # post-resample transient. Only count envs that actually had a
            # window (steps_since_resample > 0) so step 0 isn't a fake event.
            if bool(resampled.any()):
                finished = resampled & (steps_since_resample > 0)
                if bool(finished.any()):
                    post_resample_peaks.append(post_resample_peak[finished].clone())
                    # D-01: a window is only a real post-resample transient if
                    # the env stayed alive through ALL of it; otherwise the
                    # peak is contaminated by a fall or by the fresh-spawn
                    # state of the next episode.
                    finished_alive = finished & window_alive & alive_mask
                    if bool(finished_alive.any()):
                        post_resample_peaks_alive.append(post_resample_peak[finished_alive].clone())
                post_resample_peak = torch.where(resampled, mean_err, post_resample_peak)
                # D-01: a newly opened window starts with a clean alive record.
                window_alive = torch.where(resampled, torch.ones_like(window_alive), window_alive)
            steps_since_resample = torch.where(resampled, torch.zeros_like(steps_since_resample), steps_since_resample + 1)
            post_resample_peak = torch.maximum(post_resample_peak, mean_err)
            window_alive &= alive_mask  # D-01: fold this step into the current window
            # Steady state = at least STEADY_STATE_MIN_STEPS since the last
            # target change, so the reactive transient is excluded.
            steady_mask = steps_since_resample >= STEADY_STATE_MIN_STEPS
            if bool(steady_mask.any()):
                steady_errs.append(mean_err[steady_mask].clone())
            steady_mask_alive = steady_mask & alive_mask  # D-01
            if bool(steady_mask_alive.any()):
                steady_errs_alive.append(mean_err[steady_mask_alive].clone())
            if prev_left_pos_w is not None:
                dl = torch.norm(left_pos_w - prev_left_pos_w, dim=-1)
                dr = torch.norm(right_pos_w - prev_right_pos_w, dim=-1)
                world_disp.append(((dl + dr) / 2.0).clone())
                # D-01: alive is monotone, so alive at this step implies alive
                # at the previous one -- this flag covers the whole increment.
                world_disp_alive.append(alive_mask.clone())
            prev_left_pos_w = left_pos_w.clone()
            prev_right_pos_w = right_pos_w.clone()

            rolls.append(roll_deg); pitches.append(pitch_deg); tilts.append(t_deg)
            left_errs.append(left_err); right_errs.append(right_err)
            vx_errs.append(vx_err); vy_errs.append(vy_err); yaw_errs.append(yaw_err)
            arm_track_errs.append(arm_track_err); foot_asyms.append(foot_asym)
            stance_widths.append(sw.mean().item())
            action_mags.append(action_mag); action_deltas.append(action_delta)
            leg_sats.append(sat["leg_waist"]); arm_sats.append((sat["left_arm"] + sat["right_arm"]) / 2.0)
            load_diffs.append(load_diff); zmp_lat_offs.append(zmp_lat); com_lat_offs.append(com_lat)
            hip_asyms.append(hip_asym); ankle_asyms.append(ankle_asym)
            zmp_margins.append(b.last_zmp_margin.clone()); cp_margins.append(b.last_cp_margin.clone())
            base_heights.append(base_height); double_support_flags.append(double_support); foot_slips.append(slip)
            # D-01: per-env series + the alive flag for THIS timestep, appended
            # in lockstep with every other series so index t lines up exactly.
            stance_widths_env.append(sw.clone())
            leg_sats_env.append(leg_sat_env)
            arm_sats_env.append(arm_sat_env)
            alive_flags.append(alive_mask.clone())

        roll_t = torch.stack(rolls); pitch_t = torch.stack(pitches); tilt_t = torch.stack(tilts)
        result = {
            "checkpoint": ckpt_path, "condition": condition, "seed": seed,
            "fall_rate": 1.0 - upright_mask.float().mean().item(),
            "roll_deg_mean": roll_t.mean().item(), "roll_deg_std": roll_t.std().item(),
            "pitch_deg_mean": pitch_t.mean().item(), "pitch_deg_std": pitch_t.std().item(),
            "max_tilt_deg_mean": tilt_t.max(dim=0).values.mean().item(),
            "vx_err_mean": torch.stack(vx_errs).mean().item(),
            "vy_err_mean": torch.stack(vy_errs).mean().item(),
            "yaw_err_mean": torch.stack(yaw_errs).mean().item(),
            "left_hand_err_mean": torch.stack(left_errs).mean().item(),
            "right_hand_err_mean": torch.stack(right_errs).mean().item(),
            "arm_tracking_err_mean": torch.stack(arm_track_errs).mean().item(),
            "lower_action_magnitude_mean": torch.stack(action_mags).mean().item(),
            "lower_action_change_mean": torch.stack(action_deltas).mean().item(),
            "stance_width_mean": sum(stance_widths) / len(stance_widths),
            "foot_height_asym_mean": torch.stack(foot_asyms).mean().item(),
            "foot_height_asym_std": torch.stack(foot_asyms).std().item(),
            "leg_waist_saturation_mean": sum(leg_sats) / len(leg_sats),
            "arm_saturation_mean": sum(arm_sats) / len(arm_sats),
            "vertical_load_diff_mean": torch.stack(load_diffs).mean().item(),
            "vertical_load_diff_std": torch.stack(load_diffs).std().item(),
            "zmp_lateral_offset_mean": torch.stack(zmp_lat_offs).mean().item(),
            "com_lateral_offset_mean": torch.stack(com_lat_offs).mean().item(),
            "hip_action_asym_mean": torch.stack(hip_asyms).mean().item(),
            "ankle_action_asym_mean": torch.stack(ankle_asyms).mean().item(),
            "zmp_margin_mean": torch.stack(zmp_margins).mean().item(),
            "capture_point_margin_mean": torch.stack(cp_margins).mean().item(),
            "base_height_mean": torch.stack(base_heights).mean().item(),
            "double_support_fraction": torch.stack(double_support_flags).mean().item(),
            "foot_slip_speed_mean": torch.stack(foot_slips).mean().item(),
            # --- V2 hand-tracking metrics ---
            "steady_state_hand_err_mean": (torch.cat(steady_errs).mean().item() if steady_errs else None),
            "steady_state_hand_err_n_samples": (int(torch.cat(steady_errs).numel()) if steady_errs else 0),
            "max_hand_err_after_resample_mean": (torch.cat(post_resample_peaks).mean().item() if post_resample_peaks else None),
            "max_hand_err_after_resample_max": (torch.cat(post_resample_peaks).max().item() if post_resample_peaks else None),
            "n_resample_events": (int(torch.cat(post_resample_peaks).numel()) if post_resample_peaks else 0),
            "world_frame_hand_displacement_per_step_mean": (torch.stack(world_disp).mean().item() if world_disp else None),
            "world_frame_hand_displacement_total_mean": (torch.stack(world_disp).sum(dim=0).mean().item() if world_disp else None),
            # Explicit alias: this IS the torso-relative error (see header).
            "torso_relative_left_hand_err_mean": torch.stack(left_errs).mean().item(),
            "torso_relative_right_hand_err_mean": torch.stack(right_errs).mean().item(),
        }

        # --- D-01: alive-masked counterparts -------------------------------
        # Every key above (except fall_rate, which is an episode-level count by
        # construction) is an all-timestep average that includes post-fall and
        # post-reset samples. Each gets a "<key>_alive" value restricted to the
        # alive mask plus a "<key>_n_alive" sample count. The unmasked keys are
        # NOT renamed or overwritten, so the two can never be confused.
        alive_t = torch.stack(alive_flags)  # (T, N) bool
        _series_map = {
            "roll_deg_mean": rolls, "roll_deg_std": rolls,
            "pitch_deg_mean": pitches, "pitch_deg_std": pitches,
            "vx_err_mean": vx_errs, "vy_err_mean": vy_errs, "yaw_err_mean": yaw_errs,
            "left_hand_err_mean": left_errs, "right_hand_err_mean": right_errs,
            "torso_relative_left_hand_err_mean": left_errs,
            "torso_relative_right_hand_err_mean": right_errs,
            "arm_tracking_err_mean": arm_track_errs,
            "lower_action_magnitude_mean": action_mags,
            "lower_action_change_mean": action_deltas,
            "stance_width_mean": stance_widths_env,
            "foot_height_asym_mean": foot_asyms, "foot_height_asym_std": foot_asyms,
            "leg_waist_saturation_mean": leg_sats_env,
            "arm_saturation_mean": arm_sats_env,
            "vertical_load_diff_mean": load_diffs, "vertical_load_diff_std": load_diffs,
            "zmp_lateral_offset_mean": zmp_lat_offs,
            "com_lateral_offset_mean": com_lat_offs,
            "hip_action_asym_mean": hip_asyms, "ankle_action_asym_mean": ankle_asyms,
            "zmp_margin_mean": zmp_margins,
            "capture_point_margin_mean": cp_margins,
            "base_height_mean": base_heights,
            "double_support_fraction": double_support_flags,
            "foot_slip_speed_mean": foot_slips,
        }
        _std_keys = {"roll_deg_std", "pitch_deg_std", "foot_height_asym_std", "vertical_load_diff_std"}
        _add_alive_metrics(result, _series_map, _std_keys, alive_t)
        # Per-env max over alive timesteps only (not a plain sample mean).
        _max_tilt, _n_max_tilt = _masked_per_env_max_mean(tilts, alive_t)
        result["max_tilt_deg_mean_alive"] = _max_tilt
        result["max_tilt_deg_mean_n_alive"] = _n_max_tilt

        # D-01: alive versions of the ragged/windowed V2 hand metrics.
        _steady_alive_mean, _steady_alive_n = _cat_mean(steady_errs_alive)
        result["steady_state_hand_err_mean_alive"] = _steady_alive_mean
        result["steady_state_hand_err_n_alive"] = _steady_alive_n
        _peak_alive_mean, _peak_alive_n = _cat_mean(post_resample_peaks_alive)
        result["max_hand_err_after_resample_mean_alive"] = _peak_alive_mean
        result["max_hand_err_after_resample_max_alive"] = (
            torch.cat(post_resample_peaks_alive).max().item() if post_resample_peaks_alive else NAN
        )
        result["n_resample_events_alive"] = _peak_alive_n
        if world_disp_alive and bool(torch.stack(world_disp_alive).any()):
            _wd = torch.stack(world_disp)
            _wda = torch.stack(world_disp_alive)
            _has_any = _wda.any(dim=0)
            result["world_frame_hand_displacement_per_step_mean_alive"] = _wd[_wda].mean().item()
            result["world_frame_hand_displacement_per_step_n_alive"] = int(_wda.sum().item())
            result["world_frame_hand_displacement_total_mean_alive"] = (
                (_wd * _wda.float()).sum(dim=0)[_has_any].mean().item()
            )
            result["world_frame_hand_displacement_total_n_alive"] = int(_has_any.sum().item())
        else:
            result["world_frame_hand_displacement_per_step_mean_alive"] = NAN
            result["world_frame_hand_displacement_per_step_n_alive"] = 0
            result["world_frame_hand_displacement_total_mean_alive"] = NAN
            result["world_frame_hand_displacement_total_n_alive"] = 0

        # D-01: survival accounting. Without this, a policy that falls after a
        # handful of steps can post an excellent alive-masked hand error
        # computed from those few steps and masquerade as accurate.
        _fell_any = first_fall_step >= 0
        _n_fell = int(_fell_any.sum().item())
        result["time_to_failure_steps_mean"] = (
            first_fall_step[_fell_any].float().mean().item() if _n_fell > 0 else NAN
        )
        result["time_to_failure_n_fell"] = _n_fell
        result["alive_steps_mean"] = alive_t.float().sum(dim=0).mean().item()
        result["alive_fraction_overall"] = alive_t.float().mean().item()
        result["n_steps"] = N_STEPS
        result["n_envs"] = N_ENVS

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
