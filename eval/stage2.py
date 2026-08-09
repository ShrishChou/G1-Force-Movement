"""STAGE 2 — three-system ramped force isolation (A/B/C).

Question: Phase 2A showed 2.0x proximal stiffness cuts nominal hand error
0.0988 -> 0.0571 m and loaded (11 N) 0.1845 -> 0.1118 m, but collapses 13 N
backward survival 0.500 -> 0.125. Can damping recover the horizontal survival
without giving back the tracking gain?

Configs (one fresh process each -- stiffness is a global model parameter):
    1.0x Kp, baseline Kd     (reference)
    2.0x Kp, baseline Kd     (Kd unchanged -- underdamped relative to new Kp)
    2.0x Kp, sqrt(2)x Kd     (the "critically-matched" convention)
    2.0x Kp, 2.0x Kd         (over-damped relative to convention)

Force conditions (env-sliced within a process, ramped schedule):
    zero-force walking / 11 N down / 13 N back / 13 N lateral

BALANCE INSTRUMENTATION — this run wires `w.balance` for real. An earlier
protocol shipped a `loaddiff` placeholder that returned zeros; that was never a
result. Here the BalanceComputer handle is asserted non-None at startup and the
run aborts if it is missing, so a zero column can never be mistaken for data.

Reported per (config, condition): nominal/loaded hand error, force-induced
displacement, survival, task success, torso pitch/roll/angular velocity,
shoulder+elbow joint error and velocity, torque and saturation, directional CoP
(ZMP) and capture-point margins, TIME OF FIRST SUPPORT-MARGIN CROSSING, and
time to failure.

Usage: phase2c.py <ckpt> <out.json> <kp_mult> <kd_mult>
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

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from humanoid_carry_mjlab.env_cfg_archB import build_analytical_upper_env_cfg
from humanoid_carry_mjlab.mdp.force_field import DisturbanceRegime
from humanoid_carry_mjlab.mdp.observations import _ref_pose
from humanoid_carry_mjlab.rl.analytical_upper_env import FrozenAnalyticalUpperEnvWrapper
from humanoid_carry_mjlab.rl.analytical_upper_runner import AnalyticalUpperOnPolicyRunner
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply
from train_analytical_upper import build_lower_agent_cfg_dict

DEVICE = "cuda:0"
PER = 32
DT = 0.02
T_SETTLE, T_RAMP, T_HOLD, T_REL, T_REC = 2.0, 3.0, 6.0, 2.0, 2.0
T_TOTAL = T_SETTLE + T_RAMP + T_HOLD + T_REL + T_REC
EVERY = 5
COND = {"F0": (0.0, (0, 0, 0)), "F11_down": (11.0, (0, 0, -1))}
for _L in (9.0, 11.0, 13.0, 15.0):          # horizontal transition curve for F50
    COND[f"F{_L:g}_back"] = (_L, (-1, 0, 0))
    COND[f"F{_L:g}_lat"] = (_L, (0, 1, 0))
COND["F13_asym"] = (13.0, (0, 0, -1))       # one hand only; zeroed below
COND["F13_oppose"] = (13.0, (0, -1, 0))     # right hand mirrored below
HL, HR = (0.35, 0.10, 0.10), (0.35, -0.10, 0.10)
PROX = ("shoulder_pitch", "elbow")
ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
         "wrist_roll", "wrist_pitch", "wrist_yaw")
D_HAND_MAX, ROLL_MAX = 0.10, 15.0


def sched(t):
    if t < T_SETTLE: return 0.0
    if t < T_SETTLE + T_RAMP: return (t - T_SETTLE) / T_RAMP
    if t < T_SETTLE + T_RAMP + T_HOLD: return 1.0
    if t < T_SETTLE + T_RAMP + T_HOLD + T_REL:
        return 1.0 - (t - T_SETTLE - T_RAMP - T_HOLD) / T_REL
    return 0.0


def main():
    ckpt, out_path, kp_m, kd_m = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    LABEL = sys.argv[5] if len(sys.argv) > 5 else "sys"
    pw, phys = 0.03, True
    torch.manual_seed(0)
    conds = list(COND)
    N = len(conds) * PER
    steps = int(T_TOTAL / DT)

    cfg = build_analytical_upper_env_cfg(
        play=True, include_balance_observations=True, balance_reward_mode="no_balance_shaping")
    cfg.scene.num_envs = N
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    cfg.commands["hand_pose"].resampling_time_range = (1e6, 1e6)
    cfg.episode_length_s = T_TOTAL + 5.0
    raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = RslRlVecEnvWrapper(raw, clip_actions=1.0)
    sim = env.unwrapped.sim
    mj = sim.mj_model

    act_idx = {}
    for i in range(mj.nu):
        nm = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
        act_idx[nm.replace("robot/", "")] = i
    gain_t = wp.to_torch(sim.wp_model.actuator_gainprm)
    bias_t = wp.to_torch(sim.wp_model.actuator_biasprm)
    touched = []
    for nm, i in act_idx.items():
        if not ("left" in nm or "right" in nm):
            continue
        if not any(f"_{k}_joint" in nm for k in PROX):
            continue
        if kp_m != 1.0 or kd_m != 1.0:
            gain_t[0, i, 0] *= kp_m
            bias_t[0, i, 1] *= kp_m
            bias_t[0, i, 2] *= kd_m
            touched.append(nm)
    if kp_m == 1.0 and kd_m == 1.0:
        touched = ["<none: 1x baseline>"]
    else:
        assert len(touched) == 4, f"expected 4 proximal actuators, touched {touched}"

    w = FrozenAnalyticalUpperEnvWrapper(env, physical_arm_action=phys, posture_weight=pw)
    ctl = w.analytical
    bal = w.balance
    assert bal is not None, "BalanceComputer handle missing -- refusing to emit zero columns"
    robot = env.unwrapped.scene["robot"]
    for side, attr in (("left", "_left"), ("right", "_right")):
        ids = [act_idx[f"{side}_{j}_joint"] for j in ARM_J]
        new_k = torch.tensor([float(gain_t[0, i, 0]) for i in ids], device=DEVICE)
        setattr(ctl, f"{attr}_stiffness", new_k)
        tau = getattr(ctl, f"{attr}_tau_max")
        setattr(ctl, f"{attr}_max_dq_torque", (0.8 * tau) / new_k.clamp(min=1e-6))

    hp = env.unwrapped.command_manager.get_term("hand_pose")
    tw = env.unwrapped.command_manager.get_term("twist")
    fc = env.unwrapped.command_manager.get_term("hand_disturbance")
    idx = {c: slice(i * PER, (i + 1) * PER) for i, c in enumerate(conds)}
    lsid, rsid = ctl._left_site_id, ctl._right_site_id
    fr = torch.as_tensor(mj.actuator_forcerange[:, 1], device=DEVICE, dtype=torch.float32)
    arm_ids = ctl._arm_actuator_ids
    JP = {n: list(robot.joint_names[ARM_SLICE]).index(f"left_{n}_joint") for n in PROX}

    def pin(t):
        s = sched(t)
        fc.regime[:] = int(DisturbanceRegime.CARRY); fc._use_spring[:] = False
        fc.ramp_duration[:] = 0.5; fc.hold_duration[:] = 1e9; fc.phase_timer[:] = 1.0
        fc.target_force_b[:] = 0.0
        for c, sl in idx.items():
            f, u = COND[c]
            for k in range(3):
                fc.target_force_b[sl, :, k] = u[k] * f * s
            if c == "F13_asym":                       # LEFT hand only
                fc.target_force_b[sl, 1, :] = 0.0
            elif c == "F13_oppose":                   # hands pull apart
                fc.target_force_b[sl, 1, 1] = -u[1] * f * s
        tw.vel_command_b[:, 0] = 0.4; tw.vel_command_b[:, 1] = 0.0; tw.vel_command_b[:, 2] = 0.0
        tw.is_standing_env[:] = False
        if hasattr(tw, "is_heading_env"): tw.is_heading_env[:] = False
        hp.time_left[:] = 1e6
        for k in range(3):
            hp.hand_pose_torso[:, k] = HL[k]; hp.hand_pose_torso[:, 3 + k] = HR[k]

    tc = {"num_steps_per_env": 24, "max_iterations": 1, "save_interval": 1000,
          "logger": "tensorboard", "upload_model": False, "lower": build_lower_agent_cfg_dict()}
    r = AnalyticalUpperOnPolicyRunner(w, tc, log_dir=None, device=DEVICE)
    r.load(ckpt, load_cfg={"actor": True, "critic": False, "optimizer": False,
                           "iteration": False}, lower_key="lower")
    r.lower.eval_mode()

    def kin():
        with wp.ScopedDevice(sim.wp_device):
            mjwarp.kinematics(sim.wp_model, sim.wp_data)

    K = ("err", "trk", "pitch", "roll", "angvel", "alive", "sat", "tau",
         "zmpm", "cpm", "grfdiff", "grfL", "grfR", "spq", "elq", "spv", "elv",
         "vxe", "stance")
    H = {k: [] for k in K}
    with torch.inference_mode():
        obs, _ = w.reset(); pin(0.0)
        tm = env.unwrapped.termination_manager
        alive = torch.ones(N, dtype=torch.bool, device=DEVICE)
        t_fail = torch.full((N,), float("nan"), device=DEVICE)
        t_cross = torch.full((N,), float("nan"), device=DEVICE)
        prev_q = robot.data.joint_pos[:, ARM_SLICE].clone()
        for i in range(steps):
            t = i * DT
            act = r.lower.actor(obs, stochastic_output=False)
            obs, _, dones, _ = w.step(act.to(DEVICE))
            if bool(dones.any()):
                newly = dones.bool() & tm.get_term("fell_over") & alive
                t_fail[newly] = t
                alive &= ~newly
            # first support-margin crossing (ZMP outside support polygon)
            if t > T_SETTLE:
                cross = (bal.last_zmp_margin < 0.0) & bal.last_support_valid \
                        & torch.isnan(t_cross) & alive
                t_cross[cross] = t
            pin(t)
            if i % EVERY: continue
            rp, rq = _ref_pose(env.unwrapped, "hand_pose")
            q = robot.data.root_link_quat_w
            tl = rp + quat_apply(rq, hp.target_local(0)); tr = rp + quat_apply(rq, hp.target_local(1))
            al = robot.data.site_pos_w[:, lsid, :]; ar = robot.data.site_pos_w[:, rsid, :]
            q_raw = ctl.last_q_cmd_arm
            an = (q_raw - ctl._offset_arm) / ctl._scale_arm
            q_eff = an.clamp(-1, 1) * ctl._scale_arm + ctl._offset_arm
            q_meas = robot.data.joint_pos[:, ARM_SLICE]
            qsav = sim.data.qpos.clone()
            tk = []
            for si, (adr, sid, sl) in enumerate(
                    ((ctl._left_qpos_adr.long(), lsid, slice(0, 7)),
                     (ctl._right_qpos_adr.long(), rsid, slice(7, 14)))):
                meas = robot.data.site_pos_w[:, sid, :].clone()
                sim.data.qpos[:, adr] = q_eff[:, sl]; kin()
                tk.append(torch.norm(robot.data.site_pos_w[:, sid, :] - meas, dim=-1))
            sim.data.qpos[:] = qsav; kin()
            af = sim.data.actuator_force[:, arm_ids].abs()
            dq = (q_meas - prev_q).abs() / (EVERY * DT)
            H["err"].append(((torch.norm(tl-al,dim=-1)+torch.norm(tr-ar,dim=-1))/2).cpu().numpy())
            H["trk"].append(torch.stack(tk).mean(0).cpu().numpy())
            H["pitch"].append(torch.rad2deg(torch.asin(
                (2*(q[:,0]*q[:,2]-q[:,3]*q[:,1])).clamp(-1,1))).cpu().numpy())
            H["roll"].append(torch.rad2deg(torch.atan2(
                2*(q[:,0]*q[:,1]+q[:,2]*q[:,3]), 1-2*(q[:,1]**2+q[:,2]**2))).cpu().numpy())
            H["angvel"].append(robot.data.root_link_ang_vel_b.norm(dim=-1).cpu().numpy())
            H["alive"].append(alive.float().cpu().numpy())
            H["sat"].append((af/fr[arm_ids].clamp(min=1e-6)).max(dim=-1).values.cpu().numpy())
            H["tau"].append(af.mean(dim=-1).cpu().numpy())
            H["zmpm"].append(bal.last_zmp_margin.cpu().numpy())
            H["cpm"].append(bal.last_cp_margin.cpu().numpy())
            H["grfdiff"].append((bal.last_left_grf_z - bal.last_right_grf_z).abs().cpu().numpy())
            H["grfL"].append(bal.last_left_grf_z.cpu().numpy())
            H["grfR"].append(bal.last_right_grf_z.cpu().numpy())
            H["vxe"].append((robot.data.root_link_lin_vel_b[:,0]-tw.vel_command_b[:,0]).abs().cpu().numpy())
            _lf = robot.find_bodies(("left_ankle_roll_link",), preserve_order=True)[0][0]
            _rf = robot.find_bodies(("right_ankle_roll_link",), preserve_order=True)[0][0]
            H["stance"].append((robot.data.body_link_pos_w[:,_lf,1]
                                - robot.data.body_link_pos_w[:,_rf,1]).abs().cpu().numpy())
            H["spq"].append((q_eff-q_meas).abs()[:, JP["shoulder_pitch"]].cpu().numpy())
            H["elq"].append((q_eff-q_meas).abs()[:, JP["elbow"]].cpu().numpy())
            H["spv"].append(dq[:, JP["shoulder_pitch"]].cpu().numpy())
            H["elv"].append(dq[:, JP["elbow"]].cpu().numpy())
            prev_q = q_meas.clone()

    Hh = {k: np.stack(v) for k, v in H.items()}
    tv = np.arange(Hh["err"].shape[0]) * EVERY * DT
    pre = (tv >= 1.0) & (tv < T_SETTLE)
    hold = (tv >= T_SETTLE + T_RAMP + 1.0) & (tv < T_SETTLE + T_RAMP + T_HOLD)
    tf, tc_ = t_fail.cpu().numpy(), t_cross.cpu().numpy()

    res = {"checkpoint": ckpt, "kp_mult": kp_m, "kd_mult": kd_m,
           "actuators_touched": touched, "per_cond": {}}
    for c, sl in idx.items():
        A = Hh["alive"][:, sl].astype(bool)
        aliveH = A[hold].min(axis=0).astype(bool)
        def am(k, win, red=np.mean):
            v, m = Hh[k][win][:, sl], A[win]
            return float(red(v[m])) if m.any() else float("nan")
        # D-07: per-env twin of am() -- identical alive masking, kept per-env so the
        # per-env success conjunction below is masked exactly like the scalar
        # diagnostics. No alive sample in the window for an env -> NaN for that env.
        def amv(k, win, red=np.mean):
            v, m = Hh[k][win][:, sl], A[win]
            return np.array([red(v[:, e][m[:, e]]) if m[:, e].any() else np.nan
                             for e in range(PER)])
        base = amv("err", pre)      # D-07: was an unmasked .mean() over `pre`
        holdE = amv("err", hold)    # absolute hand error over the alive hold window
        dh = holdE - base           # D-07: Delta-e is a DIAGNOSTIC only, never success
        rollm = amv("roll", hold)   # D-07: was an unmasked .mean() over `hold`
        # D-07: success = upright AND absolute hand error < 0.10 m AND |roll| < 15 deg,
        # all over the alive-masked hold window. Previously this tested Delta-e, which
        # rewards a policy that starts bad and stays bad. NaN (no alive samples) maps to
        # a sentinel that fails both thresholds, so it can never read as success.
        ok = (aliveH
              & (np.nan_to_num(holdE, nan=9.0) < D_HAND_MAX)
              & (np.nan_to_num(np.abs(rollm), nan=9e3) < ROLL_MAX))
        s_tf, s_tc = tf[sl.start:sl.stop], tc_[sl.start:sl.stop]
        res["per_cond"][c] = {
            # D-07: absolute hand error (the success criterion) and Delta-e (diagnostic
            # only) are now named distinctly; both are alive-masked.
            "hand_err_abs_pre": round(float(np.nanmean(base)), 4),
            "hand_err_abs_hold": round(float(np.nanmean(holdE)), 4),
            "hand_err_delta_hold": round(float(np.nanmean(dh)), 4),
            "e_trk_pre": round(am("trk", pre), 4), "e_trk_hold": round(am("trk", hold), 4),
            "survive": round(float(aliveH.mean()), 3),
            "success": round(float(ok.mean()), 3),
            "pitch_hold": round(am("pitch", hold), 2), "roll_hold": round(am("roll", hold), 2),
            "angvel_mean": round(am("angvel", hold), 3),
            "angvel_peak": round(am("angvel", hold, np.max), 3),
            "sh_pitch_qerr": round(am("spq", hold), 4), "elbow_qerr": round(am("elq", hold), 4),
            "sh_pitch_qvel": round(am("spv", hold), 4), "elbow_qvel": round(am("elv", hold), 4),
            "arm_tau_Nm": round(am("tau", hold), 3), "arm_sat_max": round(am("sat", hold, np.max), 4),
            "zmp_margin": round(am("zmpm", hold), 4), "cp_margin": round(am("cpm", hold), 4),
            "grf_diff_N": round(am("grfdiff", hold), 2),
            "grf_left_N": round(am("grfL", hold), 1), "grf_right_N": round(am("grfR", hold), 1),
            "zmp_margin_min": round(am("zmpm", hold, np.min), 4),
            "cp_margin_min": round(am("cpm", hold, np.min), 4),
            "vx_err": round(am("vxe", hold), 4), "stance_width": round(am("stance", hold), 4),
            "e_recover": round(am("err", tv >= T_SETTLE+T_RAMP+T_HOLD+T_REL+0.5), 4),
            "arm_trk_hold": round(am("trk", hold), 4),
            "t_first_margin_cross_s": (round(float(np.nanmedian(s_tc)), 2)
                                       if np.isfinite(s_tc).any() else None),
            "frac_margin_crossed": round(float(np.isfinite(s_tc).mean()), 3),
            "t_fail_median_s": (round(float(np.nanmedian(s_tf)), 2)
                                if np.isfinite(s_tf).any() else None),
        }
    json.dump(res, open(out_path, "w"), indent=2)
    res["label"] = LABEL
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"[{LABEL}] kp={kp_m}x kd={kd_m}x  touched={len(touched)}")
    hdr = (f"{'cond':10} {'e_pre':>7} {'e_abs':>7} {'d_e':>7} {'surv':>6} {'succ':>6} "
           f"{'roll':>6} {'angvpk':>7} {'zmpm':>7} {'cpm':>7} {'spq':>6} {'elq':>6} "
           f"{'sat':>6} {'tX':>6} {'tF':>6}")
    print(hdr)
    for c in conds:
        d = res["per_cond"][c]
        print(f"{c:10} {d['hand_err_abs_pre']:7.4f} {d['hand_err_abs_hold']:7.4f} "
              f"{d['hand_err_delta_hold']:+7.4f} "
              f"{d['survive']:6.3f} {d['success']:6.3f} {d['roll_hold']:6.2f} "
              f"{d['angvel_peak']:7.2f} {d['zmp_margin']:7.4f} {d['cp_margin']:7.4f} "
              f"{d['sh_pitch_qerr']:6.4f} {d['elbow_qerr']:6.4f} {d['arm_sat_max']:6.3f} "
              f"{str(d['t_first_margin_cross_s']):>6} {str(d['t_fail_median_s']):>6}")


if __name__ == "__main__":
    main()
