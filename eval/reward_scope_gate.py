"""Arm-perturbation bit-identity acceptance gate for the ArchB reward joint-scope fix.

Builds the Architecture B `zmp_cp_roll` env, settles it, snapshots full state,
then re-evaluates EVERY active reward term under four perturbations:

  S0  null                 -- re-evaluate from the same state (determinism control)
  S1  arm-only             -- qpos/qvel/qacc at the 14 ARM dofs + action[15:29]
  S2  lower-only           -- qpos/qvel/qacc at the 15 LOWER dofs + action[0:15]
  S3  lower-only, large    -- big lower qpos push, to exercise joint_pos_limits

Requirement: every LOWER-CONTROLLED joint term must be BIT-IDENTICAL (max abs
diff exactly 0.0) under S1, and must CHANGE under S2 (or S3 for the limit term).

Also measures the pre-fix whole-body versions of pose/stand_still/joint_acc_l2
directly (constructed on the fly from whole-body SceneEntityCfgs) so the size
of what the fix removed is quantified in the same run, and runs the two
relative_hand_geometry controls.
"""
from __future__ import annotations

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

import os

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ["CARRY_BLIND_FORCE"] = "1"
os.environ["CARRY_FORCE_CURRICULUM_MODE"] = "fixed"
os.environ["CARRY_FORCE_CURRICULUM_START"] = "0.0"


import json
import sys


import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
import mujoco_warp as mjwarp
import torch
import warp as wp
from humanoid_carry_mjlab import mdp as carry_mdp
from humanoid_carry_mjlab.env_cfg_archB import build_analytical_upper_env_cfg
from humanoid_carry_mjlab.rl.analytical_upper_env import FrozenAnalyticalUpperEnvWrapper
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEG_WAIST_SLICE
from g1_base.mdp.rewards import variable_posture
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper

N_ENVS = 16
SETTLE_STEPS = 40
DQ = 0.10
DQ_BIG = 0.60
DV = 0.20
DA = 5.0
DACT = 0.15
# float32 round-off budget for the two analytically-exact invariance controls.
FP32_TOL = 1e-5

# Classification of every joint-reading reward term. See DEPLOYMENT_CONTRACT.md
# "Reward joint-scope register".
SCOPE = {
    "pose": "LOWER-CONTROLLED",
    "stand_still": "LOWER-CONTROLLED",
    "joint_acc_l2": "LOWER-CONTROLLED",
    "joint_pos_limits_legs_waist": "LOWER-CONTROLLED",
    "lower_action_rate": "LOWER-CONTROLLED",
    "body_orientation_l2": "WHOLE-BODY",
    "body_ang_vel": "WHOLE-BODY",
    "angular_momentum": "WHOLE-BODY",
    "self_collisions": "WHOLE-BODY",
    "is_terminated": "WHOLE-BODY",
    "track_linear_velocity": "WHOLE-BODY",
    "track_angular_velocity": "WHOLE-BODY",
    "foot_gait": "WHOLE-BODY",
    "foot_clearance": "WHOLE-BODY",
    "foot_slip": "WHOLE-BODY",
    "soft_landing": "WHOLE-BODY",
    "track_left_hand": "WHOLE-BODY",
    "track_right_hand": "WHOLE-BODY",
    "track_left_hand_compliant": "WHOLE-BODY",
    "track_right_hand_compliant": "WHOLE-BODY",
    "track_base_velocity_comp": "WHOLE-BODY",
    "relative_hand_geometry": "WHOLE-BODY",
    "zmp_margin_reward": "WHOLE-BODY",
    "capture_point_margin_reward": "WHOLE-BODY",
    "signed_roll_reward": "WHOLE-BODY",
    "foot_load_symmetry_reward": "WHOLE-BODY",
}


def build():
    cfg = build_analytical_upper_env_cfg(
        play=False, include_balance_observations=True, balance_reward_mode="zmp_cp_roll"
    )
    cfg.scene.num_envs = N_ENVS
    cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
    cfg.commands["hand_pose"].resampling_time_range = (1e6, 1e6)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=1.0)
    w = FrozenAnalyticalUpperEnvWrapper(env, physical_arm_action=True, posture_weight=0.03)
    return env, w


def pin_zero_twist(env):
    """Zero the twist command so `stand_still` is un-gated (it multiplies by
    (|cmd| <= 0.1)) and `pose` uses its std_standing regime."""
    cmd = env.unwrapped.command_manager.get_command("twist")
    cmd.zero_()
    term = env.unwrapped.command_manager.get_term("twist")
    for attr in ("vel_command_b", "heading_target", "is_standing_env"):
        buf = getattr(term, attr, None)
        if isinstance(buf, torch.Tensor):
            buf.zero_() if buf.dtype.is_floating_point else buf.fill_(True)
    assert float(env.unwrapped.command_manager.get_command("twist").abs().max()) == 0.0


def main():
    env, w = build()
    base = env.unwrapped
    robot = base.scene["robot"]
    sim = base.sim
    rm = base.reward_manager

    q_adr = robot.indexing.joint_q_adr
    v_adr = robot.indexing.joint_v_adr
    joint_names = list(robot.joint_names)
    lower_q = q_adr[LEG_WAIST_SLICE]
    lower_v = v_adr[LEG_WAIST_SLICE]
    arm_q = q_adr[ARM_SLICE]
    arm_v = v_adr[ARM_SLICE]

    out: dict = {
        "n_envs": N_ENVS,
        "settle_steps": SETTLE_STEPS,
        "joint_names_lower": joint_names[LEG_WAIST_SLICE],
        "joint_names_arm": joint_names[ARM_SLICE],
        "perturbations": {"dq": DQ, "dq_big": DQ_BIG, "dv": DV, "dqacc": DA, "daction": DACT},
    }

    # --- settle -------------------------------------------------------------
    w.reset()
    pin_zero_twist(env)
    zero = torch.zeros(N_ENVS, LEG_WAIST_SLICE.stop - LEG_WAIST_SLICE.start, device=base.device)
    for _ in range(SETTLE_STEPS):
        w.step(zero)
    pin_zero_twist(env)

    active = list(rm.active_terms)
    term_cfgs = list(rm._term_cfgs)  # noqa: SLF001
    out["active_reward_terms"] = active
    out["term_weights"] = {n: float(c.weight) for n, c in zip(active, term_cfgs, strict=True)}

    # Verify the scope override actually landed on the three fixed terms.
    scope_check = {}
    for name in ("pose", "stand_still", "joint_acc_l2", "joint_pos_limits_legs_waist"):
        cfg_i = term_cfgs[active.index(name)]
        acfg = cfg_i.params["asset_cfg"]
        ids = acfg.joint_ids
        scope_check[name] = {
            "joint_ids": list(ids) if isinstance(ids, list) else str(ids),
            "joint_names": list(acfg.joint_names) if acfg.joint_names else None,
        }
    out["resolved_joint_scope"] = scope_check

    # --- pre-fix (whole-body) counterparts, built on the fly ----------------
    wb_cfg = SceneEntityCfg("robot", joint_names=(".*",))
    wb_cfg.resolve(base.scene)
    pose_cfg = term_cfgs[active.index("pose")]
    wb_pose_params = dict(pose_cfg.params)
    wb_pose_params["asset_cfg"] = wb_cfg
    for key, patt in (
        ("std_standing", {".*": 0.05}),
        ("std_walking", None),
        ("std_running", None),
    ):
        if patt is not None:
            wb_pose_params[key] = patt
    # Rebuild the ORIGINAL whole-body std dicts from the base velocity cfg +
    # Stage-1's arm tightening, so the pre-fix `pose` is reproduced exactly.
    from g1_base.env_cfg import g1_flat_env_cfg

    orig = g1_flat_env_cfg(play=False).rewards["pose"].params
    wb_pose_params["std_walking"] = dict(orig["std_walking"])
    wb_pose_params["std_walking"][r".*shoulder_pitch.*"] = 0.25
    wb_pose_params["std_walking"][r".*elbow.*"] = 0.2
    wb_pose_params["std_walking"][r".*wrist.*"] = 0.15
    wb_pose_params["std_running"] = dict(orig["std_running"])
    wb_pose_params["std_standing"] = dict(orig["std_standing"])
    wb_pose = variable_posture(cfg=RewardTermCfg(func=variable_posture, weight=1.0, params=wb_pose_params), env=base)

    def eval_prefix() -> dict[str, torch.Tensor]:
        """The three terms as they were BEFORE the fix (all 29 joints)."""
        return {
            "pose_wholebody": wb_pose(base, **wb_pose_params),
            "stand_still_wholebody": carry_mdp.stand_still(
                base, command_name="twist", command_threshold=0.1, asset_cfg=wb_cfg
            ),
            "joint_acc_l2_wholebody": carry_mdp.joint_acc_l2(base, asset_cfg=wb_cfg),
        }

    # --- state snapshot / restore ------------------------------------------
    snap = {
        "qpos": sim.data.qpos.clone(),
        "qvel": sim.data.qvel.clone(),
        "qacc": sim.data.qacc.clone(),
        "action": base.action_manager._action.clone(),  # noqa: SLF001
        "prev_action": base.action_manager._prev_action.clone(),  # noqa: SLF001
        "prev_com": None if w.balance._prev_com is None else w.balance._prev_com.clone(),  # noqa: SLF001
        "roll_ema": w.balance.last_roll_deg_ema.clone(),
    }

    def refresh():
        with wp.ScopedDevice(sim.wp_device):
            mjwarp.kinematics(sim.wp_model, sim.wp_data)

    def restore():
        with torch.inference_mode():
            sim.data.qpos[:] = snap["qpos"]
            sim.data.qvel[:] = snap["qvel"]
            sim.data.qacc[:] = snap["qacc"]
            base.action_manager._action[:] = snap["action"]  # noqa: SLF001
            base.action_manager._prev_action[:] = snap["prev_action"]  # noqa: SLF001
            if snap["prev_com"] is not None:
                w.balance._prev_com[:] = snap["prev_com"]  # noqa: SLF001
            w.balance.last_roll_deg_ema[:] = snap["roll_ema"]
        refresh()

    def evaluate() -> dict[str, list[float]]:
        with torch.inference_mode():
            w.balance.update()
        vals: dict[str, list[float]] = {}
        for name, cfg_i in zip(active, term_cfgs, strict=True):
            with torch.inference_mode():
                v = cfg_i.func(base, **cfg_i.params)
            vals[name] = v.detach().float().cpu().tolist()
        with torch.inference_mode():
            for name, v in eval_prefix().items():
                vals[name] = v.detach().float().cpu().tolist()
        return vals

    def scenario(kind: str) -> dict[str, list[float]]:
        restore()
        with torch.inference_mode():
            if kind == "arm":
                sim.data.qpos[:, arm_q] += DQ
                sim.data.qvel[:, arm_v] += DV
                sim.data.qacc[:, arm_v] += DA
                base.action_manager._action[:, ARM_SLICE] += DACT  # noqa: SLF001
            elif kind == "lower":
                sim.data.qpos[:, lower_q] += DQ
                sim.data.qvel[:, lower_v] += DV
                sim.data.qacc[:, lower_v] += DA
                base.action_manager._action[:, LEG_WAIST_SLICE] += DACT  # noqa: SLF001
            elif kind == "lower_big":
                sim.data.qpos[:, lower_q] += DQ_BIG
            elif kind != "null":
                raise ValueError(kind)
        refresh()
        return evaluate()

    baseline = scenario("null")
    results = {k: scenario(k) for k in ("null", "arm", "lower", "lower_big")}

    def maxdiff(a: list[float], b: list[float]) -> float:
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    table = {}
    for name in baseline:
        row = {
            "scope": SCOPE.get(name, "PRE-FIX BASELINE (whole-body)"),
            "weight": out["term_weights"].get(name),
            "baseline_mean": sum(baseline[name]) / len(baseline[name]),
        }
        for k in ("null", "arm", "lower", "lower_big"):
            row[f"maxabsdiff_{k}"] = maxdiff(baseline[name], results[k][name])
        table[name] = row
    out["delta_table"] = table

    # Acceptance gate.
    lower_terms = [n for n, s in SCOPE.items() if s == "LOWER-CONTROLLED" and n in table]
    gate = {}
    for n in lower_terms:
        r = table[n]
        changes_lower = max(r["maxabsdiff_lower"], r["maxabsdiff_lower_big"]) > 0.0
        gate[n] = {
            "arm_bit_identical": r["maxabsdiff_arm"] == 0.0,
            "changes_on_lower": changes_lower,
            "pass": r["maxabsdiff_arm"] == 0.0 and changes_lower,
        }
    out["acceptance_gate"] = gate
    out["determinism_control_max"] = max(table[n]["maxabsdiff_null"] for n in table)
    out["gate_pass"] = all(v["pass"] for v in gate.values()) and out["determinism_control_max"] == 0.0

    # --- relative_hand_geometry controls -----------------------------------
    restore()
    hp = base.command_manager.get_term("hand_pose")
    assert hp.torso_relative
    saved_cmd = hp.hand_pose_torso.clone()
    params = term_cfgs[active.index("relative_hand_geometry")].params
    std = float(params["std"])

    def rhg() -> torch.Tensor:
        with torch.inference_mode():
            return carry_mdp.bimanual_relative_hand_error(base, **params).clone()

    def residual() -> torch.Tensor:
        """d_meas - d_cmd, the term's internal residual, for prediction."""
        from humanoid_carry_mjlab.mdp.observations import _ref_pose, _resolve_site_ids
        from mjlab.utils.lab_api.math import quat_apply_inverse

        li = _resolve_site_ids(robot, (params["left_site_name"],))[0]
        ri = _resolve_site_ids(robot, (params["right_site_name"],))[0]
        _, refq = _ref_pose(base, params["command_name"], SceneEntityCfg("robot"))
        delta_w = robot.data.site_pos_w[:, ri, :] - robot.data.site_pos_w[:, li, :]
        d_meas = quat_apply_inverse(refq, delta_w)
        d_cmd = hp.target_local(1) - hp.target_local(0)
        return (d_meas - d_cmd).clone()

    r0 = rhg()
    res0 = residual()
    controls: dict = {"std": std, "baseline_mean": float(r0.mean())}

    # POSITIVE control: displace ONE hand (right command) by +0.05 m in x.
    delta = torch.tensor([0.05, 0.0, 0.0], device=base.device)
    with torch.inference_mode():
        hp.hand_pose_torso[:, 3:6] += delta
    r_pos = rhg()
    # d_cmd changes by +delta, so the residual changes by -delta.
    pred = torch.exp(-torch.sum(torch.square(res0 - delta), dim=-1) / std**2)
    controls["positive_one_hand_x_plus_0.05"] = {
        "mean_before": float(r0.mean()),
        "mean_after": float(r_pos.mean()),
        "mean_abs_change": float((r_pos - r0).abs().mean()),
        "predicted_mean": float(pred.mean()),
        "max_abs_pred_error": float((r_pos - pred).abs().max()),
        "changed": bool(float((r_pos - r0).abs().max()) > 0.0),
    }
    with torch.inference_mode():
        hp.hand_pose_torso[:] = saved_cmd

    # NEGATIVE control: translate BOTH hand commands rigidly by the same vector.
    rig = torch.tensor([0.05, 0.03, -0.02], device=base.device)
    with torch.inference_mode():
        hp.hand_pose_torso[:, 0:3] += rig
        hp.hand_pose_torso[:, 3:6] += rig
    r_neg = rhg()
    # Analytically exact invariance; in float32 only 1-2 ULP of the reward
    # value survives, so the criterion is "<= FP32_TOL", not "== 0.0".
    controls["negative_both_hands_rigid_translation"] = {
        "translation": rig.tolist(),
        "mean_after": float(r_neg.mean()),
        "max_abs_change": float((r_neg - r0).abs().max()),
        "ratio_vs_positive_control": float((r_neg - r0).abs().max())
        / max(float((r_pos - r0).abs().max()), 1e-30),
        "invariant_within_fp32": bool(float((r_neg - r0).abs().max()) <= FP32_TOL),
    }
    with torch.inference_mode():
        hp.hand_pose_torso[:] = saved_cmd

    # NEGATIVE control 2: rigidly translate the whole ROBOT (root qpos) --
    # both measured hands move together, relative geometry unchanged.
    restore()
    root_adr = robot.indexing.free_joint_q_adr[:3]
    r_base = rhg()
    with torch.inference_mode():
        sim.data.qpos[:, root_adr] += torch.tensor([0.25, -0.15, 0.0], device=base.device)
    refresh()
    r_root = rhg()
    controls["negative_root_translation"] = {
        "translation": [0.25, -0.15, 0.0],
        "mean_after": float(r_root.mean()),
        "max_abs_change": float((r_root - r_base).abs().max()),
        "ratio_vs_positive_control": float((r_root - r_base).abs().max())
        / max(float((r_pos - r0).abs().max()), 1e-30),
        "invariant_within_fp32": bool(float((r_root - r_base).abs().max()) <= FP32_TOL),
    }
    restore()
    out["relative_hand_geometry_controls"] = controls

    # --- dead-term check ---------------------------------------------------
    out["force_track_terms_registered"] = [
        n for n in ("track_left_hand_force", "track_right_hand_force") if n in active
    ]
    out["coupled_hand_separation_registered"] = "coupled_hand_separation" in active

    # --- Stage-1 / Stage-2 unchanged --------------------------------------
    from humanoid_carry_mjlab.env_cfg_stage1 import unitree_g1_bimanual_reach_flat_env_cfg
    from humanoid_carry_mjlab.env_cfg_stage2 import unitree_g1_force_reactive_flat_env_cfg

    def scope_of(c, name):
        t = c.rewards.get(name)
        if t is None:
            return "ABSENT"
        a = t.params.get("asset_cfg")
        if a is None:
            return "default(all joints)"
        return str(a.joint_names)

    legacy = {}
    builders = (
        ("stage1", unitree_g1_bimanual_reach_flat_env_cfg),
        ("stage2", unitree_g1_force_reactive_flat_env_cfg),
    )
    for label, builder in builders:
        c = builder(play=False)
        legacy[label] = {
            "reward_terms": sorted(c.rewards.keys()),
            "pose_scope": scope_of(c, "pose"),
            "stand_still_scope": scope_of(c, "stand_still"),
            "joint_acc_l2_scope": scope_of(c, "joint_acc_l2"),
            "pose_std_walking_keys": sorted(c.rewards["pose"].params["std_walking"].keys()),
            "has_coupled_hand_separation": "coupled_hand_separation" in c.rewards,
            "has_track_hand_force": "track_left_hand_force" in c.rewards,
        }
    out["legacy_configs"] = legacy

    out["harness_limitations"] = {
        "refreshed_by_mjwarp_kinematics": ["xpos", "xquat", "site_xpos", "geom_xpos"],
        "NOT_refreshed": ["subtree_com", "cvel", "cinert", "contact sensors", "angmom sensor", "termination buffers"],
        "note": (
            "mjwarp.forward is unusable here (CUDA assert), so only kinematics() is run. "
            "Terms whose ONLY inputs are un-refreshed (angular_momentum, body_ang_vel, "
            "self_collisions, is_terminated, foot_gait/clearance/slip, soft_landing, "
            "track_linear/angular_velocity, track_base_velocity_comp, signed_roll_reward, "
            "foot_load_symmetry_reward) therefore read 0.0 delta in EVERY scenario -- that is a "
            "harness artifact, NOT evidence of arm-invariance. zmp/capture-point margins respond "
            "only through their kinematic half (ankle/foot-corner positions); their CoM half is "
            "stale. This does not weaken the acceptance gate: the five LOWER-CONTROLLED terms read "
            "qpos/qacc/action directly, all of which ARE perturbed here, and each is shown to "
            "respond to the lower-only positive control."
        ),
        "terms_not_exercised": [
            n for n, r in out["delta_table"].items()
            if max(r["maxabsdiff_arm"], r["maxabsdiff_lower"], r["maxabsdiff_lower_big"]) == 0.0
        ],
    }
    path = "logs/deploy/reward_scope_fix.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("gate_pass", "determinism_control_max", "acceptance_gate")}, indent=2))
    print(json.dumps(out["resolved_joint_scope"], indent=2))
    print(json.dumps(out["relative_hand_geometry_controls"], indent=2))
    print(json.dumps(out["delta_table"], indent=2))
    print("force_track_registered:", out["force_track_terms_registered"])
    print("wrote", path)



if __name__ == "__main__":
    main()
