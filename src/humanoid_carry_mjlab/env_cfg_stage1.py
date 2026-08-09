"""Stage 1 -- bimanual reach + locomotion + torso disturbance-recovery DR."""

from __future__ import annotations

import os

from g1_base.env_cfg import g1_flat_env_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, RelativeJointPositionActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from humanoid_carry_mjlab import mdp as carry_mdp
from humanoid_carry_mjlab.constants import (
    HAND_WORKSPACE_VALID,
    LEFT_HAND_SITE,
    LEFT_WRIST_BODY,
    RIGHT_HAND_SITE,
    RIGHT_WRIST_BODY,
    get_g1_robot_cfg,
)
from humanoid_carry_mjlab.mdp.commands import BimanualHandPoseCommandCfg
from humanoid_carry_mjlab.mdp.torso_force_field import (
    TorsoForceFieldCommandCfg,
    torso_dr_enabled,
)

_HAND_TRACK_STD = 0.15

# Delta-action runbook (2026-07-19): clip bounds derived from real G1
# per-joint velocity limits (g1_base/constants.py's
# ElectricActuator.velocity_limit, rad/s) x control timestep (0.02s =
# 0.005 mujoco timestep x 4 decimation, confirmed). This metadata is
# otherwise unused elsewhere in the codebase (the existing absolute
# action's own scale is derived differently, via effort_limit/stiffness)
# -- this is a new derivation, not reused precedent. See PLAN.md/
# PLAN_LOG.md's Phase 0 entry for the full reasoning, including the
# open substep-compounding caveat (apply_actions() runs once per physics
# substep, not once per env step -- realized displacement could exceed
# the nominal bound if the PD tracks aggressively within one substep;
# verify empirically, don't trust this derivation alone).
_DELTA_ACTION_CLIP = {
    # ACTUATOR_5020, 37.0 rad/s -> 0.74 rad/env-step
    r".*_shoulder_(pitch|roll|yaw)_joint": (-0.74, 0.74),
    r".*_elbow_joint": (-0.74, 0.74),
    r".*_wrist_roll_joint": (-0.74, 0.74),
    # ACTUATOR_4010, 22.0 rad/s -> 0.44 rad/env-step
    r".*_wrist_(pitch|yaw)_joint": (-0.44, 0.44),
    # ACTUATOR_7520_14, 32.0 rad/s -> 0.64 rad/env-step
    r".*_hip_(pitch|yaw)_joint": (-0.64, 0.64),
    r"waist_yaw_joint": (-0.64, 0.64),
    # ACTUATOR_7520_22, 20.0 rad/s -> 0.40 rad/env-step
    r".*_hip_roll_joint": (-0.40, 0.40),
    r".*_knee_joint": (-0.40, 0.40),
    # UNKNOWN velocity limit (4-bar linkage, configuration-dependent per
    # constants.py's own comment) -- conservative placeholder using the
    # lowest known rate (20.0 rad/s), NOT a real spec-derived number.
    r"waist_(pitch|roll)_joint": (-0.40, 0.40),
    r".*_ankle_(pitch|roll)_joint": (-0.40, 0.40),
}


def _apply_delta_action_space(cfg: ManagerBasedRlEnvCfg) -> None:
    """Swap the absolute joint-position action for the relative (delta)
    one -- gated by CARRY_DELTA_ACTIONS=1. `scale` set explicitly to 1.0
    (the class default, but stated here rather than relied upon --
    RelativeJointPositionActionCfg's default differs from this project's
    usual 0.25 for the absolute term, an easy silent-magnitude-change
    trap). `offset` is not supported by this class (raises if nonzero)
    since target = current_pos + action*scale has no meaning for a fixed
    offset -- the base class default of 0.0 is correct as-is."""
    if os.environ.get("CARRY_DELTA_ACTIONS", "0") != "1":
        return
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    cfg.actions["joint_pos"] = RelativeJointPositionActionCfg(
        entity_name=joint_pos_action.entity_name,
        actuator_names=joint_pos_action.actuator_names,
        scale=1.0,
        clip=dict(_DELTA_ACTION_CLIP),
    )


def _configure_robot(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.scene.entities = {"robot": get_g1_robot_cfg()}


def _add_hand_pose_command(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.commands["hand_pose"] = BimanualHandPoseCommandCfg(
        resampling_time_range=(3.0, 8.0),
        ranges=HAND_WORKSPACE_VALID,
        mirror_y=False,
    )


def _add_hand_pose_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        terms["hand_pose_cmd_left"] = ObservationTermCfg(
            func=carry_mdp.hand_pose_command_left,
            params={"command_name": "hand_pose"},
        )
        terms["hand_pose_cmd_right"] = ObservationTermCfg(
            func=carry_mdp.hand_pose_command_right,
            params={"command_name": "hand_pose"},
        )


def _add_hand_tracking_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["track_left_hand"] = RewardTermCfg(
        func=carry_mdp.track_hand_position,
        weight=1.0,
        params={
            "command_name": "hand_pose",
            "site_name": LEFT_HAND_SITE,
            "hand_index": 0,
            "std": _HAND_TRACK_STD,
            "wrist_body_name": LEFT_WRIST_BODY,
        },
    )
    cfg.rewards["track_right_hand"] = RewardTermCfg(
        func=carry_mdp.track_hand_position,
        weight=1.0,
        params={
            "command_name": "hand_pose",
            "site_name": RIGHT_HAND_SITE,
            "hand_index": 1,
            "std": _HAND_TRACK_STD,
            "wrist_body_name": RIGHT_WRIST_BODY,
        },
    )


def _configure_velocity_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
    """Make the g1_base command-vel stage step overridable.

    ``common_step_counter`` resets to 0 every process launch (it is not part
    of the saved checkpoint state), so the shared default's hard-coded
    ``step: 5000 * 24`` refires at the same iteration count on every resume --
    it can land in the middle of a short diagnostic/floor-probe run and
    confound force-curriculum gating with an unrelated harder-velocity
    regime. ``CARRY_VEL_CURRICULUM_STEP`` lets a run pin the easy stage
    (set to a very large value, e.g. beyond the run's ``max-iterations``) or
    disable staging entirely (``0``) without touching the shared default.
    """
    stage = cfg.curriculum.get("command_vel")
    if stage is None or len(stage.params["velocity_stages"]) < 2:
        return
    step = int(os.environ.get("CARRY_VEL_CURRICULUM_STEP", str(5000 * 24)))
    stage.params["velocity_stages"][1]["step"] = step


def _add_torso_disturbance_recovery(cfg: ManagerBasedRlEnvCfg) -> None:
    """Sustained torso wrench + stronger impulsive pushes / wider base CoM.

    Torso wrench is privileged physics only (not in actor/critic obs) so the
    Stage-1 → Stage-2 actor prefix (104-d) remains loadable.
    """
    if not torso_dr_enabled():
        return

    cfg.commands["torso_disturbance"] = TorsoForceFieldCommandCfg(
        # Schedule driven internally (ramp-hold-ramp); manager resample disabled.
        resampling_time_range=(1e9, 1e9),
        force_xy_n=float(os.environ.get("CARRY_TORSO_FORCE_XY", "15.0")),
        force_z_n=(
            float(os.environ.get("CARRY_TORSO_FORCE_Z_MIN", "-40.0")),
            float(os.environ.get("CARRY_TORSO_FORCE_Z_MAX", "-5.0")),
        ),
        torque_xy_nm=float(os.environ.get("CARRY_TORSO_TORQUE_XY", "8.0")),
        torque_z_nm=float(os.environ.get("CARRY_TORSO_TORQUE_Z", "5.0")),
        curriculum_start_scale=float(os.environ.get("CARRY_TORSO_DR_START", "0.3")),
        curriculum_env_steps=float(os.environ.get("CARRY_TORSO_DR_STEPS", "300000")),
    )

    # ~1.5x Stage-0 push_robot ranges -- standard impulsive push-recovery DR.
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.75, 0.75),
            "y": (-0.75, 0.75),
            "z": (-0.6, 0.6),
            "roll": (-0.78, 0.78),
            "pitch": (-0.78, 0.78),
            "yaw": (-1.0, 1.0),
        }

    # Match Stage-2 base_com widths so Stage 1' already sees that COM spread.
    if "base_com" in cfg.events:
        cfg.events["base_com"].params["ranges"] = {
            0: (-0.03, 0.03),
            1: (-0.03, 0.03),
            2: (-0.035, 0.035),
        }


def unitree_g1_bimanual_reach_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 1: omnidirectional walking + independent hand pose tracking."""
    cfg = g1_flat_env_cfg(play=play)
    _configure_robot(cfg)
    _configure_velocity_curriculum(cfg)
    _add_hand_pose_command(cfg)
    _add_hand_pose_observations(cfg)
    _add_hand_tracking_rewards(cfg)
    _apply_delta_action_space(cfg)

    # Slightly tighten arm posture tolerance during reaching.
    cfg.rewards["pose"].params["std_walking"][r".*shoulder_pitch.*"] = 0.25
    cfg.rewards["pose"].params["std_walking"][r".*elbow.*"] = 0.2
    cfg.rewards["pose"].params["std_walking"][r".*wrist.*"] = 0.15

    if not play:
        _add_torso_disturbance_recovery(cfg)

    if play:
        cfg.commands["hand_pose"].debug_vis = True

    return cfg
