"""Static standing with a welded carry box — env configuration."""

import math
import os

import mujoco
from g1_base.env_cfg import g1_flat_env_cfg
from g1_base.mdp import UniformVelocityCommandCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from humanoid_carry_mjlab import mdp as carry_mdp
from humanoid_carry_mjlab.box_constants import BOX_CARRY_POS, BOX_CARRY_QUAT, BOX_NOMINAL_MASS_KG, get_box_cfg
from humanoid_carry_mjlab.constants import get_g1_home_robot_cfg

_TORSO_BOX_WELD = "torso_box_weld"

_WALKING_REWARD_KEYS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "foot_gait",
    "foot_clearance",
    "foot_slip",
    "soft_landing",
    "feet_air_time",
)


def _attach_box_weld(cfg: ManagerBasedRlEnvCfg) -> None:
    previous_scene_spec_fn = cfg.scene.spec_fn

    def _scene_spec_fn(spec: mujoco.MjSpec) -> None:
        if previous_scene_spec_fn is not None:
            previous_scene_spec_fn(spec)
        spec.add_equality(
            name=_TORSO_BOX_WELD,
            type=mujoco.mjtEq.mjEQ_WELD,
            name1="robot/torso_link",
            name2="box/box_body",
            active=1,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
        )

    cfg.scene.spec_fn = _scene_spec_fn


def _zero_velocity_command(cfg: ManagerBasedRlEnvCfg) -> None:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.heading_command = False
    twist_cmd.ranges.heading = None
    twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (0.0, 0.0)
    twist_cmd.rel_standing_envs = 1.0
    cfg.curriculum.pop("command_vel", None)


def _configure_standing_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    for key in _WALKING_REWARD_KEYS:
        cfg.rewards.pop(key, None)

    cfg.rewards["body_orientation_l2"].weight = -2.0
    cfg.rewards["pose"].weight = 1.5
    cfg.rewards["body_ang_vel"].weight = -0.1
    cfg.rewards["action_rate_l2"].weight = -0.1
    cfg.rewards["stand_still"].weight = -2.0

    cfg.rewards["joint_vel_l2"] = RewardTermCfg(
        func=carry_mdp.joint_vel_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    )
    cfg.rewards["box_orientation_l2"] = RewardTermCfg(
        func=carry_mdp.body_orientation_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("box", body_names=("box_body",))},
    )
    cfg.rewards["box_ang_vel"] = RewardTermCfg(
        func=carry_mdp.body_angular_velocity_penalty,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("box", body_names=("box_body",))},
    )


def _configure_standing_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    for group in ("actor", "critic"):
        cfg.observations[group].terms.pop("phase", None)


def unitree_g1_stand_carry_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """G1 stands on flat ground with a box welded to the torso."""
    cfg = g1_flat_env_cfg(play=play)

    cfg.sim.mujoco.ccd_iterations = 300
    cfg.sim.contact_sensor_maxmatch = 96
    cfg.sim.njmax = 400
    cfg.sim.nconmax = 96

    robot_cfg = get_g1_home_robot_cfg()
    box_cfg = get_box_cfg()
    box_cfg.init_state.pos = BOX_CARRY_POS
    box_cfg.init_state.rot = BOX_CARRY_QUAT
    cfg.scene.entities = {"robot": robot_cfg, "box": box_cfg}

    _attach_box_weld(cfg)
    _zero_velocity_command(cfg)
    _configure_standing_observations(cfg)
    _configure_standing_rewards(cfg)

    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.03, 0.03),
        "y": (-0.03, 0.03),
        "z": (0.0, 0.0),
        "yaw": (-0.08, 0.08),
    }
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.events.pop("push_robot", None)
    cfg.events["reset_box"] = EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("box"),
        },
    )

    mass_min = float(os.environ.get("CARRY_BOX_MASS_MIN", str(BOX_NOMINAL_MASS_KG)))
    mass_max = float(os.environ.get("CARRY_BOX_MASS_MAX", str(BOX_NOMINAL_MASS_KG)))
    if play:
        mass_min = mass_max = BOX_NOMINAL_MASS_KG
    alpha_min = 0.5 * math.log(mass_min / BOX_NOMINAL_MASS_KG)
    alpha_max = 0.5 * math.log(mass_max / BOX_NOMINAL_MASS_KG)
    cfg.events["box_mass"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("box", body_names=("box_body",)),
            "alpha_range": (alpha_min, alpha_max),
        },
    )
    cfg.events["box_com"] = EventTermCfg(
        func=dr.body_com_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("box", body_names=("box_body",)),
            "operation": "add",
            "ranges": {
                0: (-0.02, 0.02),
                1: (-0.02, 0.02),
                2: (-0.02, 0.02),
            },
        },
    )

    cfg.terminations["box_fell"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={
            "limit_angle": math.radians(45.0),
            "asset_cfg": SceneEntityCfg("box", body_names=("box_body",)),
        },
    )

    if play:
        _zero_velocity_command(cfg)

    return cfg
