"""G1 velocity environment configuration."""

from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg

from . import mdp
from .constants import G1_ACTION_SCALE, get_g1_robot_cfg
from .mdp import UniformVelocityCommandCfg
from .velocity_env_cfg import make_velocity_env_cfg

# G1 site and geom names used across reward / sensor configs.
_SITE_NAMES = ("left_foot", "right_foot")
_FOOT_GEOM_NAMES = tuple(f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8))


def _make_rough_env_cfg(play: bool = False):
    """G1 rough-terrain velocity env (base for all variants)."""
    cfg = make_velocity_env_cfg()

    # Sim parameters for rough terrain.
    cfg.sim.mujoco.ccd_iterations = 500
    cfg.sim.contact_sensor_maxmatch = 500
    cfg.sim.nconmax = 48

    # Robot.
    cfg.scene.entities = {"robot": get_g1_robot_cfg()}

    # Point the raycast sensor at the G1 pelvis.
    for sensor in cfg.scene.sensors or ():
        if sensor.name == "terrain_scan":
            assert isinstance(sensor, RayCastSensorCfg)
            sensor.frame.name = "pelvis"

    # Foot contact sensor (needs force for soft_landing / foot_slip rewards).
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    # Self-collision sensor with force history for self_collision_cost reward.
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        feet_ground_cfg,
        self_collision_cfg,
    )

    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = True

    # Per-joint action scales derived from motor effort limits and stiffness.
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = G1_ACTION_SCALE

    cfg.viewer.body_name = "torso_link"

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.viz.z_offset = 1.15

    # Wire up per-robot names in critic obs and reward/event params.
    cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = _SITE_NAMES

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_GEOM_NAMES
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

    # Per-joint posture reward tolerances.
    # Rationale:
    #   - hip_pitch / knee: loose (0.5) to allow natural leg bending during stride.
    #   - hip_roll / hip_yaw: tighter (0.15) to prevent excessive lateral sway.
    #   - ankle_pitch: tight (0.15) for foot clearance control.
    #   - ankle_roll: very tight (0.1) for balance.
    #   - waist: tight (0.15 / 0.1) to keep torso stable.
    #   - arms: moderate freedom for natural arm swing.
    #   - wrists: loose in all regimes (little effect on locomotion).
    cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.15,
        r".*hip_yaw.*": 0.15,
        r".*knee.*": 0.5,
        r".*ankle_pitch.*": 0.15,
        r".*ankle_roll.*": 0.1,
        r".*waist_yaw.*": 0.15,
        r".*waist_roll.*": 0.1,
        r".*waist_pitch.*": 0.1,
        r".*shoulder_pitch.*": 0.15,
        r".*shoulder_roll.*": 0.1,
        r".*shoulder_yaw.*": 0.1,
        r".*elbow.*": 0.1,
        r".*wrist.*": 0.1,
    }
    cfg.rewards["pose"].params["std_running"] = {
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.25,
        r".*hip_yaw.*": 0.25,
        r".*knee.*": 0.5,
        r".*ankle_pitch.*": 0.25,
        r".*ankle_roll.*": 0.1,
        r".*waist_yaw.*": 0.25,
        r".*waist_roll.*": 0.1,
        r".*waist_pitch.*": 0.1,
        r".*shoulder_pitch.*": 0.25,
        r".*shoulder_roll.*": 0.1,
        r".*shoulder_yaw.*": 0.1,
        r".*elbow.*": 0.1,
        r".*wrist.*": 0.1,
    }

    cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
    cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = _SITE_NAMES
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = _SITE_NAMES
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
    )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        cfg.events["randomize_terrain"] = EventTermCfg(
            func=envs_mdp.randomize_terrain,
            mode="reset",
            params={},
        )
        if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5
            cfg.scene.terrain.terrain_generator.border_width = 10.0

    return cfg


def g1_flat_env_cfg(play: bool = False):
    """G1 flat-terrain velocity env used for training and deployment."""
    cfg = _make_rough_env_cfg(play=play)

    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None

    # Switch to flat terrain.
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # Remove raycast sensor and height scan (no terrain to scan on flat ground).
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "terrain_scan")
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    # Disable terrain curriculum (not applicable on flat terrain).
    cfg.curriculum.pop("terrain_levels", None)

    if play:
        twist_cmd = cfg.commands["twist"]
        assert isinstance(twist_cmd, UniformVelocityCommandCfg)
        twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

    return cfg
