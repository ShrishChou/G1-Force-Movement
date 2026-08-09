"""G1 bimanual loco-manipulation constants.

The 29-DOF mjlab G1 model includes three wrist joints per arm (roll / pitch /
yaw).  We treat ``{side}_hand_grasp`` sites on ``{side}_wrist_yaw_link`` as the
end-effector frame for command tracking and force application — the same frame
used by push_anything for trolley welds.

No wrist force-torque sensors are assumed at deploy time; sim ground-truth
wrenches are used only for reward shaping and critic observations during
Stage 2 training.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
from g1_base.constants import (
    G1_ARTICULATION,
    HOME_KEYFRAME,
    KNEES_BENT_KEYFRAME,
)
from g1_base.constants import (
    get_spec as _locomotion_get_spec,
)
from mjlab.entity import EntityCfg
from mjlab.utils.spec_config import CollisionCfg

# End-effector sites (injected into MJCF at load time).
LEFT_HAND_SITE = "left_hand_grasp"
RIGHT_HAND_SITE = "right_hand_grasp"
LEFT_WRIST_BODY = "left_wrist_yaw_link"
RIGHT_WRIST_BODY = "right_wrist_yaw_link"

# Default grasp-site offset in the wrist_yaw body frame (meters).
_HAND_GRASP_OFFSET = (0.11, 0.0, 0.0)
_HAND_GRASP_LATERAL = 0.025


# Stage 1 hand-target sampling ranges in the robot base (pelvis) frame.
# Sized to cover carry-like cradling and push-like handle reaches.
@dataclass(frozen=True)
class HandWorkspaceRanges:
    x: tuple[float, float] = (0.20, 0.50)
    y: tuple[float, float] = (-0.35, 0.35)
    left_y: tuple[float, float] | None = None
    right_y: tuple[float, float] | None = None
    z: tuple[float, float] = (-0.15, 0.35)

    def y_range_for_hand(self, hand: str) -> tuple[float, float]:
        if hand == "left" and self.left_y is not None:
            return self.left_y
        if hand == "right" and self.right_y is not None:
            return self.right_y
        return self.y


HAND_WORKSPACE = HandWorkspaceRanges()
# Play / deploy: each hand stays on its side (+y left, -y right) with centerline overlap.
# x/z trimmed from the base range (2026-07-17): a pure-FK reachability check
# (given real joint limits, waist fixed at 0 -- see PLAN_LOG.md) found the
# base range's far-x (0.44-0.50: only 47-61% of samples land within 5cm of
# any achievable arm configuration) and low-z (-0.15 to -0.10: only 34-36%
# within 5cm) edges were substantially, smoothly poorly reachable -- not a
# hard cliff, but a real, precision-degrading tail baked into training from
# the start. Kept broad and still sampled uniformly across the full range
# (not staged/curriculum'd -- reachability is a kinematic fact, not a
# difficulty gradient a curriculum would help with); just bounded to where
# the arm can actually deliver precision (~90%+ within 5cm at these edges).
HAND_WORKSPACE_VALID = HandWorkspaceRanges(x=(0.20, 0.35), z=(0.05, 0.35), left_y=(0.0, 0.35), right_y=(-0.35, 0.0))

# Stage 2 force-command ranges (Newtons, base frame).  Tune from measured box
# weight and trolley resistance on hardware.
FORCE_CMD_RANGE_N = 40.0
# Floor raised: K=50 with ~20 N yields ~0.4 m compliant offsets (out of workspace).
STIFFNESS_RANGE = (150.0, 700.0)  # N/m, log-uniform sample for K_cmd

# Nominal lateral hand separation during carry (meters) — soft coupling target.
DEFAULT_BOX_HAND_SEPARATION_M = 0.30
BIMANUAL_FORCE_COUPLING_NOISE = 0.05
FORCE_FIELD_KP = 250.0  # Soft spring disturbance (was 700 — snapped / blew contacts)
FORCE_FIELD_KD = 6.0

# Disturbance schedule (seconds) — UniFP / ForceControl ramp-hold-ramp pattern.
FORCE_RAMP_S = (2.0, 4.0)
FORCE_HOLD_S = 1.5
FORCE_ZERO_S = 0.5

# Stage 2 obs history. Default 1 preserves Stage-1 prefix load; raise later for
# UniFP-style force estimation from stacked proprio (H=8 / 32).
DEFAULT_OBS_HISTORY = 1
MAX_OBS_HISTORY = 32

FULL_COLLISION_WITH_HANDS = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={
        r"^(left|right)_foot[1-7]_collision$": 3,
        r"^(left|right)_(hand|wrist)_collision$": 3,
        ".*_collision": 1,
    },
    priority={r"^(left|right)_foot[1-7]_collision$": 1},
    friction={
        r"^(left|right)_foot[1-7]_collision$": (0.6,),
        r"^(left|right)_(hand|wrist)_collision$": (0.8,),
    },
)


def get_spec() -> mujoco.MjSpec:
    """G1 MJCF with bimanual grasp sites on both wrists."""
    spec = _locomotion_get_spec()
    for side, y_sign in (("left", -1.0), ("right", 1.0)):
        body = spec.body(f"{side}_wrist_yaw_link")
        x, _, z = _HAND_GRASP_OFFSET
        body.add_site(
            name=f"{side}_hand_grasp",
            pos=[x, y_sign * _HAND_GRASP_LATERAL, z],
            size=[0.01, 0.01, 0.01],
            rgba=[0.0, 1.0, 0.0, 1.0],
            group=5,
        )
    return spec


def get_g1_robot_cfg() -> EntityCfg:
    """29-DOF G1 with hand collision enabled for contact-rich training."""
    return EntityCfg(
        init_state=copy.deepcopy(KNEES_BENT_KEYFRAME),
        collisions=(FULL_COLLISION_WITH_HANDS,),
        spec_fn=get_spec,
        articulation=G1_ARTICULATION,
    )


def get_g1_home_robot_cfg() -> EntityCfg:
    """Standing home pose — used by the legacy welded-box carry task."""
    cfg = get_g1_robot_cfg()
    cfg.init_state = copy.deepcopy(HOME_KEYFRAME)
    return cfg
