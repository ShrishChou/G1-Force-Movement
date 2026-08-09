"""Carry-box MJCF assets for humanoid_carry_mjlab."""

from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

_BOX_XML: Path = Path(__file__).resolve().parents[2] / "assets" / "carry_box" / "simple_box.xml"
assert _BOX_XML.exists(), _BOX_XML

# Nominal box mass (kg), must match simple_box.xml unless overridden by mass DR.
BOX_NOMINAL_MASS_KG = 0.5

# Default spawn pose in world frame when the robot stands near the origin.
BOX_CARRY_POS = (0.32, 0.0, 1.02)
BOX_CARRY_QUAT = (1.0, 0.0, 0.0, 0.0)


def get_box_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(_BOX_XML))


def get_box_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=BOX_CARRY_POS,
            rot=BOX_CARRY_QUAT,
            joint_pos={},
            joint_vel={},
        ),
        spec_fn=get_box_spec,
    )
