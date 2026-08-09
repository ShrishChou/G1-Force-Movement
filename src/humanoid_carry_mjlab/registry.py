from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from humanoid_carry_mjlab.rl.runner import BimanualReachOnPolicyRunner, ForceReactiveOnPolicyRunner

from .env_cfg import unitree_g1_stand_carry_flat_env_cfg
from .env_cfg_stage1 import unitree_g1_bimanual_reach_flat_env_cfg
from .env_cfg_stage2 import (
    unitree_g1_arms_torso_isolation_env_cfg,
    unitree_g1_arms_torso_isolation_leg_reflex_env_cfg,
    unitree_g1_force_reactive_flat_env_cfg,
)
from .rl_cfg import (
    humanoid_arms_isolation_leg_reflex_ppo_runner_cfg,
    humanoid_arms_isolation_ppo_runner_cfg,
    humanoid_bimanual_reach_ppo_runner_cfg,
    humanoid_carry_stand_ppo_runner_cfg,
    humanoid_force_reactive_ppo_runner_cfg,
)

# Legacy static-stand + welded box sandbox.
register_mjlab_task(
    task_id="Humanoid-Carry-Stand-Flat-Unitree-G1",
    env_cfg=unitree_g1_stand_carry_flat_env_cfg(),
    play_env_cfg=unitree_g1_stand_carry_flat_env_cfg(play=True),
    rl_cfg=humanoid_carry_stand_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# Stage 1 — walk while tracking independent hand pose commands (no disturbances).
register_mjlab_task(
    task_id="Humanoid-Bimanual-Reach-Flat-Unitree-G1",
    env_cfg=unitree_g1_bimanual_reach_flat_env_cfg(),
    play_env_cfg=unitree_g1_bimanual_reach_flat_env_cfg(play=True),
    rl_cfg=humanoid_bimanual_reach_ppo_runner_cfg(),
    runner_cls=BimanualReachOnPolicyRunner,
)

# Stage 2 — force/stiffness commands + simulated hand force fields.
register_mjlab_task(
    task_id="Humanoid-ForceReactive-Flat-Unitree-G1",
    env_cfg=unitree_g1_force_reactive_flat_env_cfg(),
    play_env_cfg=unitree_g1_force_reactive_flat_env_cfg(play=True),
    rl_cfg=humanoid_force_reactive_ppo_runner_cfg(),
    runner_cls=ForceReactiveOnPolicyRunner,
)

# Relative-action runbook Step 1 — torso+arms manipulation only, legs
# fixed at a default stance (no locomotion). Literature-matched isolation
# test for the whole-body Phase 2 instability (see PLAN_LOG.md, 2026-07-19).
register_mjlab_task(
    task_id="Humanoid-ArmsIsolation-Flat-Unitree-G1",
    env_cfg=unitree_g1_arms_torso_isolation_env_cfg(),
    play_env_cfg=unitree_g1_arms_torso_isolation_env_cfg(play=True),
    rl_cfg=humanoid_arms_isolation_ppo_runner_cfg(),
    runner_cls=ForceReactiveOnPolicyRunner,
)

# Leg-reflex redesign -- both action-space variants of the fully-rigid-legs
# isolation test above showed identical 100% falling, confirming that test
# couldn't validate or refute the relative-action hypothesis at all. Gives
# hip_pitch/roll + ankle_pitch/roll a small RL-controlled range for balance
# correction; hip_yaw/knee stay rigid (still zero locomotion/stepping).
register_mjlab_task(
    task_id="Humanoid-ArmsIsolationLegReflex-Flat-Unitree-G1",
    env_cfg=unitree_g1_arms_torso_isolation_leg_reflex_env_cfg(),
    play_env_cfg=unitree_g1_arms_torso_isolation_leg_reflex_env_cfg(play=True),
    rl_cfg=humanoid_arms_isolation_leg_reflex_ppo_runner_cfg(),
    runner_cls=ForceReactiveOnPolicyRunner,
)
