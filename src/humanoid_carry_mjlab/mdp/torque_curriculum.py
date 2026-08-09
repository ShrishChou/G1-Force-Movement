"""Torque-limit-aware force-curriculum bound (DUAL_AGENT_DESIGN.md section
10, task #86).

    tau_ext = J(q)^T F_ext
    |tau_nominal + tau_ext| <= alpha * tau_max

Bounds the admissible external force per Cartesian axis BEFORE sampling, so
the curriculum can never present a physically infeasible interaction and
then misread the resulting failure as insufficient learning -- a distinct
failure mode from what this project has diagnosed so far (see PLAN_LOG.md).

**Conservative decoupled per-axis approximation, chosen explicitly over a
per-pose joint LP/QP (2026-07-21 review)**: for each axis, the bound is the
minimum, over all 29 joints, of how much force that single joint alone
could tolerate on that axis given its own torque headroom and Jacobian
sensitivity. This ignores that a real force vector loads multiple joints
in a correlated way (a true joint feasible region could be less
conservative), but is simple, cheap, and never lets an infeasible
interaction through -- the property the design doc actually asks for.

mjlab exposes no public Jacobian or per-joint-torque-limit API (confirmed
by direct source read); this module replicates the only Jacobian-
computation precedent in the codebase
(``mjlab/envs/mdp/actions/differential_ik.py``'s low-level
``mujoco_warp.jac`` pattern) and builds the per-joint torque-limit array
from ``G1_ARTICULATION``'s own actuator groups (reused directly, not
re-derived/guessed numbers).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco_warp as mjwarp
import torch
import warp as wp

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def build_joint_torque_limits(entity: "Entity", device: str) -> torch.Tensor:
    """Per-joint effort_limit (N*m), in ``entity.joint_names`` order --
    assembled from the entity's own built actuators (``entity.actuators``,
    each carrying its configured ``effort_limit`` and resolved
    ``target_ids``), not hardcoded as 29 literal numbers. Raises if any
    joint has no resolved limit -- silently leaving a joint unconstrained
    would defeat the whole point of a torque-feasibility bound."""
    n_joints = len(entity.joint_names)
    tau_max = torch.zeros(n_joints, device=device)
    filled = torch.zeros(n_joints, dtype=torch.bool, device=device)
    for act in entity.actuators:
        effort_limit = act.cfg.effort_limit
        if effort_limit is None:
            continue
        ids = act.target_ids
        tau_max[ids] = float(effort_limit)
        filled[ids] = True
    if not bool(filled.all()):
        missing = [entity.joint_names[i] for i in range(n_joints) if not filled[i]]
        raise ValueError(
            f"build_joint_torque_limits: no effort_limit resolved for joint(s) {missing} -- "
            "torque-aware curriculum cannot bound admissible force without a torque limit for every joint."
        )
    return tau_max


def build_joint_stiffness(entity: "Entity", device: str) -> torch.Tensor:
    """Per-joint PD stiffness (N*m/rad), in ``entity.joint_names`` order --
    mirrors ``build_joint_torque_limits``' exact pattern/actuator-group
    iteration, just reading ``.cfg.stiffness`` instead of
    ``.cfg.effort_limit`` (both are plain fields on the built-in position
    actuator cfg). Used by the analytical upper controllers (Track C) to
    convert a joint-space displacement into an admissible-torque bound."""
    n_joints = len(entity.joint_names)
    kp = torch.zeros(n_joints, device=device)
    filled = torch.zeros(n_joints, dtype=torch.bool, device=device)
    for act in entity.actuators:
        stiffness = getattr(act.cfg, "stiffness", None)
        if stiffness is None:
            continue
        ids = act.target_ids
        kp[ids] = float(stiffness)
        filled[ids] = True
    if not bool(filled.all()):
        missing = [entity.joint_names[i] for i in range(n_joints) if not filled[i]]
        raise ValueError(f"build_joint_stiffness: no stiffness resolved for joint(s) {missing}.")
    return kp


class HandJacobianComputer:
    """Reusable, pre-allocated warp buffers for computing a body-fixed
    world-frame point's linear-velocity Jacobian w.r.t. one entity's
    actuated joints, on demand -- mirrors mjlab's own low-level pattern
    (``differential_ik.py``'s ``_compute_jacobian``), the only Jacobian
    precedent in this codebase (``Entity`` itself exposes no public
    Jacobian API)."""

    def __init__(self, env: "ManagerBasedRlEnv", entity: "Entity", joint_ids: torch.Tensor) -> None:
        self._env = env
        nworld = env.num_envs
        nv = env.sim.mj_model.nv
        with wp.ScopedDevice(env.sim.wp_device):
            self._jacp_wp = wp.zeros((nworld, 3, nv), dtype=float)
            self._jacr_wp = wp.zeros((nworld, 3, nv), dtype=float)
            self._point_wp = wp.zeros(nworld, dtype=wp.vec3)
            self._body_wp = wp.zeros(nworld, dtype=wp.int32)
        self._jacp_torch = wp.to_torch(self._jacp_wp)
        self._point_torch = wp.to_torch(self._point_wp).view(nworld, 3)
        self._joint_dof_ids = entity.indexing.joint_v_adr[joint_ids]

    def compute_jacp(self, body_id: int, point_w: torch.Tensor) -> torch.Tensor:
        """Linear-velocity Jacobian at world-frame point ``point_w`` (N,3),
        rigidly attached to ``body_id``, restricted to this entity's own
        joint columns (in the same order ``joint_ids`` was constructed
        with). Returns ``(N, 3, num_joints)``."""
        self._point_torch[:] = point_w
        self._body_wp.fill_(body_id)
        with wp.ScopedDevice(self._env.sim.wp_device):
            mjwarp.jac(
                self._env.sim.wp_model,
                self._env.sim.wp_data,
                self._jacp_wp,
                self._jacr_wp,
                self._point_wp,
                self._body_wp,
            )
        return self._jacp_torch[:, :, self._joint_dof_ids]


def torque_feasible_force_bound(
    jacp: torch.Tensor,
    tau_nominal: torch.Tensor,
    tau_max: torch.Tensor,
    alpha: float,
    axis_ratio: torch.Tensor,
) -> torch.Tensor:
    """Per-axis max ``|F|`` such that no single joint's total demanded
    torque (nominal gravity/Coriolis compensation plus this force's own
    contribution) would exceed ``alpha * tau_max``, for ANY force vector
    within the resulting axis-aligned box (not just axis-aligned force
    vectors).

    Critical subtlety, caught empirically (not derived correctly the first
    time): a joint's torque demand is ``J_j . F`` (a dot product over ALL
    3 axes), not 3 independent per-axis demands. Bounding each axis
    component as if it acted alone (``|F_axis| <= headroom_j /
    |J_j,axis|``) does NOT bound the combined dot product once F has
    nonzero components on multiple axes simultaneously (the general
    case -- direction is sampled as a random 3D unit vector, essentially
    never axis-aligned): the worst case within an axis-aligned box of
    half-widths ``(b_x,b_y,b_z)`` is ``|J_j,x|*b_x + |J_j,y|*b_y +
    |J_j,z|*b_z`` (attained at a box corner), which can be up to 3x a
    single axis's own bound when all three contribute comparably.
    Splitting the headroom across the 3 axes via ``axis_ratio`` (any
    per-env vector with ``sum(axis_ratio) == 1``) before the per-axis
    division makes that 3-term sum, in the worst case, exactly equal the
    intended headroom again -- confirmed by
    ``torque_curriculum_integration_gate.py`` (2026-07-21), which caught
    an uncorrected (no-split) version exceeding tau_max by >3x under a
    deliberately extreme sampled force.

    ``axis_ratio`` matches FALCON's own Eq. 5 exactly (Dirichlet(1,1,1)-
    sampled per resample, not a fixed 1/3 each -- see
    ``sample_axis_ratio``) -- confirmed directly from FALCON's own source
    (``_calculate_max_ee_forces``/``force_xyz_scale``), not guessed: this
    project independently derived the identical mathematical guarantee
    (any ``axis_ratio`` summing to 1 works) before finding FALCON's
    published equations, which is a stronger check on the reasoning than
    either alone.

    Per-hand headroom splitting (the previous ``headroom_fraction``
    parameter) has been REMOVED, not just defaulted to 1.0 -- with the
    caller now scoping ``jacp``/``tau_nominal``/``tau_max`` to ONE arm's
    own disjoint joint subset (see ``HandJacobianComputer``'s per-arm
    ``joint_ids``, matching FALCON's ``left_arm_dof_indices``/
    ``right_arm_dof_indices``, which never include the shared waist),
    the two hands' joint sets no longer overlap at all, so there is
    nothing left to split between them.

    Args:
        jacp: ``(N, 3, n_joints)`` -- this hand's Jacobian, restricted to
            THIS ARM'S OWN joints only (``HandJacobianComputer.
            compute_jacp``'s output, constructed with that arm's
            ``joint_ids``).
        tau_nominal: ``(N, n_joints)`` -- current gravity/Coriolis
            compensation torque (``qfrc_bias``, restricted to the same
            joint subset).
        tau_max: ``(n_joints,)`` -- per-joint effort limit, same subset
            (``build_joint_torque_limits``'s output, indexed down).
        alpha: safety margin fraction in ``(0, 1]``.
        axis_ratio: ``(N, 3)``, each row summing to 1 -- fraction of the
            per-joint headroom allocated to each Cartesian axis this
            call. Use ``sample_axis_ratio(n, device)`` for FALCON's own
            Dirichlet(1,1,1) sampling.

    Returns:
        ``(N, 3)`` -- max admissible ``|F_axis|`` per Cartesian axis, valid
        jointly (any combination of axis components within this box keeps
        every joint's total demand within ``alpha*tau_max``).
    """
    full_headroom = (alpha * tau_max.unsqueeze(0) - tau_nominal.abs()).clamp(min=0.0)  # (N, n_joints)
    # (N, n_joints) headroom per axis, broadcasting axis_ratio (N,3) against
    # full_headroom (N, n_joints) one axis at a time.
    jacp_abs = jacp.abs()  # (N, 3, n_joints)
    eps = 1e-6
    headroom_per_axis = full_headroom.unsqueeze(1) * axis_ratio.unsqueeze(-1)  # (N, 3, n_joints)
    per_joint_bound = headroom_per_axis / jacp_abs.clamp(min=eps)  # (N, 3, n_joints)
    # Joints with negligible sensitivity on this axis must NOT constrain it
    # at all -- force to +inf explicitly rather than relying on the eps
    # floor above, which would otherwise produce a spuriously SMALL bound
    # (headroom/eps can still be small if headroom itself is ~0, e.g. a
    # joint already near its torque limit from nominal load alone) for a
    # joint this force doesn't meaningfully act on.
    negligible = jacp_abs < 1e-4
    per_joint_bound = torch.where(negligible, torch.full_like(per_joint_bound, float("inf")), per_joint_bound)
    return per_joint_bound.min(dim=-1).values  # (N, 3)


def sample_axis_ratio(n: int, device: str) -> torch.Tensor:
    """FALCON's own Eq. 5 direction-ratio sampling: gamma ~ Dirichlet(1,1,1),
    i.e. gamma_x + gamma_y + gamma_z == 1, non-negative -- confirmed
    directly from FALCON's source (``force_xyz_scale = Dirichlet([1,1,1])
    .sample()``), not a fixed 1/3-1/3-1/3 split. Resample once per force
    cycle (matching FALCON's own per-resample cadence), not every step."""
    return torch.distributions.Dirichlet(torch.ones(3, device=device)).sample((n,))


def clamp_to_torque_feasible(force_vec: torch.Tensor, bound_per_axis: torch.Tensor) -> torch.Tensor:
    """Elementwise per-axis clamp of an already-sampled force vector down
    to the torque-feasible bound.

    Deliberately a CLAMP on top of the existing regime-based (carry/push
    lever-statics, yaw-coupled push resistance) magnitude model, not a
    replacement of it with a from-scratch direction+magnitude sampler --
    per explicit review (2026-07-21): that regime model is already
    physically-motivated and validated, not the "arbitrary fixed force
    range" the design doc's own framing was written against. This adds
    the missing safety property (never physically infeasible) without
    discarding the existing realism.
    """
    return torch.clamp(force_vec, min=-bound_per_axis, max=bound_per_axis)
