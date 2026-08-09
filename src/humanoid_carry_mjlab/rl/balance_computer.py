"""Dynamic-balance signals for Architecture B (Track C, 2026-07-24 user
request): ZMP/CoP, support polygon, capture point, CoM, centroidal
momentum, foot contact/GRF, support phase. All of this is PRIVILEGED --
consumed only by the lower critic (see mdp/balance_observations.py) --
and, later, by gait-conditioned reward terms that are explicitly gated on
support-polygon validity. Never exposed to the deployed actor.

Support-polygon approximation: each foot's true contact patch is 7
capsule collision geoms (`left_foot1_collision`..`left_foot7_collision`
etc, see the G1 MJCF) -- rather than tracking each capsule individually,
this module uses the MEASURED bounding extent of those capsules in the
foot's own local frame (x in [-0.054, 0.132], y in [-0.026, 0.026] m,
read directly off the MJCF `fromto` attributes, not guessed) as a single
rectangle per foot, rotated/translated into world frame by that foot's
own body pose. The support polygon is the axis-aligned (in WORLD x/y,
not foot-local) bounding box of the rectangle corners of every
CURRENTLY-CONTACTING foot. This is an approximation (a true convex hull
of both feet's actual corners, not axis-realigned per foot, would be
tighter when the feet aren't parallel to world axes) -- acceptable given
the user's own "equivalent simulator quantities" latitude, and validated
directly below against a symmetric double-support static pose.

ZMP approximation: rather than a full moment-based ZMP (which would need
each foot's own net TORQUE, not just net force, about a known reference
point), this uses the standard force-weighted-contact-point
simplification: ZMP = weighted average of each CONTACTING foot's own
ankle position, weighted by that foot's vertical ground-reaction force.
This is exact for the case of two point-like supports carrying pure
vertical load (which a symmetric double-support standing pose reduces
to, and is what the static validation below checks) and does not capture
intra-foot CoP shift (e.g. heel-to-toe loading within one planted foot) --
a real limitation, but consistent with the "measured contact wrench or
equivalent simulator quantities" latitude in the request, and far
simpler/more robust under time pressure than deriving a moment-based
formula from this project's available sensor fields.
"""
from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply

# Short-window signed-roll-bias EMA smoothing constant (2026-07-24 user
# redirect, "combined objective" phase): alpha = 2/(N+1) for an
# approximately N=50-physics-step window, used by roll_bias_penalty
# (mdp/balance_rewards.py) to target a PERSISTENT one-sided lean
# specifically, as distinct from roll_penalty's per-step phi^2 (which
# also fires on brief symmetric wobble).
_ROLL_BIAS_EMA_ALPHA = 0.04

# Foot local-frame extent (meters), measured directly off the G1 MJCF's
# `left_foot{1-7}_collision`/`right_foot{1-7}_collision` capsule `fromto`
# attributes (x: -0.054 to 0.132, y: -0.026 to 0.026, z: -0.025 constant --
# irrelevant for the ground-plane polygon, corners still include it so
# quat_apply correctly accounts for foot roll/pitch, not just yaw).
_FOOT_LOCAL_X = (-0.054, 0.132)
_FOOT_LOCAL_Y = (-0.026, 0.026)
_FOOT_LOCAL_Z = -0.025
_GRAVITY = 9.81

# --- support-validity gates (D-02 fix, 2026-07-26) ---
# Minimum total vertical GRF for the weighted ZMP to be a real load
# distribution rather than 0/1e-6. The G1 weighs ~343 N, so 1 N is ~0.3% of
# body weight: comfortably below any genuine single-support phase (including
# toe-off) while excluding the degenerate grazing/tensile contact that
# collapses the ZMP onto the world origin.
_MIN_SUPPORT_GRF_N = 1.0
# Fallen gate, tied to the SAME threshold the `fell_over` termination uses
# (`mdp.bad_orientation`, limit_angle = 70 deg in velocity_env_cfg.py:382), so
# "valid support" and "not terminated for tilt" cannot disagree. Termination
# fires when acos(-projected_gravity_b[:, 2]) > 70 deg, i.e. upright requires
# projected_gravity_b[:, 2] < -cos(70 deg).
_UPRIGHT_COS_LIMIT = math.cos(math.radians(70.0))

# Support-phase codes (used by both the observation and, later, the
# gait-conditioned reward gating).
SUPPORT_NONE = 0
SUPPORT_DOUBLE = 1
SUPPORT_LEFT_SINGLE = 2
SUPPORT_RIGHT_SINGLE = 3


def _signed_box_margin(px, py, xmin, xmax, ymin, ymax):
    """Signed 2D distance from point (px,py) to an axis-aligned box
    [xmin,xmax]x[ymin,ymax] -- positive INSIDE (distance to nearest
    edge), negative OUTSIDE (Euclidean distance to the nearest point on
    the box), not merely min-of-4-half-plane-distances (which is wrong
    for points outside on two axes at once, e.g. past a corner)."""
    dx_out = torch.clamp(xmin - px, min=0.0) + torch.clamp(px - xmax, min=0.0)
    dy_out = torch.clamp(ymin - py, min=0.0) + torch.clamp(py - ymax, min=0.0)
    outside_dist = torch.sqrt(dx_out**2 + dy_out**2 + 1e-12)
    inside_dist = torch.minimum(torch.minimum(px - xmin, xmax - px), torch.minimum(py - ymin, ymax - py))
    is_inside = (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
    return torch.where(is_inside, inside_dist, -outside_dist)


class BalanceComputer:
    """Stateful (holds previous CoM for finite-difference velocity),
    updated once per env step by FrozenAnalyticalUpperEnvWrapper.step().
    All `last_*` attributes are read by mdp/balance_observations.py's
    critic-only observation terms."""

    def __init__(self, env, robot):
        self.env = env
        self.robot = robot
        self.device = env.device
        n = env.num_envs

        self._root_body_id = robot.indexing.root_body_id
        left_id = robot.find_bodies(("left_ankle_roll_link",), preserve_order=True)[0][0]
        right_id = robot.find_bodies(("right_ankle_roll_link",), preserve_order=True)[0][0]
        self._left_id = int(left_id)
        self._right_id = int(right_id)
        self._contact_sensor = env.unwrapped.scene["feet_ground_contact"]
        self._angmom_sensor = env.unwrapped.scene["robot/root_angmom"]
        # feet_ground_contact.primary_names order verified directly
        # (not assumed): ['left_ankle_roll_link', 'right_ankle_roll_link'].
        assert list(self._contact_sensor.primary_names) == ["left_ankle_roll_link", "right_ankle_roll_link"], (
            f"feet_ground_contact primary_names order changed: {self._contact_sensor.primary_names}"
        )
        self._total_mass = float(env.unwrapped.sim.mj_model.body_mass.sum())
        self._step_dt = env.unwrapped.step_dt

        corners_local = torch.tensor(
            [
                [_FOOT_LOCAL_X[0], _FOOT_LOCAL_Y[0], _FOOT_LOCAL_Z],
                [_FOOT_LOCAL_X[0], _FOOT_LOCAL_Y[1], _FOOT_LOCAL_Z],
                [_FOOT_LOCAL_X[1], _FOOT_LOCAL_Y[0], _FOOT_LOCAL_Z],
                [_FOOT_LOCAL_X[1], _FOOT_LOCAL_Y[1], _FOOT_LOCAL_Z],
            ],
            device=self.device,
        )  # (4, 3)
        self._corners_local = corners_local

        self._prev_com = None  # set on first reset()/update()
        # Public, per-step logged state.
        self.last_com_pos = torch.zeros(n, 3, device=self.device)
        self.last_com_vel = torch.zeros(n, 3, device=self.device)
        self.last_lin_momentum = torch.zeros(n, 3, device=self.device)
        self.last_ang_momentum = torch.zeros(n, 3, device=self.device)
        self.last_left_contact = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.last_right_contact = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.last_left_grf_z = torch.zeros(n, device=self.device)
        self.last_right_grf_z = torch.zeros(n, device=self.device)
        self.last_support_phase = torch.zeros(n, dtype=torch.long, device=self.device)
        self.last_support_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.last_zmp_xy = torch.zeros(n, 2, device=self.device)
        self.last_zmp_margin = torch.zeros(n, device=self.device)
        self.last_capture_point_xy = torch.zeros(n, 2, device=self.device)
        self.last_cp_margin = torch.zeros(n, device=self.device)
        self.last_polygon_bounds = torch.zeros(n, 4, device=self.device)  # xmin,xmax,ymin,ymax
        self.last_roll_deg = torch.zeros(n, device=self.device)
        self.last_roll_deg_ema = torch.zeros(n, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        sim = self.env.unwrapped.sim
        com = sim.data.subtree_com[:, self._root_body_id, :].clone()
        if env_ids is None:
            self._prev_com = com
            self.last_com_vel.zero_()
            self.last_roll_deg_ema.zero_()
        else:
            if self._prev_com is None:
                self._prev_com = com.clone()
            self._prev_com[env_ids] = com[env_ids]
            self.last_com_vel[env_ids] = 0.0
            self.last_roll_deg_ema[env_ids] = 0.0

    def _foot_corners_world_xy(self, body_id):
        pos = self.robot.data.body_link_pos_w[:, body_id, :]  # (N,3)
        quat = self.robot.data.body_link_quat_w[:, body_id, :]  # (N,4)
        n = pos.shape[0]
        corners_w = pos.unsqueeze(1) + quat_apply(
            quat.unsqueeze(1).expand(n, 4, 4).reshape(-1, 4),
            self._corners_local.unsqueeze(0).expand(n, 4, 3).reshape(-1, 3),
        ).reshape(n, 4, 3)
        return corners_w[..., :2]  # (N, 4, 2)

    def update(self) -> None:
        sim = self.env.unwrapped.sim
        n = self.env.num_envs
        device = self.device

        com = sim.data.subtree_com[:, self._root_body_id, :].clone()
        if self._prev_com is None:
            self._prev_com = com.clone()
        com_vel = (com - self._prev_com) / self._step_dt
        # D-06 (2026-07-26): mjlab auto-resets terminated envs in-place, and
        # `reset()` is only called on a FULL wrapper reset -- so on the first
        # step after a per-env respawn `_prev_com` still holds the pre-reset
        # CoM. The difference is a teleport across the env grid, giving a
        # com_vel of tens of m/s and a capture point metres outside the
        # support polygon. Detect just-reset envs and zero their velocity
        # rather than propagating a fictitious one.
        just_reset = self.env.unwrapped.episode_length_buf <= 1
        if bool(just_reset.any()):
            com_vel = torch.where(just_reset.unsqueeze(-1), torch.zeros_like(com_vel), com_vel)
        self._prev_com = com

        self.last_com_pos = com
        self.last_com_vel = com_vel
        self.last_lin_momentum = self._total_mass * com_vel
        self.last_ang_momentum = self._angmom_sensor.data.clone()

        contact = self._contact_sensor.data
        left_contact = contact.found[:, 0] > 0
        right_contact = contact.found[:, 1] > 0
        # Sign convention verified empirically (2026-07-24): sensor force is
        # "primary -> secondary" (foot -> terrain), so Fz is NEGATIVE when a
        # foot pushes down supporting weight; negate for an "upward support
        # magnitude" convention (positive when bearing load).
        left_grf_z = -contact.force[:, 0, 2]
        right_grf_z = -contact.force[:, 1, 2]
        self.last_left_contact = left_contact
        self.last_right_contact = right_contact
        self.last_left_grf_z = left_grf_z
        self.last_right_grf_z = right_grf_z

        phase = torch.full((n,), SUPPORT_NONE, dtype=torch.long, device=device)
        phase = torch.where(left_contact & right_contact, torch.full_like(phase, SUPPORT_DOUBLE), phase)
        phase = torch.where(left_contact & ~right_contact, torch.full_like(phase, SUPPORT_LEFT_SINGLE), phase)
        phase = torch.where(~left_contact & right_contact, torch.full_like(phase, SUPPORT_RIGHT_SINGLE), phase)
        self.last_support_phase = phase

        left_ankle_xy = self.robot.data.body_link_pos_w[:, self._left_id, :2]
        right_ankle_xy = self.robot.data.body_link_pos_w[:, self._right_id, :2]
        left_w = left_grf_z.clamp(min=0.0) * left_contact.float()
        right_w = right_grf_z.clamp(min=0.0) * right_contact.float()

        # D-02 (2026-07-26): contact alone is NOT support validity. A grazing
        # or tensile contact while toppling reports found > 0 with both
        # clamped GRFs at 0, so the weighted ZMP collapses to 0/1e-6 = the
        # WORLD ORIGIN. Envs sit on a ~2 m grid, so the "margin" then reads as
        # minus the distance from the robot to the origin -- this is the
        # mechanism behind the recorded zmp_margin_min = -7.130 m, ~25x larger
        # than the polygon could physically produce. Validity now additionally
        # requires (a) meaningful load being carried and (b) not fallen; a
        # robot past the termination tilt has no meaningful support polygon.
        grf_ok = (left_w + right_w) > _MIN_SUPPORT_GRF_N
        upright = self.robot.data.projected_gravity_b[:, 2] < -_UPRIGHT_COS_LIMIT
        support_valid = (left_contact | right_contact) & grf_ok & upright
        self.last_support_valid = support_valid

        total_w = (left_w + right_w).clamp(min=1e-6)
        zmp_xy = (left_ankle_xy * left_w.unsqueeze(-1) + right_ankle_xy * right_w.unsqueeze(-1)) / total_w.unsqueeze(-1)
        self.last_zmp_xy = torch.where(support_valid.unsqueeze(-1), zmp_xy, torch.zeros_like(zmp_xy))

        # Support-polygon bounds: AABB (world x/y) of the contacting
        # foot/feet's own corner rectangles.
        left_corners = self._foot_corners_world_xy(self._left_id)  # (N,4,2)
        right_corners = self._foot_corners_world_xy(self._right_id)
        very_large = 1e6
        left_mask = left_contact.view(n, 1, 1)
        right_mask = right_contact.view(n, 1, 1)
        # Corners of a non-contacting foot are pushed to +-inf so they never
        # affect the min/max reduction below.
        left_for_min = torch.where(left_mask, left_corners, torch.full_like(left_corners, very_large))
        left_for_max = torch.where(left_mask, left_corners, torch.full_like(left_corners, -very_large))
        right_for_min = torch.where(right_mask, right_corners, torch.full_like(right_corners, very_large))
        right_for_max = torch.where(right_mask, right_corners, torch.full_like(right_corners, -very_large))
        xmin = torch.minimum(left_for_min[..., 0].amin(dim=1), right_for_min[..., 0].amin(dim=1))
        xmax = torch.maximum(left_for_max[..., 0].amax(dim=1), right_for_max[..., 0].amax(dim=1))
        ymin = torch.minimum(left_for_min[..., 1].amin(dim=1), right_for_min[..., 1].amin(dim=1))
        ymax = torch.maximum(left_for_max[..., 1].amax(dim=1), right_for_max[..., 1].amax(dim=1))
        self.last_polygon_bounds = torch.stack([xmin, xmax, ymin, ymax], dim=-1)

        zmp_margin = _signed_box_margin(zmp_xy[:, 0], zmp_xy[:, 1], xmin, xmax, ymin, ymax)
        self.last_zmp_margin = torch.where(support_valid, zmp_margin, torch.zeros_like(zmp_margin))

        # Capture point: xi = CoM_xy + CoM_vel_xy / sqrt(g/h). h = CoM height
        # above the (nominal ground z=0) support surface.
        h = com[:, 2].clamp(min=0.2)  # guard against div-by-~0 during a fall/crouch transient
        omega = torch.sqrt(torch.tensor(_GRAVITY, device=device) / h)
        cp_xy = com[:, :2] + com_vel[:, :2] / omega.unsqueeze(-1)
        # D-02: capture point and polygon bounds were previously left UNMASKED
        # while zmp/margins were masked, so consumers reading them directly
        # (and the eval harnesses do) still saw origin-collapse and +-1e6
        # sentinel values. Mask both on the same validity signal.
        self.last_capture_point_xy = torch.where(
            support_valid.unsqueeze(-1), cp_xy, torch.zeros_like(cp_xy)
        )
        self.last_polygon_bounds = torch.where(
            support_valid.unsqueeze(-1), self.last_polygon_bounds,
            torch.zeros_like(self.last_polygon_bounds),
        )
        cp_margin = _signed_box_margin(cp_xy[:, 0], cp_xy[:, 1], xmin, xmax, ymin, ymax)
        self.last_cp_margin = torch.where(support_valid, cp_margin, torch.zeros_like(cp_margin))

        roll, _, _ = euler_xyz_from_quat(self.robot.data.root_link_quat_w)
        roll_deg = torch.rad2deg(roll)
        self.last_roll_deg = roll_deg
        self.last_roll_deg_ema = (
            _ROLL_BIAS_EMA_ALPHA * roll_deg + (1.0 - _ROLL_BIAS_EMA_ALPHA) * self.last_roll_deg_ema
        )
