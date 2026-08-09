"""Track C, Architecture B upper controller: global-IK + posture-
regularized + smoothly-interpolated + quiet-hold arm controller.

Promoted from the scratchpad prototype (Stage C2 v2, PLAN_LOG.md
2026-07-23/24) into tracked code because Architecture B (2026-07-24 user
redirect) makes this a FROZEN, load-bearing component of real training
runs, not just an evaluation-time diagnostic script -- it drives the
arms every step while a NEW lower-body policy is trained against it.

Replaces the Stage-C2 local differential-IK controller, which Stage C3
diagnosis found unstable (89% fall rate vs. the learned actor's 34%
under the identical hard condition A) not because of target
discontinuity, integral windup, or excessive motion, but because its
per-step local DLS solve settles into a DIFFERENT, higher-gravitational-
load point on the arm's redundant null-space manifold than the learned
actor's own posture choice -- same end-effector position
(FK(q1)=FK(q2)=x*), worse posture for the frozen lower policy to balance
against, since that policy was only ever trained against the learned
actor's own posture distribution.

Design (per the diagnosis's own recommended fix):
    x* -> q_IK* (solved ONCE, to convergence, strongly regularized
          toward the nominal/default posture -- not re-solved every
          step) -> smooth joint-space interpolation -> quiet PD hold.
Re-solves ONLY when the commanded Cartesian target changes materially
(not on every control step) -- the local differential-IK controller's
core flaw was continuously re-solving fresh corrections forever, even
once already converged.

Kinematics-only iterative solve: mujoco_warp exposes no "solve IK to
convergence" primitive and moving the real simulated robot mid-solve
would corrupt physics, so each solve iterates via the same
kinematics-only technique already verified correct this session (write
a candidate arm qpos, call mujoco_warp.kinematics() to refresh forward
kinematics/Jacobians, read back site position + Jacobian, take a
posture-regularized DLS step, repeat) -- then RESTORES the true qpos
before returning to the real control loop. The true simulated state is
never touched outside of this scratch computation.

Runs on NATIVE BuiltinPositionActuator arms (this project's standard
arm actuator config) -- explicitly NOT the torque/motor path built for
the Cartesian-impedance experiment (``cartesian_impedance_controller``,
preserved separately in the scratchpad as a later branch per explicit
instruction: "Do not begin with the torque-controlled Cartesian
impedance controller").
"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.utils.lab_api.math import quat_apply

from humanoid_carry_mjlab.constants import (
    LEFT_HAND_SITE,
    LEFT_WRIST_BODY,
    RIGHT_HAND_SITE,
    RIGHT_WRIST_BODY,
)
from humanoid_carry_mjlab.mdp.observations import _ref_pose, _resolve_site_ids
from humanoid_carry_mjlab.mdp.torque_curriculum import (
    HandJacobianComputer,
    build_joint_stiffness,
    build_joint_torque_limits,
)
from humanoid_carry_mjlab.rl.residual_actor import ARM_SLICE, LEFT_ARM_SLICE, RIGHT_ARM_SLICE


class GlobalIKPostureController:
    def __init__(
        self,
        env,
        robot,
        hand_pose_command_name: str = "hand_pose",
        posture_weight: float = 0.3,
        damping: float = 0.3,
        convergence_iters: int = 24,
        material_change_threshold: float = 0.02,
        interp_time_s: float = 0.3,
        torque_safety_alpha: float = 0.8,
        reactive_gain: float = 0.15,
        reactive_max_dq: float = 0.05,
    ):
        """posture_weight: strength of the null-space regularizer pulling
        the solved joint target toward the nominal/default posture (the
        direct fix for the diagnosed problem -- biases the solver away
        from arbitrary redundant-manifold points toward the SAME kind of
        posture the learned actor's own training distribution covers).
        damping: DLS regularizer lambda, same role as Stage C2.
        convergence_iters: kinematics-only Newton-style iterations per
        solve (solving to convergence, not a single per-step correction
        -- the core architectural change from Stage C2). Raised 12 -> 24
        on 2026-07-26, which only became safe once the solve started
        returning its BEST iterate rather than its last (see the
        best-iterate note in _solve_arm below): with best-iterate
        tracking, result@k == min over j <= k of the old result@j, so a
        larger budget is monotonically non-worsening. Measured at 24 vs
        12: near-field residuals roughly halve (z-5cm 0.0201 -> 0.0128 m,
        x+5cm 0.0087 -> 0.0042 m) while the unreachable far target stays
        pinned at its 0.102 m minimum. Steady-state cost is ~0 because a
        re-solve only fires on a >2 cm target change
        (material_change_threshold), measured at 6.7% of steps.
        material_change_threshold: minimum Cartesian target movement (m)
        required to trigger a re-solve; below this, the controller holds
        its last solved posture quietly.
        interp_time_s: duration to smoothly interpolate from the current
        commanded posture to a newly solved one (avoids instant joint-
        target jumps).
        torque_safety_alpha: same convention as Stage C2 -- bounds the
        SOLVED target's distance from the current posture so a single
        re-solve can't demand an instantaneous large torque; the smooth
        interpolation handles the rest of the transition over time.

        reactive_gain/reactive_max_dq: a small, low-authority CONTINUOUS
        Jacobian-TRANSPOSE (not a full damped-least-squares solve --
        deliberately cheaper and lower-gain, a "trim" not a "re-solve")
        correction added on top of the quietly-held/interpolated target
        every step, proportional to the CURRENT Cartesian error. Added
        after finding that a pure solve-once-and-hold design (even
        confirmed to converge to the exact default/nominal posture) still
        degrades over a long horizon -- the learned actor apparently
        performs some continuous, low-level, proprioception-driven
        correction around its own nominal posture that a fully static
        hold cannot replicate. This term is intentionally an order of
        magnitude gentler than Stage C2's own per-step DLS correction
        (reactive_max_dq=0.05 rad vs. Stage C2's ~0.4-0.66 rad ceiling) --
        the goal is closing a small residual drift, not doing the IK
        solver's job every step again.
        """
        self.env = env
        self.robot = robot
        self.device = env.device
        self.hand_pose_command_name = hand_pose_command_name
        self.posture_weight = posture_weight
        self.damping = damping
        self.convergence_iters = convergence_iters
        self.material_change_threshold = material_change_threshold
        self.interp_time_s = interp_time_s
        self.reactive_gain = reactive_gain
        self.reactive_max_dq = reactive_max_dq
        self.step_dt = env.unwrapped.step_dt
        n = env.num_envs

        left_arm_joint_ids = torch.arange(
            LEFT_ARM_SLICE.start, LEFT_ARM_SLICE.stop, device=self.device, dtype=torch.long
        )
        right_arm_joint_ids = torch.arange(
            RIGHT_ARM_SLICE.start, RIGHT_ARM_SLICE.stop, device=self.device, dtype=torch.long
        )
        self._left_jac = HandJacobianComputer(env.unwrapped, robot, left_arm_joint_ids)
        self._right_jac = HandJacobianComputer(env.unwrapped, robot, right_arm_joint_ids)

        left_body_ids, _ = robot.find_bodies((LEFT_WRIST_BODY,), preserve_order=True)
        right_body_ids, _ = robot.find_bodies((RIGHT_WRIST_BODY,), preserve_order=True)
        self._left_body_id_global = int(robot.indexing.body_ids[int(left_body_ids[0])].item())
        self._right_body_id_global = int(robot.indexing.body_ids[int(right_body_ids[0])].item())
        self._left_site_id = _resolve_site_ids(robot, (LEFT_HAND_SITE,))[0]
        self._right_site_id = _resolve_site_ids(robot, (RIGHT_HAND_SITE,))[0]

        self._left_qpos_adr = robot.indexing.joint_q_adr[left_arm_joint_ids]
        self._right_qpos_adr = robot.indexing.joint_q_adr[right_arm_joint_ids]

        # Joint-limit clamps for the multi-iteration kinematics-only solve
        # (mjlab's own DifferentialIKAction uses this same buffer). Without
        # this, an unconverged/oscillating multi-iteration solve can wind
        # q_iter into a physically unreachable configuration over repeated
        # iterations -- confirmed as a real bug (3m+ "hand displacement"
        # under condition D before this fix), since a single per-step DLS
        # correction (Stage C2) never accumulated enough iterations in a
        # row to hit this, but this controller's 12-iteration solve did.
        limits = robot.data.soft_joint_pos_limits
        self._left_joint_lower = limits[:, left_arm_joint_ids, 0]
        self._left_joint_upper = limits[:, left_arm_joint_ids, 1]
        self._right_joint_lower = limits[:, right_arm_joint_ids, 0]
        self._right_joint_upper = limits[:, right_arm_joint_ids, 1]

        all_tau_max = build_joint_torque_limits(robot, self.device)
        all_stiffness = build_joint_stiffness(robot, self.device)
        self._left_tau_max = all_tau_max[LEFT_ARM_SLICE]
        self._right_tau_max = all_tau_max[RIGHT_ARM_SLICE]
        self._left_stiffness = all_stiffness[LEFT_ARM_SLICE]
        self._right_stiffness = all_stiffness[RIGHT_ARM_SLICE]
        self._left_max_dq_torque = (torque_safety_alpha * self._left_tau_max) / self._left_stiffness.clamp(min=1e-6)
        self._right_max_dq_torque = (torque_safety_alpha * self._right_tau_max) / self._right_stiffness.clamp(min=1e-6)

        self._left_default_q = robot.data.default_joint_pos[:, LEFT_ARM_SLICE].clone()
        self._right_default_q = robot.data.default_joint_pos[:, RIGHT_ARM_SLICE].clone()

        act_term = env.unwrapped.action_manager.get_term("joint_pos")
        scale_full = act_term.scale
        offset_full = act_term.offset
        self._scale_arm = scale_full[:, ARM_SLICE]
        self._offset_arm = offset_full[:, ARM_SLICE]

        # Persistent solved-posture + interpolation state.
        self._left_q_target = self._left_default_q.clone()
        self._right_q_target = self._right_default_q.clone()
        self._left_interp_start = self._left_default_q.clone()
        self._right_interp_start = self._right_default_q.clone()
        # Separate per-arm clocks -- a re-solve on one arm must not
        # perturb the other arm's independent interpolation progress.
        self._left_interp_elapsed = torch.full((n,), interp_time_s, device=self.device)  # start "converged"
        self._right_interp_elapsed = torch.full((n,), interp_time_s, device=self.device)
        self._left_last_solved_target_local = torch.full((n, 3), float("inf"), device=self.device)
        self._right_last_solved_target_local = torch.full((n, 3), float("inf"), device=self.device)

        # Per-step logged state (2026-07-24, Architecture B): populated at
        # the end of every compute_upper_action() call, read by the new
        # lower-policy observation terms in mdp/analytical_upper_observations.py.
        # Kept as plain tensors (not a dict-of-tensors last_log, unlike the
        # Cartesian-impedance controller) since Architecture B's obs terms
        # need direct, individually-typed tensors, not a generic logging
        # blob.
        self.last_q_cmd_arm = torch.cat(
            [self._left_default_q, self._right_default_q], dim=-1
        ).clone()  # (N, 14) radians
        self.last_arm_tracking_error = torch.zeros(n, 14, device=self.device)  # (N, 14) radians, q_cmd - actual q

        # Arm-actuator saturation (2026-07-24): actuator_force column order
        # follows MJCF/actuator REGISTRATION order, NOT entity.joint_names
        # order -- confirmed the hard way this session (see PLAN_LOG.md,
        # torque-controller decomposition). Resolve each arm joint's REAL
        # actuator index once here via mj_name2id, not entity.joint_names
        # position, to avoid silently reading the wrong column.
        mj_model = env.unwrapped.sim.mj_model
        arm_joint_names = robot.joint_names[ARM_SLICE]
        actuator_ids = [
            mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{name}") for name in arm_joint_names
        ]
        self._arm_actuator_ids = torch.tensor(actuator_ids, device=self.device, dtype=torch.long)
        self._arm_effort_limit = all_tau_max[ARM_SLICE]
        self.last_arm_saturation = torch.zeros(n, 14, device=self.device)  # (N, 14) in [0, 1]
        # SIGNED counterpart of last_arm_saturation (2026-07-26, ArchB lean
        # obs contract): tau / tau_lim in [-1, 1], same actuator_force source
        # and same one-step staleness -- only the abs() and the [0,1] clamp
        # differ. The unsigned version measured 99.95% of samples below 0.5,
        # i.e. it spent nearly all its dynamic range unused AND threw away the
        # direction of the load, which is exactly the bit that distinguishes
        # a push from a pull at the hand.
        self.last_arm_torque_norm = torch.zeros(n, 14, device=self.device)  # (N, 14) in [-1, 1]

        # Achieved solver residual |x* - FK(q_solved)| (metres) of the BEST
        # iterate found by the most recent re-solve of each arm -- exactly the
        # e_solver quantity Probe A reports, so evaluation can log it directly
        # instead of re-deriving it with its own scratch FK. Envs that did not
        # re-solve this step keep their previous value; zero before the first
        # solve (the arms are still holding the default posture then).
        self.last_solver_residual_left = torch.zeros(n, device=self.device)  # (N,) metres
        self.last_solver_residual_right = torch.zeros(n, device=self.device)  # (N,) metres

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.env.num_envs, device=self.device)
        self._left_q_target[env_ids] = self._left_default_q[env_ids]
        self._right_q_target[env_ids] = self._right_default_q[env_ids]
        self._left_interp_start[env_ids] = self._left_default_q[env_ids]
        self._right_interp_start[env_ids] = self._right_default_q[env_ids]
        self._left_interp_elapsed[env_ids] = self.interp_time_s
        self._right_interp_elapsed[env_ids] = self.interp_time_s
        self._left_last_solved_target_local[env_ids] = float("inf")
        self._right_last_solved_target_local[env_ids] = float("inf")
        default_arm = torch.cat([self._left_default_q, self._right_default_q], dim=-1)
        self.last_q_cmd_arm[env_ids] = default_arm[env_ids]
        self.last_arm_tracking_error[env_ids] = 0.0
        self.last_arm_saturation[env_ids] = 0.0
        self.last_arm_torque_norm[env_ids] = 0.0
        self.last_solver_residual_left[env_ids] = 0.0
        self.last_solver_residual_right[env_ids] = 0.0

    def _kinematics_refresh(self) -> None:
        sim = self.env.unwrapped.sim
        with wp.ScopedDevice(sim.wp_device):
            mjwarp.kinematics(sim.wp_model, sim.wp_data)

    def _solve_arm_global(
        self,
        jac_computer,
        body_id_global,
        site_id,
        qpos_adr,
        default_q,
        max_dq_torque,
        joint_lower,
        joint_upper,
        target_local,
        env_ids,
        side=None,
    ):
        """Kinematics-only iterative DLS solve, restricted to `env_ids`
        (only the envs whose target changed materially -- avoids wasted
        compute on envs still holding a converged posture). Returns the
        BEST-RESIDUAL (N_sub, 7) joint target seen over the iteration
        budget; does NOT modify the real simulated qpos on return
        (saved/restored internally). `side` ("left"/"right") selects which
        `last_solver_residual_*` buffer to record the achieved residual in."""
        sim = self.env.unwrapped.sim
        qpos_saved = sim.data.qpos.clone()

        ref_pos_w, ref_quat_w = _ref_pose(self.env.unwrapped, self.hand_pose_command_name)
        target_w_full = ref_pos_w + quat_apply(ref_quat_w, target_local)  # (N, 3), all envs (cheap)

        q_iter = sim.data.qpos[:, qpos_adr].clone()  # (N, 7) -- seed from current true posture
        # Best-iterate tracking (2026-07-26). This solve used to return the
        # LAST iterate of a FIXED convergence_iters budget, which is wrong in
        # BOTH directions -- measured, Probe A (logs/deploy/probe_A.json):
        #   target (0.45, 0.05, -0.10): residual bottoms out at 0.101 m at
        #     iteration 7, then gets monotonically WORSE -- 0.139 m at iter 12
        #     (the shipped budget), 0.216 m at iter 16 -- the solve overshoots
        #     into an oscillating branch;
        #   target current+5cm in x: merely budget-limited -- 0.00897 m at
        #     iter 12 and still improving at iter 16.
        # So no single hardcoded budget is right. Keeping the lowest-residual
        # iterate strictly dominates the last iterate at ANY budget, and makes
        # a LARGER budget safe (it can only help). It must be per-env: each env
        # carries its own target and its own convergence behaviour, so a scalar
        # early-stop would be wrong -- hence torch.where on an (N,) mask.
        # The residual is |x* - FK(q_iter)|, the same quantity Probe A reports,
        # and it is already computed by the loop below, so tracking costs only
        # ONE extra kinematics refresh (for the final iterate, which the loop
        # never scores because it scores q BEFORE its own update).
        # The SEED posture is deliberately not a candidate (scoring starts at
        # the first post-update iterate): the seed already sits on target
        # whenever the command has not moved, and admitting it would silently
        # cancel the posture regularizer's pull toward the nominal pose.
        best_q = q_iter.clone()  # (N, 7)
        best_res = torch.full((q_iter.shape[0],), float("inf"), device=q_iter.device)  # (N,)
        for it in range(self.convergence_iters):
            sim.data.qpos[:, qpos_adr] = q_iter
            self._kinematics_refresh()
            site_pos_w = self.robot.data.site_pos_w[:, site_id, :]
            error_w = target_w_full - site_pos_w  # (N, 3)

            if it > 0:
                best_q, best_res = self._track_best(q_iter, error_w, best_q, best_res)

            jacp = jac_computer.compute_jacp(body_id_global, site_pos_w)  # (N, 3, 7)
            JTJ = torch.einsum("bti,btj->bij", jacp, jacp)
            JTdx = torch.einsum("bti,bt->bi", jacp, error_w)

            lam2 = max(self.damping, 1e-6) ** 2
            JTJ.diagonal(dim1=-2, dim2=-1).add_(lam2)
            # Posture regularization: pulls the null-space component of the
            # solution toward the default/nominal arm pose -- the direct
            # fix for the diagnosed "different redundant branch" problem.
            wpost2 = self.posture_weight**2
            JTJ.diagonal(dim1=-2, dim2=-1).add_(wpost2)
            JTdx = JTdx + wpost2 * (default_q - q_iter)

            dq = torch.linalg.solve(JTJ, JTdx)
            dq = dq.clamp(-max_dq_torque.unsqueeze(0), max_dq_torque.unsqueeze(0))
            q_iter = (q_iter + dq).clamp(joint_lower, joint_upper)

        # Score the final iterate as well: the loop scores q BEFORE applying
        # its own update, so the last update would otherwise never be a
        # candidate (and at a well-chosen budget it is often the best one).
        sim.data.qpos[:, qpos_adr] = q_iter
        self._kinematics_refresh()
        error_w = target_w_full - self.robot.data.site_pos_w[:, site_id, :]
        best_q, best_res = self._track_best(q_iter, error_w, best_q, best_res)

        # Restore true simulated state -- this solve must be invisible to physics.
        sim.data.qpos[:] = qpos_saved
        self._kinematics_refresh()
        if side is not None:
            residual_buf = self.last_solver_residual_left if side == "left" else self.last_solver_residual_right
            residual_buf[env_ids] = best_res[env_ids]
        return best_q[env_ids]

    @staticmethod
    def _track_best(q_iter, error_w, best_q, best_res):
        """Per-env running minimum over iterates of the Cartesian residual
        |x* - FK(q_iter)|. Pure torch.where on an (N,) mask -- no Python
        branching, since different envs converge (or diverge) differently.
        A non-finite residual compares False and is therefore never
        selected, so a blown-up env falls back to its best finite iterate."""
        res = torch.linalg.vector_norm(error_w, dim=-1)  # (N,)
        improved = res < best_res  # (N,) bool
        return (
            torch.where(improved.unsqueeze(-1), q_iter, best_q),
            torch.where(improved, res, best_res),
        )

    def _update_arm(
        self,
        jac_computer,
        body_id_global,
        site_id,
        qpos_adr,
        default_q,
        max_dq_torque,
        joint_lower,
        joint_upper,
        q_target,
        interp_start,
        interp_elapsed,
        last_solved_target_local,
        hand_index,
        side,
    ):
        hand_pose_term = self.env.unwrapped.command_manager.get_term(self.hand_pose_command_name)
        target_local = hand_pose_term.target_local(hand_index)

        jump = torch.norm(target_local - last_solved_target_local, dim=-1)
        resolve_mask = jump > self.material_change_threshold
        env_ids = resolve_mask.nonzero(as_tuple=False).flatten()
        if env_ids.numel() > 0:
            new_target = self._solve_arm_global(
                jac_computer,
                body_id_global,
                site_id,
                qpos_adr,
                default_q,
                max_dq_torque,
                joint_lower,
                joint_upper,
                target_local,
                env_ids,
                side=side,
            )
            # Interpolation restarts FROM WHEREVER THE ARM CURRENTLY IS
            # (the commanded posture right before this re-solve), not from
            # the old solved target -- avoids a discontinuity if a new
            # material change arrives before the previous interpolation finished.
            current_cmd = self._current_commanded_q(q_target, interp_start, interp_elapsed)
            interp_start[env_ids] = current_cmd[env_ids]
            q_target[env_ids] = new_target
            last_solved_target_local[env_ids] = target_local[env_ids]
            interp_elapsed[env_ids] = 0.0

        return q_target, interp_start

    def _current_commanded_q(self, q_target, interp_start, interp_elapsed):
        alpha = (interp_elapsed / self.interp_time_s).clamp(0.0, 1.0).unsqueeze(-1)
        return interp_start + alpha * (q_target - interp_start)

    def _reactive_trim(self, jac_computer, body_id_global, site_id, target_local):
        """Small, low-authority Jacobian-TRANSPOSE correction (not a full
        DLS solve -- deliberately cheaper/lower-gain, see __init__
        docstring) proportional to the CURRENT Cartesian error against
        the real, live simulated state (no kinematics-only scratch solve
        here -- this runs every step against the true pose)."""
        site_pos_w = self.robot.data.site_pos_w[:, site_id, :]
        ref_pos_w, ref_quat_w = _ref_pose(self.env.unwrapped, self.hand_pose_command_name)
        target_w = ref_pos_w + quat_apply(ref_quat_w, target_local)
        error_w = target_w - site_pos_w  # (N, 3)
        jacp = jac_computer.compute_jacp(body_id_global, site_pos_w)  # (N, 3, 7)
        dq = self.reactive_gain * torch.einsum("bti,bt->bi", jacp, error_w)  # (N, 7)
        return dq.clamp(-self.reactive_max_dq, self.reactive_max_dq)

    def compute_upper_action(self) -> torch.Tensor:
        self._left_q_target, self._left_interp_start = self._update_arm(
            self._left_jac,
            self._left_body_id_global,
            self._left_site_id,
            self._left_qpos_adr,
            self._left_default_q,
            self._left_max_dq_torque,
            self._left_joint_lower,
            self._left_joint_upper,
            self._left_q_target,
            self._left_interp_start,
            self._left_interp_elapsed,
            self._left_last_solved_target_local,
            0,
            "left",
        )
        self._right_q_target, self._right_interp_start = self._update_arm(
            self._right_jac,
            self._right_body_id_global,
            self._right_site_id,
            self._right_qpos_adr,
            self._right_default_q,
            self._right_max_dq_torque,
            self._right_joint_lower,
            self._right_joint_upper,
            self._right_q_target,
            self._right_interp_start,
            self._right_interp_elapsed,
            self._right_last_solved_target_local,
            1,
            "right",
        )

        self._left_interp_elapsed = (self._left_interp_elapsed + self.step_dt).clamp(max=self.interp_time_s)
        self._right_interp_elapsed = (self._right_interp_elapsed + self.step_dt).clamp(max=self.interp_time_s)

        q_cmd_left = self._current_commanded_q(self._left_q_target, self._left_interp_start, self._left_interp_elapsed)
        q_cmd_right = self._current_commanded_q(
            self._right_q_target, self._right_interp_start, self._right_interp_elapsed
        )

        hand_pose_term = self.env.unwrapped.command_manager.get_term(self.hand_pose_command_name)
        left_target_local = hand_pose_term.target_local(0)
        right_target_local = hand_pose_term.target_local(1)
        q_cmd_left = q_cmd_left + self._reactive_trim(
            self._left_jac, self._left_body_id_global, self._left_site_id, left_target_local
        )
        q_cmd_right = q_cmd_right + self._reactive_trim(
            self._right_jac, self._right_body_id_global, self._right_site_id, right_target_local
        )

        q_cmd_arm = torch.cat([q_cmd_left, q_cmd_right], dim=-1)  # (N, 14)

        # Logged state for the lower policy's observations (Architecture B).
        self.last_q_cmd_arm = q_cmd_arm.detach()
        actual_q_arm = self.robot.data.joint_pos[:, ARM_SLICE]
        self.last_arm_tracking_error = (q_cmd_arm - actual_q_arm).detach()
        sim = self.env.unwrapped.sim
        actuator_force_arm = sim.data.actuator_force[:, self._arm_actuator_ids]
        tau_norm = actuator_force_arm / self._arm_effort_limit.clamp(min=1e-6)
        self.last_arm_saturation = tau_norm.abs().clamp(0.0, 1.0).detach()
        self.last_arm_torque_norm = tau_norm.clamp(-1.0, 1.0).detach()

        upper_action = (q_cmd_arm - self._offset_arm) / self._scale_arm
        return upper_action.clamp(-1.0, 1.0)
