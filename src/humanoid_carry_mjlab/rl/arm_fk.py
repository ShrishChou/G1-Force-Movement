"""Bare-kinematics arm forward-kinematics helper, used to measure whether
substituting the demo policy's per-joint value moves the hand closer to
or further from the commanded target -- shared by the offline matched-
state diagnostics and BCResidualPPO's periodic per-joint BC-weight
recompute (see PLAN_LOG.md, "DECISIVE" / distribution-shift entries).

Purely kinematic (``mujoco.mj_kinematics`` on a bare compiled model, no
physics/actuator dynamics) -- action -> joint target uses the same
``default_offset + scale * raw_action`` convention as
``JointPositionActionCfg`` (``use_default_offset=True``, ``scale=0.25``,
confirmed in ``g1_base/velocity_env_cfg.py``).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE, get_spec

ACTION_SCALE = 0.25


class ArmFK:
    """Constructed once (lazily, when joint names first become available
    from the live env), reused for every subsequent recompute."""

    def __init__(self, joint_names: list[str]) -> None:
        self.waist_names = list(joint_names[12:15])
        self.left_arm_names = list(joint_names[15:22])
        self.right_arm_names = list(joint_names[22:29])
        self.arm_joint_names = self.left_arm_names + self.right_arm_names
        self.name_to_idx = {n: i for i, n in enumerate(joint_names[:29])}

        spec = get_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.qposadr = {n: self.model.joint(n).qposadr[0] for n in self.waist_names + self.arm_joint_names}
        self.left_site_id = self.model.site(LEFT_HAND_SITE).id
        self.right_site_id = self.model.site(RIGHT_HAND_SITE).id
        qpos0 = self.data.qpos.copy()
        qpos0[0:3] = 0.0
        qpos0[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.qpos0 = qpos0
        self.default_offset = {n: qpos0[self.qposadr[n]] for n in self.waist_names + self.arm_joint_names}

    def joint_target(self, raw_action_29: np.ndarray, name: str) -> float:
        return self.default_offset[name] + ACTION_SCALE * raw_action_29[self.name_to_idx[name]]

    def arm_targets(self, raw_action_29: np.ndarray, names: list[str]) -> np.ndarray:
        return np.array([self.joint_target(raw_action_29, n) for n in names])

    def fk_hand_pos(self, waist_targets, left_arm_targets, right_arm_targets):
        qpos = self.qpos0.copy()
        for n, v in zip(self.waist_names, waist_targets):
            qpos[self.qposadr[n]] = v
        for n, v in zip(self.left_arm_names, left_arm_targets):
            qpos[self.qposadr[n]] = v
        for n, v in zip(self.right_arm_names, right_arm_targets):
            qpos[self.qposadr[n]] = v
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.left_site_id].copy(), self.data.site_xpos[self.right_site_id].copy()

    def per_joint_frac_closer(
        self,
        current_action: torch.Tensor,
        demo_action: torch.Tensor,
        target: torch.Tensor,
        max_samples: int = 300,
    ) -> dict[str, float]:
        """``current_action``/``demo_action``: (N, 29) raw actions (same
        pre-clip space). ``target``: (N, 6) left(3)+right(3) commanded
        hand position, same reference frame as FK's own free-joint-
        pinned-to-identity convention (base/pelvis frame). Returns
        ``{joint_name: frac_closer_to_target}`` -- fraction of sampled
        states where substituting ONLY that joint's demo value (rest =
        current_action's own) lands closer to target than
        current_action's own baseline.
        """
        n = current_action.shape[0]
        idx = np.random.default_rng().choice(n, size=min(n, max_samples), replace=False)
        cur_np = current_action[idx].detach().cpu().numpy()
        demo_np = demo_action[idx].detach().cpu().numpy()
        tgt_np = target[idx].detach().cpu().numpy()

        closer_counts = {n_: 0 for n_ in self.arm_joint_names}
        total = 0
        for e in range(cur_np.shape[0]):
            waist_targets = np.array([self.joint_target(cur_np[e], n_) for n_ in self.waist_names])
            cur_left = self.arm_targets(cur_np[e], self.left_arm_names)
            cur_right = self.arm_targets(cur_np[e], self.right_arm_names)
            tgt_left, tgt_right = tgt_np[e, :3], tgt_np[e, 3:6]

            fk_cur_left, fk_cur_right = self.fk_hand_pos(waist_targets, cur_left, cur_right)
            d_baseline = (np.linalg.norm(fk_cur_left - tgt_left) + np.linalg.norm(fk_cur_right - tgt_right)) / 2

            for jn in self.arm_joint_names:
                left_m, right_m = cur_left.copy(), cur_right.copy()
                if jn in self.left_arm_names:
                    left_m[self.left_arm_names.index(jn)] = self.joint_target(demo_np[e], jn)
                else:
                    right_m[self.right_arm_names.index(jn)] = self.joint_target(demo_np[e], jn)
                fk_m_left, fk_m_right = self.fk_hand_pos(waist_targets, left_m, right_m)
                d_m = (np.linalg.norm(fk_m_left - tgt_left) + np.linalg.norm(fk_m_right - tgt_right)) / 2
                if d_m < d_baseline:
                    closer_counts[jn] += 1
            total += 1

        return {jn: closer_counts[jn] / total for jn in self.arm_joint_names}
