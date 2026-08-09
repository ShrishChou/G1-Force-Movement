"""Bimanual hand position commands in the robot base frame."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from humanoid_carry_mjlab.constants import (
    HAND_WORKSPACE,
    LEFT_HAND_SITE,
    RIGHT_HAND_SITE,
    HandWorkspaceRanges,
)
from humanoid_carry_mjlab.mdp.observations import _site_pos_b, _site_pos_torso

if TYPE_CHECKING:
    import viser
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


class BimanualHandPoseCommand(CommandTerm):
    """Samples independent left/right hand position targets in the base frame.

    Command layout: ``[x_L, y_L, z_L, x_R, y_R, z_R]`` (6,).
    """

    cfg: BimanualHandPoseCommandCfg

    def __init__(self, cfg: BimanualHandPoseCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.hand_pose_b = torch.zeros(self.num_envs, 6, device=self.device)
        self.metrics["error_left_hand"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_right_hand"] = torch.zeros(self.num_envs, device=self.device)

        # Frame-consistency fix (2026-07-22, see PLAN_LOG.md): explicit,
        # inspectable cfg field -- not an ambient env var -- is the SINGLE
        # source of truth every consumer (observation, reward,
        # deterministic curriculum metric, offline diagnostic) reads to
        # decide which frame hand-tracking error is computed in. Off by
        # default (matches this project's convention for every new lever,
        # and reproduces every pre-existing run's exact prior behavior).
        self.torso_relative = cfg.torso_relative
        # Torso-local equivalent of hand_pose_b, computed ONCE per
        # resample (see _convert_to_torso_frame) -- NOT a reinterpretation
        # of the same numbers, a genuine conversion that reconstructs the
        # identical world-space point at the moment of sampling, then
        # (by construction, since it's re-applied against the CURRENT
        # torso pose every step downstream) rigidly follows the torso
        # from then on -- the property that actually removes waist-
        # rotation sensitivity, unlike a naive frame relabeling.
        self.hand_pose_torso = torch.zeros(self.num_envs, 6, device=self.device)
        torso_ids, _ = self.robot.find_bodies(("torso_link",), preserve_order=True)
        self._torso_body_id = int(torso_ids[0])

        self._gui_enabled: viser.GuiCheckboxHandle | None = None
        self._gui_sliders: list[viser.GuiSliderHandle] = []
        self._gui_get_env_idx: Callable[[], int] | None = None

    @property
    def command(self) -> torch.Tensor:
        return self.hand_pose_b

    @property
    def left_command(self) -> torch.Tensor:
        return self.hand_pose_b[:, :3]

    @property
    def right_command(self) -> torch.Tensor:
        return self.hand_pose_b[:, 3:]

    @property
    def active_frame(self) -> str:
        """Human-readable active frame, for logging/serialization (Stage 1
        item 6) -- never inferred, always read directly from this term."""
        return "torso" if self.torso_relative else "pelvis"

    def target_local(self, hand_index: int) -> torch.Tensor:
        """THE single accessor every hand-tracking consumer (observation,
        reward, deterministic curriculum metric, offline diagnostic)
        should call for 'what is this hand's target, in the active
        frame' -- eliminates the duplicated, independently-gated frame
        logic that used to exist in each consumer separately."""
        start = 3 * hand_index
        src = self.hand_pose_torso if self.torso_relative else self.hand_pose_b
        return src[:, start : start + 3]

    def _sample_positions(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        r = torch.empty(n, device=self.device)

        def _uniform(axis_range: tuple[float, float], out: torch.Tensor) -> None:
            out[:] = r.uniform_(axis_range[0], axis_range[1])

        ws = self.cfg.ranges
        left = torch.zeros(n, 3, device=self.device)
        right = torch.zeros(n, 3, device=self.device)
        _uniform(ws.x, left[:, 0])
        _uniform(ws.x, right[:, 0])
        _uniform(ws.y_range_for_hand("left"), left[:, 1])
        _uniform(ws.y_range_for_hand("right"), right[:, 1])
        _uniform(ws.z, left[:, 2])
        _uniform(ws.z, right[:, 2])

        if self.cfg.mirror_y:
            right[:, 1] = -left[:, 1]

        self.hand_pose_b[env_ids, :3] = left
        self.hand_pose_b[env_ids, 3:] = right

    def _convert_to_torso_frame(self, env_ids: torch.Tensor) -> None:
        """Compute the torso-local equivalent of the just-sampled
        pelvis-relative target, using THIS INSTANT's pelvis and torso
        poses -- reconstructs the identical world-space point at sample
        time (verified directly by a hard gate), not a naive
        reinterpretation of the same numbers under a different label."""
        from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

        pelvis_pos_w = self.robot.data.root_link_pos_w[env_ids]
        pelvis_quat_w = self.robot.data.root_link_quat_w[env_ids]
        torso_pos_w = self.robot.data.body_link_pos_w[env_ids, self._torso_body_id, :]
        torso_quat_w = self.robot.data.body_link_quat_w[env_ids, self._torso_body_id, :]

        for start in (0, 3):
            target_pelvis_local = self.hand_pose_b[env_ids, start : start + 3]
            world_point = pelvis_pos_w + quat_apply(pelvis_quat_w, target_pelvis_local)
            self.hand_pose_torso[env_ids, start : start + 3] = quat_apply_inverse(
                torso_quat_w, world_point - torso_pos_w
            )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._sample_positions(env_ids)
        self._convert_to_torso_frame(env_ids)

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        """2026-07-22 frame-consistency fix (see PLAN_LOG.md): uses
        `target_local`/the active frame, the SAME shared logic the actor
        observation, reward, and deterministic curriculum metric all use
        -- this was previously a THIRD independent, hard-coded
        pelvis-only computation (`Metrics/hand_pose/error_left/right_hand`,
        referenced throughout this project's diagnostics)."""
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        if self.torso_relative:
            left_actual = _site_pos_torso(self._env, LEFT_HAND_SITE)
            right_actual = _site_pos_torso(self._env, RIGHT_HAND_SITE)
        else:
            left_actual = _site_pos_b(self._env, LEFT_HAND_SITE)
            right_actual = _site_pos_b(self._env, RIGHT_HAND_SITE)
        left_target = self.target_local(0)
        right_target = self.target_local(1)
        self.metrics["error_left_hand"] += torch.norm(left_actual - left_target, dim=-1) / max_command_step
        self.metrics["error_right_hand"] += torch.norm(right_actual - right_target, dim=-1) / max_command_step

    def create_gui(
        self,
        name: str,
        server: "viser.ViserServer",
        get_env_idx: Callable[[], int],
        on_change=None,
        request_action=None,
    ) -> None:
        """Interactive left/right hand target sliders (base frame, meters)."""
        del on_change, request_action
        ws = self.cfg.ranges
        sliders: list[viser.GuiSliderHandle] = []

        def _mid(axis_range: tuple[float, float]) -> float:
            return 0.5 * (axis_range[0] + axis_range[1])

        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=False)
            for hand_label in ("Left", "Right"):
                y_range = ws.y_range_for_hand(hand_label.lower())
                with server.gui.add_folder(hand_label):
                    for axis, axis_range in (
                        ("x", ws.x),
                        ("y", y_range),
                        ("z", ws.z),
                    ):
                        sliders.append(
                            server.gui.add_slider(
                                axis,
                                min=axis_range[0],
                                max=axis_range[1],
                                step=0.01,
                                initial_value=_mid(axis_range),
                            )
                        )

        self._gui_enabled = enabled
        self._gui_sliders = sliders
        self._gui_get_env_idx = get_env_idx

    def compute(self, dt: float) -> None:
        super().compute(dt)
        if self._gui_enabled is not None and self._gui_enabled.value:
            assert self._gui_get_env_idx is not None
            idx = self._gui_get_env_idx()
            for i, slider in enumerate(self._gui_sliders):
                self.hand_pose_b[idx, i] = slider.value

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        """Draw target spheres for commanded hand poses."""
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return

        cmds = self.command.detach().cpu().numpy()
        base_pos_ws = self.robot.data.root_link_pos_w.detach().cpu().numpy()
        base_mat_ws = matrix_from_quat(self.robot.data.root_link_quat_w).detach().cpu().numpy()

        for env_i in env_indices:
            for hand_offset in (0, 3):
                target_b = cmds[env_i, hand_offset : hand_offset + 3]
                target_w = base_pos_ws[env_i] + base_mat_ws[env_i] @ target_b
                visualizer.add_sphere(
                    center=target_w,
                    radius=0.03,
                    color=(0.2, 0.8, 1.0, 0.7) if hand_offset == 0 else (1.0, 0.5, 0.2, 0.7),
                    label=None,
                )


@dataclass(kw_only=True)
class BimanualHandPoseCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    ranges: HandWorkspaceRanges = field(default_factory=lambda: HAND_WORKSPACE)
    mirror_y: bool = False
    # Frame-consistency fix (2026-07-22, see PLAN_LOG.md): explicit,
    # inspectable field -- the single source of truth for which frame
    # hand-tracking error is computed in, read by every consumer
    # (BimanualHandPoseCommand.target_local, observations.py's
    # hand_tracking_error_left/right, rewards.py's track_hand_position/
    # track_compliant_hand_position, force_field.py's
    # _observe_hand_tracking) via the command term itself -- never an
    # ambient env var a run could silently forget to set consistently.
    # Off by default (reproduces every pre-existing run's exact prior
    # behavior).
    torso_relative: bool = False

    def build(self, env: ManagerBasedRlEnv) -> BimanualHandPoseCommand:
        return BimanualHandPoseCommand(self, env)
