"""Frozen demonstration policy for BC-augmented residual training.

Loads a pre-force (Stage 1) checkpoint's own, UNGROWN 104-dim actor
network and its own saved observation-normalizer statistics -- never the
student's. At each step, the student's full actor observation is sliced
down to the same 104-dim subset Stage 1 was trained on
(base_ang_vel, projected_gravity, command, phase, joint_pos, joint_vel,
actions, hand_pose_cmd_left, hand_pose_cmd_right -- everything Stage 2
appends comes after these, by construction: `env_cfg_stage2.py` builds
its config by calling `unitree_g1_bimanual_reach_flat_env_cfg()` first
and appending new terms afterward, so concatenation order guarantees the
first 104 dims are exactly Stage 1's own terms). Verified byte-identical
(2026-07-18) against the already-validated grow+zero-pad resume
mechanism used elsewhere in this project -- see PLAN_LOG.md.

The demo action is the deterministic (mean) output -- a stable BC target,
not a stochastically resampled one.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel

DEMO_OBS_DIM = 104


class DemonstrationPolicy(nn.Module):
    """Frozen, pre-force policy used only as a BC target -- never controls
    the environment. Wraps a plain ``MLPModel`` sized for Stage 1's own
    104-dim observation, with its own normalizer, loaded once and frozen."""

    def __init__(self, ckpt_path: str, device: str, hidden_dims=(512, 256, 128), activation: str = "elu") -> None:
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]
        dummy_obs = {"actor": torch.zeros(1, DEMO_OBS_DIM, device=device)}
        self.net = MLPModel(
            dummy_obs,
            {"actor": ["actor"]},
            "actor",
            29,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=True,
            distribution_cfg=None,
        ).to(device)
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        bad_missing = [m for m in missing if not m.startswith("distribution.")]
        bad_unexpected = [m for m in unexpected if not m.startswith("distribution.")]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                f"DemonstrationPolicy checkpoint load mismatch -- do not proceed silently. "
                f"bad_missing={bad_missing} bad_unexpected={bad_unexpected}"
            )
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.ckpt_path = ckpt_path

    @torch.no_grad()
    def action(self, student_actor_obs: torch.Tensor) -> torch.Tensor:
        """``student_actor_obs``: the student's full actor observation
        (112 or 118-dim). Slices to Stage 1's own 104-dim subset, returns
        the demo policy's deterministic 29-dim action."""
        sliced = student_actor_obs[:, :DEMO_OBS_DIM]
        return self.net({"actor": sliced}, stochastic_output=False)


# Stage 1's own 104-dim single-step term order/sizes (module docstring above)
# -- base_ang_vel, projected_gravity, command, phase, joint_pos, joint_vel,
# actions, hand_pose_cmd_left, hand_pose_cmd_right, in that exact
# concatenation order.
_STAGE1_TERM_DIMS = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("command", 3),
    ("phase", 2),
    ("joint_pos", 29),
    ("joint_vel", 29),
    ("actions", 29),
    ("hand_pose_cmd_left", 3),
    ("hand_pose_cmd_right", 3),
)
assert sum(dim for _, dim in _STAGE1_TERM_DIMS) == DEMO_OBS_DIM


def current_step_stage1_slice(actor_obs: torch.Tensor, history_length: int) -> torch.Tensor:
    """Extract the CURRENT (most recent) single-step 104-dim Stage-1 slice
    from a HISTORY-STACKED actor observation (dual-agent H=5,
    DUAL_AGENT_DESIGN.md section 3).

    ``DemonstrationPolicy.action()`` assumes an unstacked (H=1) 104-dim
    prefix -- the plain ``obs[:, :DEMO_OBS_DIM]`` slice it uses internally
    does NOT correctly reconstruct that once history stacking is enabled:
    each of the first 9 terms' own width grows H-fold (mjlab stacks
    term-major, oldest-to-newest per ``CircularBuffer.buffer``'s own
    contract -- confirmed directly from
    ``mjlab/utils/buffers/circular_buffer.py``, not assumed), so the first
    104 raw columns of an H=5 observation mix COMPLETE multi-step blocks
    for the early terms with a meaningless PARTIAL block of ``joint_pos``'s
    own history -- not Stage 1's actual 104-dim layout at all.

    This extracts each of the 9 terms' LAST (most recent) ``dim``-wide
    sub-slice instead, in the same term order/sizes ``DEMO_OBS_DIM``
    already assumes, and concatenates them back into the correct 104-dim
    vector regardless of ``history_length``. At ``history_length<=1`` this
    is exactly the existing ``obs[:, :DEMO_OBS_DIM]`` behavior (verified
    directly, see ``demo_policy_history_slice_hardgate.py``).
    """
    if history_length <= 1:
        return actor_obs[:, :DEMO_OBS_DIM]
    parts = []
    offset = 0
    for _name, dim in _STAGE1_TERM_DIMS:
        block = actor_obs[:, offset : offset + dim * history_length]
        parts.append(block[:, (history_length - 1) * dim : history_length * dim])
        offset += dim * history_length
    return torch.cat(parts, dim=-1)
