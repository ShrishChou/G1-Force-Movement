"""Oracle hand-force observations for the H4 / H5 upper-bound finetunes (docs/EXPERIMENT_LOG.md).

H4 ("true"):     the instantaneous applied hand force, exactly what the critic already gets
                 (`left/right_hand_external_force_b`), now also given to the actor.
H5 ("expected"): the load the object *will* impose, known in advance from its specification:
                 the force field's per-cycle target x curriculum scale, capped like the applied
                 force, but WITHOUT the ramp/hold/zero schedule. It is constant over a force
                 cycle and does not react to anything the robot does.
Both are in the force field's local convention (carry: world, push: yaw frame) -- the same
convention as the critic's ground-truth terms.
"""
from __future__ import annotations

import torch


def _expected(env, command_name: str, hand: int) -> torch.Tensor:
    term = env.command_manager.get_term(command_name)
    f = term.target_force_b[:, hand, :] * float(term._curriculum_scale())
    mag = torch.norm(f, dim=-1, keepdim=True).clamp(min=1e-6)
    f = f * (mag.clamp(max=term.cfg.max_force_n) / mag)
    return torch.where(term._use_spring.unsqueeze(-1), torch.zeros_like(f), f)


def left_hand_expected_force(env, command_name: str = "hand_disturbance") -> torch.Tensor:
    return _expected(env, command_name, 0)


def right_hand_expected_force(env, command_name: str = "hand_disturbance") -> torch.Tensor:
    return _expected(env, command_name, 1)
