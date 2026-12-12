"""Uncapped carry plant (docs/EXPERIMENT_LOG.md §5): gravity-compensated upper body, physical palm payloads with
a carrying-performance curriculum, and per-episode action delay. Enabled by CARRY_UNCAPPED=1 (env_cfg_stage2).

- UncappedJointPositionAction: position targets as before (wider wrist range is set in the cfg), plus
  * feedforward joint torque = the simulator's bias forces (gravity + Coriolis, incl. any attached payload) on the
    waist and arm joints, refreshed every physics substep and clipped to the motors' effort limits — the setpoint
    is no longer spent holding the arms (and the known load) up; on hardware this is the feedforward-torque term
    of the low-level command;
  * per-episode action delay: with probability `delay_prob` an episode applies the previous step's action
    (20 ms at 50 Hz) — latency DR.
- palm_payload (reset event): rigid point mass at each palm site, total mass ~ U(0, m_max) with probability
  1 - `empty_prob` (else 0), split f / (1 - f) with f ~ U(split_lo, split_hi); m_max comes from the curriculum.
- payload_curriculum: advances m_max by `step_kg` when the fall-rate EMA (falls / episode ends) is below
  `advance_fall` AND the both-hands tracking-error EMA is below `advance_hand_err_m`, retreats on falls above
  `retreat_fall`; at most once per `dwell_steps` env steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

UPPER_PATTERNS = ("waist_", "shoulder", "elbow", "wrist")

# shared curriculum state (one process = one env); persisted to CARRY_PAYLOAD_STATE_FILE so a resumed segment
# continues the curriculum instead of restarting it
import json as _json
import os as _os

STATE = {"m_max": 0.5, "fall_ema": 0.5, "hand_ema": 0.2, "steps_since": 0, "ends": 0}
_STATE_FILE = _os.environ.get("CARRY_PAYLOAD_STATE_FILE", "")
if _STATE_FILE and _os.path.exists(_STATE_FILE):
    STATE.update({k: v for k, v in _json.load(open(_STATE_FILE)).items() if k in ("m_max", "fall_ema", "hand_ema")})
    STATE["ends"] = 512
_CALLS = {"n": 0}


@dataclass(kw_only=True)
class UncappedJointPositionActionCfg(JointPositionActionCfg):
    gravity_comp: bool = True
    delay_prob: float = 0.5

    def build(self, env):
        return UncappedJointPositionAction(self, env)


class UncappedJointPositionAction(JointPositionAction):
    def __init__(self, cfg: UncappedJointPositionActionCfg, env):
        super().__init__(cfg=cfg, env=env)
        names = list(self.target_names)
        up = [i for i, n in enumerate(names) if any(p in n for p in UPPER_PATTERNS)]
        tid = self._target_ids[up] if torch.is_tensor(self._target_ids) else torch.tensor(self._target_ids, device=self.device)[up]
        self._upper_dofs = self._entity.indexing.joint_v_adr[tid]
        mjm = env.sim.mj_model
        lims = []
        for n in [names[i] for i in up]:
            import mujoco
            a = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{n}")
            a = a if a >= 0 else mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            lims.append(float(mjm.actuator_forcerange[a, 1]))
        self._upper_lim = torch.tensor(lims, device=self.device)
        self._prev = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._delayed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        a = torch.where(self._delayed.unsqueeze(-1), self._prev, actions)
        self._prev = actions.clone()
        super().process_actions(a)

    def apply_actions(self) -> None:
        super().apply_actions()
        if self.cfg.gravity_comp:
            sim = self._env.sim
            tau = sim.data.qfrc_bias[:, self._upper_dofs]
            sim.data.qfrc_applied[:, self._upper_dofs] = torch.maximum(torch.minimum(tau, self._upper_lim), -self._upper_lim)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = 0.0
        n = self._delayed[env_ids].numel()
        self._delayed[env_ids] = torch.rand(n, device=self.device) < self.cfg.delay_prob


_PAYLOAD_CACHE: dict = {}


@requires_model_fields("body_mass", "body_ipos", recompute=RecomputeLevel.set_const)
def palm_payload(env, env_ids, empty_prob: float = 0.2, split_lo: float = 0.4, split_hi: float = 0.6):
    import mujoco
    sim = env.sim
    if "bodies" not in _PAYLOAD_CACHE:
        mjm = sim.mj_model
        out = []
        for side in ("left", "right"):
            b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"robot/{side}_wrist_yaw_link")
            s = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, f"robot/{side}_hand_grasp")
            out.append((b, float(mjm.body_mass[b]), torch.tensor(mjm.body_ipos[b], device=env.device, dtype=torch.float32),
                        torch.tensor(mjm.site_pos[s], device=env.device, dtype=torch.float32)))
        _PAYLOAD_CACHE["bodies"] = out
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    total = torch.rand(n, device=env.device) * STATE["m_max"]
    total = torch.where(torch.rand(n, device=env.device) < empty_prob, torch.zeros_like(total), total)
    f = split_lo + (split_hi - split_lo) * torch.rand(n, device=env.device)
    for (b, m0, ip0, sp), share in zip(_PAYLOAD_CACHE["bodies"], (f, 1.0 - f)):
        kg = total * share
        sim.model.body_mass[env_ids, b] = m0 + kg
        sim.model.body_ipos[env_ids, b] = (m0 * ip0 + kg.unsqueeze(-1) * sp) / (m0 + kg).unsqueeze(-1)
    if not hasattr(env, "_payload_kg"):
        env._payload_kg = torch.zeros(env.num_envs, device=env.device)
    env._payload_kg[env_ids] = total


def payload_curriculum(env, env_ids, step_kg: float = 0.25, max_kg: float = 6.0, advance_fall: float = 0.10,
                       retreat_fall: float = 0.25, advance_hand_err_m: float = 0.05, dwell_steps: int = 7200,
                       alpha: float = 0.05, hand_command: str = "hand_pose"):
    """Called at every reset batch (before the payload event). Updates EMAs and m_max; returns logged state."""
    from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE
    from humanoid_carry_mjlab.mdp.observations import hand_tracking_error_left, hand_tracking_error_right
    tm = env.termination_manager
    if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0 and getattr(env, "common_step_counter", 0) > 0:
        try:
            fell = tm.get_term("fell_over")[env_ids].float()
            STATE["fall_ema"] = (1 - alpha) * STATE["fall_ema"] + alpha * float(fell.mean())
            STATE["ends"] += int(env_ids.numel())
        except (KeyError, ValueError):
            pass
    el = torch.linalg.norm(hand_tracking_error_left(env, LEFT_HAND_SITE, hand_command), dim=-1)
    er = torch.linalg.norm(hand_tracking_error_right(env, RIGHT_HAND_SITE, hand_command), dim=-1)
    STATE["hand_ema"] = (1 - alpha) * STATE["hand_ema"] + alpha * float(torch.maximum(el, er).mean())
    step = int(getattr(env, "common_step_counter", 0))
    last = STATE.setdefault("last_step", step)
    STATE["steps_since"] += max(0, step - last)
    STATE["last_step"] = step
    if STATE["steps_since"] >= dwell_steps and STATE["ends"] >= 512:
        if STATE["fall_ema"] > retreat_fall:
            STATE["m_max"] = max(0.0, STATE["m_max"] - step_kg); STATE["steps_since"] = 0
        elif STATE["fall_ema"] < advance_fall and STATE["hand_ema"] < advance_hand_err_m:
            STATE["m_max"] = min(max_kg, STATE["m_max"] + step_kg); STATE["steps_since"] = 0
    _CALLS["n"] += 1
    if _STATE_FILE and _CALLS["n"] % 200 == 0:
        _json.dump({k: STATE[k] for k in ("m_max", "fall_ema", "hand_ema")}, open(_STATE_FILE, "w"))
    return {"m_max_kg": STATE["m_max"], "fall_ema": STATE["fall_ema"], "hand_err_ema_m": STATE["hand_ema"]}
