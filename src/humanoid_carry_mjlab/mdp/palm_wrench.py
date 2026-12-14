"""Palm wrench plant (docs/EXPERIMENT_LOG.md §8): a force at each palm in any direction, known exactly ("all the
information"), with the joint-torque feedforward that cancels it on the waist + arm chain. CARRY_PALM_WRENCH=1.

Force: per hand, a vector in the robot's HEADING frame (yaw only: x forward, y left, z up), applied at the
`{side}_hand_grasp` site (on `wrist_yaw_link`, so the wrist joints carry it: the body force plus the moment
(p_palm - CoM) x F). Convention: the force ON the hand (a box's weight = -z; a trolley being pushed pushes back on
the hands = -x; a trolley being pulled pulls the hands forward = +x).

Feedforward (every physics substep, with the uncapped gravity compensation): for each joint j of the waist and the
hand's arm, tau_ff_j = bias_j - sum_h axis_j . ((p_h - anchor_j) x F_h)   (= bias - J^T F). Not clipped by default
(CARRY_PALM_WRENCH_FF_CLIP=0): the arm/waist torque the force needs is reported, not limited (scope: "not the arm
force"; bias part clipped at the rating, J^T F part at 4x rating as a numerical guard). The legs get no feedforward: balancing the force is the policy's job.

Training schedule (per env, repeating): rest U(0.3, 1.5) s -> ramp U(0.1, 1.0) s -> hold U(2, 6) s -> ramp down.
CARRY_PALM_RATE="lo,hi" (N/s per hand, e.g. "5,40"): the ramp lasts |F| / rate with rate ~ U(lo, hi), so a heavier
load comes in over proportionally longer (a time-based ramp gives a heavy load a larger impulse); CARRY_PALM_HOLD="lo,hi"
sets the hold (s, e.g. "4,15": carrying, not a brief push).
Each cycle draws a mode: none 10 % | both hands same vector 55 % | one hand 15 % | independent directions 20 %.
Directions are uniform on the sphere; magnitude per hand = rho * F_lim(direction), rho ~ U(0, rho_max), where
F_lim is the whole-body static limit for that direction (analysis/wholebody_force_limits.py, single support =
standing, capped at CARRY_PALM_WRENCH_CAP_N = 100 N) and rho_max is the curriculum. Normalising by the limit keeps every direction equally hard, which is what
uniform-sphere sampling at a fixed magnitude failed to do (EXPERIMENT_LOG §1.1).

CARRY_PALM_V2=1 (second Stage-1 run, EXPERIMENT_LOG §8.6):
  - one rho_max per direction band (down / down-diagonal / horizontal front-back / horizontal sideways / up-diagonal /
    up), each advanced or retreated on its own falls per loaded env-minute (FALCON's feasibility-normalised curriculum,
    applied per direction, since §8.5 showed the global rho_max held back by the hardest directions);
  - the walking gate is per band and along the command: the load may grow only while the walker keeps within
    0.10 m/s of its unloaded along-command speed (§8.3: under a downward load it walked backward and the global gate
    did not see it);
  - carried-mass episodes (CARRY_PALM_MASS_PROB, default 0.2): a real mass at each palm for the whole episode (so the
    load includes m a, not only m g), no palm force; the oracle observation reports its weight.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

_r = os.environ.get("CARRY_PALM_RATE", "")
RATE = tuple(float(x) for x in _r.replace(":", ",").split(",")) if _r else None
TORQUE_MAX = float(os.environ.get("CARRY_PALM_TORQUE_MAX", "0"))   # N m per hand, random axis (0 = off)
# CARRY_MOTOR_LIMIT=1 (EXPERIMENT_LOG §12): the waist + arm motors deliver PD + gravity compensation + load
# feedforward together, clamped at their rating (the feedforward is folded into the PD target; nothing is applied
# outside the actuators). Without it the compensation is an external torque on top of the clamped PD output.
MOTOR_LIMIT = os.environ.get("CARRY_MOTOR_LIMIT", "0") == "1"
# sensing experiments (EXPERIMENT_LOG §12): what the ACTOR sees of the palm load (critic and rewards stay exact).
#   CARRY_FORCE_OBS_NOISE="noise,bias,delay"  white noise std (N), per-episode bias std (N), delay U{0..delay} steps
#   CARRY_FORCE_OBS_ACTOR=0                   no palm force / torque in the actor (pair with CARRY_PALM_WRENCH_FF=0
#                                             so the arms get no load compensation either)
_fn = os.environ.get("CARRY_FORCE_OBS_NOISE", "")
FORCE_NOISE = tuple(float(x) for x in _fn.replace(":", ",").split(",")) if _fn else None
ACTOR_FORCE = os.environ.get("CARRY_FORCE_OBS_ACTOR", "1") == "1"
# CARRY_CHANGE=1 (EXPERIMENT_LOG §13, run W2): the load changes during the hold. Per cycle (after the "none" share):
# sustained 20 | gradual change to a new force 15 | sudden change 10 | left/right redistribution 15 | direction
# rotation 10 | oscillation 10 | motion-dependent drag 10 (relative shares, CARRY_CHANGE_P overrides).
CHANGE = os.environ.get("CARRY_CHANGE", "0") == "1"
# EXPERIMENT_LOG §15. CARRY_LOAD_COVERAGE=1: each cycle's magnitude is a fraction of the direction's capacity (static
# limit table, capped at CARRY_LOAD_CAP N) drawn from bins: 0 (15 %), 0-25 % (15), 25-50 % (25), 50-75 % (25),
# 75-95 % (20), instead of U(0, curriculum level). CARRY_ARM_IK=full|residual: the arms are driven by damped
# least-squares IK to the commanded palm position and orientation (full: policy arm actions ignored; residual: + 0.25 x
# the policy's arm deviation from its default pose); waist and legs stay with the policy.
COVERAGE = os.environ.get("CARRY_LOAD_COVERAGE", "0") == "1"
LOAD_CAP = float(os.environ.get("CARRY_LOAD_CAP", "60"))
ARM_IK = os.environ.get("CARRY_ARM_IK", "")
IK_RATE = float(os.environ.get("CARRY_ARM_IK_RATE", "3.0"))      # rad/s cap on the IK target's motion
IK_LEASH = float(os.environ.get("CARRY_ARM_IK_LEASH", "0.3"))    # rad: target kept within this of the joint
IK_RES = float(os.environ.get("CARRY_ARM_IK_RES", "0.25"))
ARM_ACTION_CLIP = float(os.environ.get("CARRY_ARM_ACTION_CLIP", "1.0"))   # raw-action clip on arm joints (>1 widens)
ARM_RX_CHECK = os.environ.get("CARRY_ARM_REACTION_CHECK", "0") == "1"
IK_DEBUG = bool(int(os.environ.get("CARRY_ARM_IK_DEBUG", "0")))       # residual scale on the policy's arm action
CH_P = tuple(float(x) for x in os.environ.get("CARRY_CHANGE_P", "20:15:10:15:10:10:10").replace(":", ",").split(","))


def actor_view(env, f: torch.Tensor, key: str) -> torch.Tensor:
    """Degrade a (N, 2, 3) heading-frame load signal as the actor would sense it. Buffers advance once per policy
    step; envs starting an episode draw a new bias and delay."""
    if not ACTOR_FORCE:
        return torch.zeros_like(f)
    if FORCE_NOISE is None:
        return f
    sd, bs, dl = FORCE_NOISE[:3]
    if key == "torque":                                             # N·m: scaled separately (default as before)
        sd, bs = sd * TORQUE_NOISE_SCALE, bs * TORQUE_NOISE_SCALE
    fixed = len(FORCE_NOISE) > 3 and FORCE_NOISE[3] > 0           # 4th value 1: delay exactly dl steps (eval)
    D = int(dl) + 1
    st = env.__dict__.setdefault("_fobs", {})
    if key not in st:
        st[key] = {"buf": f.unsqueeze(0).repeat(D, 1, 1, 1), "bias": torch.zeros_like(f), "step": -1,
                   "delay": torch.zeros(f.shape[0], dtype=torch.long, device=f.device)}
    s_ = st[key]
    step = int(getattr(env, "common_step_counter", 0))
    if step != s_["step"]:
        s_["buf"] = torch.roll(s_["buf"], 1, dims=0)
        s_["buf"][0] = f
        s_["step"] = step
    fresh = env.episode_length_buf <= 1
    if bool(fresh.any()):
        n = int(fresh.sum())
        s_["bias"][fresh] = bs * torch.randn(n, *f.shape[1:], device=f.device)
        s_["delay"][fresh] = torch.full((n,), D - 1, device=f.device, dtype=torch.long) if fixed else \
            torch.randint(0, D, (n,), device=f.device)
        s_["buf"][:, fresh] = f[fresh].unsqueeze(0)
    out = s_["buf"][s_["delay"], torch.arange(f.shape[0], device=f.device)]
    return out + s_["bias"] + sd * torch.randn_like(f)
TORQUE_NOISE_SCALE = float(os.environ.get("CARRY_TORQUE_NOISE_SCALE", "1"))
_h = os.environ.get("CARRY_PALM_HOLD", "")
HOLD = tuple(float(x) for x in _h.replace(":", ",").split(",")) if _h else None

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from humanoid_carry_mjlab.mdp.uncapped import UncappedJointPositionAction, UncappedJointPositionActionCfg

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")

V2 = os.environ.get("CARRY_PALM_V2", "0") == "1"
NB = 6                                   # direction bands; index NB = unloaded (none-mode) bucket
BAND_NAMES = ("down", "down_diag", "horiz_fb", "horiz_side", "up_diag", "up")
STATE = {"rho_max": 0.1, "fall_ema": 0.5, "hand_ema": 0.2, "vel_ema": 0.5, "steps_since": 0, "ends": 0,
         "rho_band": [float(os.environ.get("CARRY_PALM_BAND_INIT", "0.4"))] * NB}
_PERSIST = ("rho_max", "fall_ema", "hand_ema", "vel_ema", "rho_band")
_STATE_FILE = os.environ.get("CARRY_PALM_STATE_FILE", "")
if _STATE_FILE and os.path.exists(_STATE_FILE):
    STATE.update({k: v for k, v in json.load(open(_STATE_FILE)).items() if k in _PERSIST})
    STATE["ends"] = 512
_CALLS = {"n": 0}


def _yaw_rot(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) rotation about z by each env's heading."""
    w, x, y, z = quat_wxyz.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    R = torch.zeros(quat_wxyz.shape[0], 3, 3, device=quat_wxyz.device)
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def band_of(u: torch.Tensor) -> torch.Tensor:
    """Direction band of unit vectors u (..., 3), heading frame: 0 down (el < -60), 1 down-diagonal, 2 horizontal
    front/back (|el| < 20, |x| >= |y|), 3 horizontal sideways, 4 up-diagonal, 5 up (el >= 60)."""
    el = torch.rad2deg(torch.asin(u[..., 2].clamp(-1, 1)))
    b = torch.full(el.shape, 4, dtype=torch.long, device=u.device)
    b = torch.where(el < 20, torch.where(u[..., 0].abs() >= u[..., 1].abs(), 2, 3), b)
    b = torch.where(el < -20, 1, b)
    b = torch.where(el < -60, 0, b)
    b = torch.where(el >= 60, 5, b)
    return b


class LimitTable:
    """Direction -> whole-body static limit (N per hand), bilinear on the (azimuth, elevation) grid."""

    def __init__(self, path: str, device):
        z = np.load(path)
        assert np.isfinite(z["limit"]).all(), f"limit table {path} has non-finite entries"
        self.az = torch.tensor(z["az"], dtype=torch.float32, device=device)       # degrees, ascending, [0, 360)
        self.el = torch.tensor(z["el"], dtype=torch.float32, device=device)       # degrees, ascending, [-90, 90]
        cap = float(os.environ.get("CARRY_PALM_WRENCH_CAP_N", "100"))           # static limits for a downward
        self.lim = torch.tensor(z["limit"], dtype=torch.float32, device=device).clamp(0.0, cap)  # load reach 600 N

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        az = torch.rad2deg(torch.atan2(u[..., 1], u[..., 0])) % 360.0
        el = torch.rad2deg(torch.asin(u[..., 2].clamp(-1, 1)))
        daz = float(self.az[1] - self.az[0]); naz = self.az.numel()
        fa = az / daz; i0 = fa.floor().long() % naz; i1 = (i0 + 1) % naz; wa = fa - fa.floor()
        fe = ((el - self.el[0]) / float(self.el[1] - self.el[0])).clamp(0, self.el.numel() - 1 - 1e-4)
        j0 = fe.floor().long(); j1 = j0 + 1; we = fe - fe.floor()
        L = self.lim
        return ((1 - we) * ((1 - wa) * L[j0, i0] + wa * L[j0, i1]) + we * ((1 - wa) * L[j1, i0] + wa * L[j1, i1]))


@dataclass(kw_only=True)
class PalmWrenchActionCfg(UncappedJointPositionActionCfg):
    wrench_ff: bool = True
    ff_clip: bool = False
    schedule: bool = True             # training schedule; False = forces set externally (eval: set_force_h)
    limit_table: str = ""
    p_none: float = 0.10
    p_both: float = 0.55
    p_one: float = 0.15               # remainder: independent directions

    def build(self, env):
        return PalmWrenchAction(self, env)


class PalmWrenchAction(UncappedJointPositionAction):
    def __init__(self, cfg: PalmWrenchActionCfg, env):
        super().__init__(cfg=cfg, env=env)
        import mujoco
        mjm = env.sim.mj_model
        dev = self.device

        def nid(kind, name):
            i = mujoco.mj_name2id(mjm, kind, f"robot/{name}")
            return i if i >= 0 else mujoco.mj_name2id(mjm, kind, name)

        J = mujoco.mjtObj.mjOBJ_JOINT
        self._body = [nid(mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_yaw_link") for s in ("left", "right")]
        self._site = [nid(mujoco.mjtObj.mjOBJ_SITE, f"{s}_hand_grasp") for s in ("left", "right")]
        self._chain_j, self._chain_v = [], []
        for s in ("left", "right"):
            js = [nid(J, f"{w}_joint") for w in WAIST] + [nid(J, f"{s}_{a}_joint") for a in ARM]
            assert min(js) >= 0, js
            self._chain_j.append(torch.tensor(js, device=dev))
            self._chain_v.append(torch.tensor([int(mjm.jnt_dofadr[j]) for j in js], device=dev))
        lim = torch.zeros(mjm.nv, device=dev)
        for a in range(mjm.nu):
            lim[int(mjm.jnt_dofadr[mjm.actuator_trnid[a, 0]])] = float(mjm.actuator_forcerange[a, 1])
        self._lim_v = lim
        self._chain_all = torch.unique(torch.cat(self._chain_v))
        self._ff_mult = float(os.environ.get("CARRY_PALM_WRENCH_FF_MULT", "4"))
        N = self.num_envs
        self.force_h = torch.zeros(N, 2, 3, device=dev)        # current (scheduled) force, heading frame
        self.force_w = torch.zeros(N, 2, 3, device=dev)        # what was written, world frame
        self.target_h = torch.zeros(N, 2, 3, device=dev)       # cycle target (eval: set directly)
        self.torque_h = torch.zeros(N, 2, 3, device=dev)       # palm torque (CARRY_PALM_TORQUE_MAX), heading frame
        self.torque_target_h = torch.zeros(N, 2, 3, device=dev)
        self._torque_ext = False                               # set_torque_h called (eval)
        if CHANGE:
            self.ch_kind = torch.zeros(N, dtype=torch.long, device=dev)
            self.ch_B = torch.zeros(N, 2, 3, device=dev)
            self.ch_amp = torch.zeros(N, 2, 3, device=dev)
            self.ch_ts = torch.full((N,), 0.5, device=dev)
            self.ch_f = torch.ones(N, device=dev)
            self.ch_c = torch.zeros(N, device=dev)
            self.ch_cap = torch.zeros(N, device=dev)
            self._ch_prev = None
        self.ff_override = None                                # eval: (N, 2, 3) heading-frame force for the
        tid = self._target_ids                                 # feedforward only (observation keeps force_h)
        tid = tid if torch.is_tensor(tid) else torch.tensor(tid, device=dev)
        names = list(self.target_names)
        upi = [i for i, nm in enumerate(names) if int(self._entity.indexing.joint_v_adr[tid[i]]) in set(self._upper_dofs.tolist())]
        self._ml_tid = tid[upi]                                 # entity joint ids of the upper-body motors
        self._ml_v = self._entity.indexing.joint_v_adr[self._ml_tid]
        kp, kd, lm = [], [], []
        for i in upi:
            a = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{names[i]}")
            a = a if a >= 0 else mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, names[i])
            kp.append(float(mjm.actuator_gainprm[a, 0]))
            kd.append(-float(mjm.actuator_biasprm[a, 2]))
            lm.append(float(mjm.actuator_forcerange[a, 1]))
        self._ml_kp = torch.tensor(kp, device=dev)
        self._ml_kd = torch.tensor(kd, device=dev)
        self._ml_L = torch.tensor(lm, device=dev)
        self.motor_sat = torch.zeros(N, device=dev)              # fraction of upper motors at their limit (info)
        if ARM_IK:
            self._ik_tid, self._ik_j = [], []
            for h, sd in enumerate(("left", "right")):
                ids = [names.index(f"{sd}_{a}_joint") for a in ARM]
                self._ik_tid.append(tid[ids])
                self._ik_aidx = getattr(self, "_ik_aidx", []) + [torch.tensor(ids, device=dev)]
                self._ik_j.append(self._chain_j[h][len(WAIST):])
            self._default_q = self._entity.data.default_joint_pos
            lim = self._entity.data.soft_joint_pos_limits                                 # (N, nj, 2)
            self._ik_lim = [lim[:, t] for t in self._ik_tid]
            self._ik_q = [torch.full((N, len(ARM)), float("nan"), device=dev) for _ in range(2)]
            self._ik_pol = [self._default_q[:, t].clone() for t in self._ik_tid]           # policy arm targets
            self._ik_step = IK_RATE * float(env.physics_dt if hasattr(env, "physics_dt") else env.cfg.sim.mujoco.timestep)
        from humanoid_carry_mjlab.mdp import mech_load as _ML
        self.mech = _ML.MechLoads(N, dev) if _ML.MECH else None  # CARRY_MECH: state-dependent mechanical loads
        self.timer = torch.zeros(N, device=dev)
        self.t_rest = torch.zeros(N, device=dev); self.t_ramp = torch.ones(N, device=dev); self.t_hold = torch.zeros(N, device=dev)
        self.ff_util = torch.zeros(N, device=dev)              # max |tau_ff| / effort over the chain (info)
        self.table = LimitTable(cfg.limit_table, dev) if cfg.limit_table else None
        self._sub_dt = float(env.sim.mj_model.opt.timestep)
        self.band = torch.full((N,), -1, dtype=torch.long, device=dev)     # band of this cycle's load (-1 none)
        self.prev_band = torch.full((N,), -1, dtype=torch.long, device=dev)
        if not hasattr(env, "_palm_mass_kg"):
            env._palm_mass_kg = torch.zeros(N, 2, device=dev)              # carried mass per hand (V2 episodes)
        self.acc = {k: torch.zeros(NB + 1, device=dev) for k in ("loaded_s", "def_sum", "def_n", "falls")}
        env._palm_wrench = self

    # ---------------------------------------------------------------- schedule
    def _sample(self, ids: torch.Tensor):
        n = ids.numel()
        if n == 0:
            return
        dev = self.device

        def sphere(k):
            v = torch.randn(k, 3, device=dev)
            return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        u_l, u_r = sphere(n), sphere(n)
        r = torch.rand(n, device=dev)
        c = self.cfg
        both = (r >= c.p_none) & (r < c.p_none + c.p_both)
        one = (r >= c.p_none + c.p_both) & (r < c.p_none + c.p_both + c.p_one)
        none = r < c.p_none
        u_r = torch.where(both.unsqueeze(-1), u_l, u_r)
        lim_l = self.table(u_l) if self.table is not None else torch.full((n,), 40.0, device=dev)
        lim_r = self.table(u_r) if self.table is not None else torch.full((n,), 40.0, device=dev)
        rho = torch.rand(n, device=dev) * STATE["rho_max"]
        if V2:
            rb = torch.tensor(STATE["rho_band"], device=dev)
            b_l, b_r = band_of(u_l), band_of(u_r)
            m_l = torch.rand(n, device=dev) * rb[b_l] * lim_l
            m_r = torch.where(both, m_l * lim_r / lim_l.clamp(min=1e-6), torch.rand(n, device=dev) * rb[b_r] * lim_r)
        else:
            m_l, m_r = rho * lim_l, rho * lim_r
        if COVERAGE:
            bins = torch.tensor([[0.0, 0.0], [0.0, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 0.95]], device=dev)
            bi = torch.multinomial(torch.tensor([0.15, 0.15, 0.25, 0.25, 0.20], device=dev), n, replacement=True)
            fr = bins[bi, 0] + (bins[bi, 1] - bins[bi, 0]) * torch.rand(n, device=dev)
            m_l, m_r = fr * lim_l.clamp(max=LOAD_CAP), fr * lim_r.clamp(max=LOAD_CAP)
        m_r = torch.where(both, m_l.minimum(m_r), m_r); m_l = torch.where(both, m_r, m_l)
        left_only = one & (torch.rand(n, device=dev) < 0.5)
        right_only = one & ~left_only
        m_l = torch.where(none | right_only, torch.zeros_like(m_l), m_l)
        m_r = torch.where(none | left_only, torch.zeros_like(m_r), m_r)
        self.target_h[ids, 0] = u_l * m_l.unsqueeze(-1)
        self.target_h[ids, 1] = u_r * m_r.unsqueeze(-1)
        if TORQUE_MAX > 0:                               # a twist at the palm (e.g. an off-centre load on an open
            a_l, a_r = sphere(n), sphere(n)              # hand), on whenever that hand is loaded
            a_r = torch.where(both.unsqueeze(-1), a_l, a_r)
            t_l = torch.rand(n, device=dev) * TORQUE_MAX * (m_l > 0)
            t_r = torch.where(both, t_l, torch.rand(n, device=dev) * TORQUE_MAX) * (m_r > 0)
            self.torque_target_h[ids, 0] = a_l * t_l.unsqueeze(-1)
            self.torque_target_h[ids, 1] = a_r * t_r.unsqueeze(-1)
        bl, br = band_of(u_l), band_of(u_r)
        b = torch.where(m_l >= m_r, bl, br)
        self.prev_band[ids] = self.band[ids]
        self.band[ids] = torch.where((m_l + m_r) > 0, b, torch.full_like(b, -1))
        self.t_rest[ids] = 0.3 + 1.2 * torch.rand(n, device=dev)
        self.t_ramp[ids] = 0.1 + 0.9 * torch.rand(n, device=dev)
        self.t_hold[ids] = 2.0 + 4.0 * torch.rand(n, device=dev)
        if RATE is not None:                             # rate-limited onset: |F| / rate, rate ~ U(lo, hi) N/s
            mag = torch.maximum(m_l.abs(), m_r.abs())
            rate = RATE[0] + (RATE[1] - RATE[0]) * torch.rand(n, device=dev)
            self.t_ramp[ids] = (mag / rate).clamp(0.2, 15.0)
        if HOLD is not None:
            self.t_hold[ids] = HOLD[0] + (HOLD[1] - HOLD[0]) * torch.rand(n, device=dev)
        if CHANGE:                                       # how this cycle's load evolves during its hold
            A = self.target_h[ids]
            k = 1 + torch.multinomial(torch.tensor(CH_P, device=dev), n, replacement=True)
            mag = A.norm(dim=-1).amax(-1)

            def rot(v, max_deg):
                ax = sphere(n)
                th = torch.deg2rad(torch.rand(n, device=dev) * max_deg).view(n, 1, 1)
                ax = ax.unsqueeze(1)
                return (v * torch.cos(th) + torch.cross(ax.expand_as(v), v, dim=-1) * torch.sin(th)
                        + ax * (ax * v).sum(-1, keepdim=True) * (1 - torch.cos(th)))
            B = rot(A, 90.0) * (1.5 * torch.rand(n, 1, 1, device=dev))         # gradual / sudden: a new force
            tot = A.sum(1, keepdim=True)                                        # redistribution: same total
            sh = 0.15 + 0.7 * torch.rand(n, 1, 1, device=dev)
            A_asym = tot.expand(n, 2, 3) * 0.5
            B_asym = torch.cat([tot * sh, tot * (1 - sh)], 1)
            ang = 45.0 + 135.0 * torch.rand(n, device=dev)                      # direction rotation, same size
            ax = sphere(n).unsqueeze(1)
            th = torch.deg2rad(ang).view(n, 1, 1)
            B_dir = (A * torch.cos(th) + torch.cross(ax.expand_as(A), A, dim=-1) * torch.sin(th)
                     + ax * (ax * A).sum(-1, keepdim=True) * (1 - torch.cos(th)))
            self.target_h[ids] = torch.where((k == 4).view(n, 1, 1), A_asym, A)
            self.ch_B[ids] = torch.where((k == 4).view(n, 1, 1), B_asym, torch.where((k == 5).view(n, 1, 1), B_dir, B))
            self.ch_amp[ids] = A * (0.2 + 0.4 * torch.rand(n, 1, 1, device=dev))
            self.ch_f[ids] = 0.3 + 1.7 * torch.rand(n, device=dev)
            self.ch_ts[ids] = 0.2 + 0.6 * torch.rand(n, device=dev)
            self.ch_c[ids] = mag / 0.4                                          # drag: |F| = budget at 0.4 m/s
            self.ch_cap[ids] = mag
            self.ch_kind[ids] = k
        if self.mech is not None:                        # CARRY_MECH: a mechanism instead of the prescribed force
            rbv = torch.tensor(STATE["rho_band"], device=dev) if V2 else torch.full((NB,), float(STATE["rho_max"]), device=dev)
            down = torch.tensor([[0.0, 0.0, -1.0]], device=dev).expand(n, 3)
            fwd = torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(n, 3)
            l_dn = self.table(down) if self.table is not None else torch.full((n,), 40.0, device=dev)
            l_fb = self.table(fwd) if self.table is not None else torch.full((n,), 40.0, device=dev)
            f_dn = torch.rand(n, device=dev) * rbv[0] * l_dn
            f_fb = torch.rand(n, device=dev) * rbv[2] * l_fb
            f_any = torch.maximum(m_l, m_r)
            kind = self.mech.sample(ids, f_dn, f_fb, f_any)
            mk = (kind > 0)
            self.target_h[ids] = torch.where(mk.view(-1, 1, 1), torch.zeros_like(self.target_h[ids]), self.target_h[ids])
            self.torque_target_h[ids] = torch.where(mk.view(-1, 1, 1), torch.zeros_like(self.torque_target_h[ids]),
                                                    self.torque_target_h[ids])
            bud = torch.where((kind == 1) | (kind == 4), f_dn, torch.where(kind == 3, f_fb, f_any))
            bnd = torch.where((kind == 1) | (kind == 4), torch.zeros_like(kind), torch.where(kind == 3, torch.full_like(kind, 2), self.band[ids]))
            self.band[ids] = torch.where(mk & (bud > 0), bnd, self.band[ids])
            if RATE is not None:
                rate = RATE[0] + (RATE[1] - RATE[0]) * torch.rand(n, device=dev)
                self.t_ramp[ids] = torch.where(mk, (bud / rate).clamp(0.2, 15.0), self.t_ramp[ids])
        self.timer[ids] = 0.0

    def _profile(self) -> torch.Tensor:
        t = self.timer - self.t_rest
        up = (t / self.t_ramp).clamp(0, 1)
        down = ((self.t_ramp + self.t_hold + self.t_ramp - t) / self.t_ramp).clamp(0, 1)
        return torch.minimum(up, down) * (t > 0)

    def set_torque_h(self, t_h: torch.Tensor):
        """Eval hook: per-env palm torque (N, 2, 3) in the heading frame."""
        self.torque_h[:] = t_h
        self._torque_ext = True

    def set_force_h(self, f_h: torch.Tensor):
        """Eval hook: per-env force (N, 2, 3) in the heading frame, applied as is (schedule must be off)."""
        self.force_h[:] = f_h

    # ---------------------------------------------------------------- physics
    def apply_actions(self) -> None:
        super().apply_actions()                         # PD targets + gravity compensation (qfrc_applied = bias)
        sim = self._env.sim
        dat = sim.data
        if self.cfg.schedule:
            self.timer += self._sub_dt
            end = self.timer >= self.t_rest + 2 * self.t_ramp + self.t_hold
            if end.any():
                self._sample(end.nonzero(as_tuple=False).flatten())
            if CHANGE:                                   # load shape during the cycle (ramp phases scale it)
                th_ = (self.timer - self.t_rest - self.t_ramp).clamp(min=0.0)
                fr = (th_ / self.t_hold.clamp(min=1e-3)).clamp(0, 1).view(-1, 1, 1)
                k = self.ch_kind.view(-1, 1, 1)
                A, B = self.target_h, self.ch_B
                sw = ((th_ - self.ch_ts * self.t_hold) / 0.3).clamp(0, 1).view(-1, 1, 1)   # 0.3 s switch
                Gd = A / A.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                mid = A + (B - A) * fr
                G = torch.where(k == 2, mid, A)
                G = torch.where(k == 3, A + (B - A) * (th_ > self.ch_ts * self.t_hold).float().view(-1, 1, 1), G)
                G = torch.where(k == 4, A + (B - A) * sw, G)
                G = torch.where(k == 5, mid / mid.norm(dim=-1, keepdim=True).clamp(min=1e-6) * A.norm(dim=-1, keepdim=True), G)
                G = torch.where(k == 6, A + self.ch_amp * torch.sin(2 * math.pi * self.ch_f * th_).view(-1, 1, 1), G)
                G = torch.where(k == 7, torch.zeros_like(A), G)
                del Gd
                self.force_h = G * self._profile().view(-1, 1, 1)
            else:
                self.force_h = self.target_h * self._profile().view(-1, 1, 1)
            self.torque_h = self.torque_target_h * self._profile().view(-1, 1, 1)
            if V2:                                       # carried-mass episodes: the mass is the load, no force
                self.force_h = torch.where((self._env._palm_mass_kg.sum(-1) > 0).view(-1, 1, 1),
                                           torch.zeros_like(self.force_h), self.force_h)
        quat = self._entity.data.root_link_quat_w
        R = _yaw_rot(quat)
        self.force_w = torch.einsum("nij,nhj->nhi", R, self.force_h)
        tq_w = torch.einsum("nij,nhj->nhi", R, self.torque_h) if TORQUE_MAX > 0 or self._torque_ext else None
        if CHANGE and self.cfg.schedule:                 # motion-dependent drag: F = -c v_palm, bounded
            hp = dat.site_xpos[:, self._site]
            vh = torch.zeros_like(hp) if self._ch_prev is None else (hp - self._ch_prev) / self._sub_dt
            self._ch_prev = hp.clone()
            Fd = -self.ch_c.view(-1, 1, 1) * vh * self._profile().view(-1, 1, 1)
            Fd = Fd * (self.ch_cap.view(-1, 1, 1) / Fd.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
            drag = (self.ch_kind == 7).view(-1, 1, 1)
            self.force_w = torch.where(drag, torch.nan_to_num(Fd), self.force_w)
            self.force_h = torch.where(drag, torch.einsum("nji,nhj->nhi", R, self.force_w), self.force_h)
        if self.mech is not None and self.cfg.schedule:  # mechanism cycles: the force follows the robot's motion
            active = (self.mech.kind > 0) & (self.timer > self.t_rest)
            if V2:
                active = active & (self._env._palm_mass_kg.sum(-1) <= 0)
            cmd = self._env.command_manager.get_command("twist")
            vcw = torch.zeros(self.num_envs, 3, device=self.device)
            vcw[:, :2] = torch.einsum("nij,nj->ni", R[:, :2, :2], cmd[:, :2])
            Fm = self.mech.step(dat.site_xpos[:, self._site], R, vcw, self._profile(), self._sub_dt, active)
            act3 = active.view(-1, 1, 1)
            self.force_w = torch.where(act3, Fm, self.force_w)
            self.force_h = torch.where(act3, torch.einsum("nji,nhj->nhi", R, Fm), self.force_h)
        xf = dat.xfrc_applied
        tot = torch.zeros(self.num_envs, self._lim_v.numel(), device=self.device)
        comp = None
        if RATE is not None and V2:                      # carried mass fades in at the episode's rate (N/s/hand)
            kg = self._env._palm_mass_kg
            t_ep = self._env.episode_length_buf.float() * self._env.step_dt
            rate = getattr(self._env, "_palm_mass_rate", None)
            rate = rate if rate is not None else torch.full_like(t_ep, 0.5 * (RATE[0] + RATE[1]))
            frac = (rate * t_ep / (kg.amax(-1) * 9.81).clamp(min=1e-3)).clamp(0, 1)
            self._env._palm_mass_frac = frac
            comp = (1.0 - frac).unsqueeze(-1) * kg * 9.81                   # support still holding it up (N)
        for h in range(2):
            b, s = self._body[h], self._site[h]
            F = self.force_w[:, h]
            if comp is not None:                         # part of the load, so the J^T F feedforward includes it
                F = F.clone()
                F[:, 2] += comp[:, h]
            p = dat.site_xpos[:, s]
            xf[:, b, 0:3] = F
            xf[:, b, 3:6] = torch.cross(p - dat.xipos[:, b], F, dim=-1)
            if tq_w is not None:
                xf[:, b, 3:6] += tq_w[:, h]
            if self.cfg.wrench_ff:
                jj, vv = self._chain_j[h], self._chain_v[h]
                ax, an = dat.xaxis[:, jj], dat.xanchor[:, jj]                     # (N, 10, 3)
                Fj = F if self.ff_override is None else torch.einsum("nij,nj->ni", R, self.ff_override[:, h])
                jtf = (ax * torch.cross(p.unsqueeze(1) - an, Fj.unsqueeze(1).expand_as(an), dim=-1)).sum(-1)
                if tq_w is not None:                                               # + J_rot^T tau
                    jtf = jtf + (ax * tq_w[:, h].unsqueeze(1)).sum(-1)
                tot[:, vv] += jtf                                                  # J^T F on the chain
        if self.cfg.wrench_ff:
            v = self._chain_all
            L = self._lim_v[v]
            # gravity/bias part clipped at the rating exactly as in the uncapped walker (the unclipped velocity
            # terms of a falling, spinning robot made the explicit feedforward blow up); the -J^T F part is allowed
            # up to ff_mult x rating (an 80 N palm force needs ~1.3x), i.e. the arm/waist rating does not limit
            bias = torch.maximum(torch.minimum(dat.qfrc_bias[:, v], L), -L)
            jtf = torch.maximum(torch.minimum(tot[:, v], self._ff_mult * L), -self._ff_mult * L)
            tau = bias - jtf
            self.ff_util = ((dat.qfrc_bias[:, v] - tot[:, v]).abs() / L).amax(-1)   # what the force needs (info)
            if self.cfg.ff_clip:
                tau = torch.maximum(torch.minimum(tau, L), -L)
            dat.qfrc_applied[:, v] = torch.nan_to_num(tau)
        if ARM_IK:                                       # analytical palm-pose tracking on the arms
            self._arm_ik(dat, R)
        if MOTOR_LIMIT:                                  # fold compensation into the motors, clamp the total
            v = self._ml_v
            ed = self._entity.data
            q, qd = ed.joint_pos[:, self._ml_tid], ed.joint_vel[:, self._ml_tid]
            tgt = ed.joint_pos_target[:, self._ml_tid]
            ff = torch.nan_to_num(dat.qfrc_applied[:, v])
            tau = self._ml_kp * (tgt - q) - self._ml_kd * qd + ff
            taus = torch.maximum(torch.minimum(tau, self._ml_L), -self._ml_L)
            self.motor_sat = (tau.abs() > self._ml_L).float().mean(-1)
            new_tgt = q + (taus + self._ml_kd * qd) / self._ml_kp
            self._entity.set_joint_position_target(torch.nan_to_num(new_tgt), joint_ids=self._ml_tid)
            dat.qfrc_applied[:, v] = 0.0

    def _arm_ik(self, dat, R):
        """One damped least-squares step per substep toward the commanded palm pose; written as PD targets."""
        from mjlab.utils.lab_api.math import quat_apply
        env = self._env
        ed = self._entity.data
        cmd = env.command_manager.get_term("hand_pose")
        if cmd.torso_relative:                                                           # the command's live frame
            rp = ed.body_link_pos_w[:, cmd._torso_body_id]
            rq = ed.body_link_quat_w[:, cmd._torso_body_id]
        else:
            rq, rp = ed.root_link_quat_w, ed.root_link_pos_w
        st = getattr(env, "_hand_orient", None)
        N = self.num_envs
        for h in range(2):
            pt = rp + quat_apply(rq, cmd.target_local(h))
            p = dat.site_xpos[:, self._site[h]]
            ep = pt - p
            q = dat.xquat[:, self._body[h]]
            nl = torch.tensor([[0.0, -1.0 if h == 0 else 1.0, 0.0]], device=self.device).expand(N, 3)
            fl = torch.tensor([[1.0, 0.0, 0.0]], device=self.device).expand(N, 3)
            nc, fc = quat_apply(q, nl), quat_apply(q, fl)
            if st is not None:
                nt = torch.einsum("nij,nj->ni", R, st["n"][:, h])
                ft = torch.einsum("nij,nj->ni", R, st["f"][:, h])
                eo = 0.5 * (torch.cross(nc, nt, dim=-1) + torch.cross(fc, ft, dim=-1))
            else:
                eo = torch.zeros_like(ep)
            jj = self._ik_j[h]
            ax, an = dat.xaxis[:, jj], dat.xanchor[:, jj]                                  # (N, 7, 3)
            Jp = torch.cross(ax, (p.unsqueeze(1) - an), dim=-1)                            # (N, 7, 3)
            J = torch.cat([Jp, ax], -1).transpose(1, 2)                                     # (N, 6, 7)
            e = torch.cat([ep, 0.5 * eo], -1).unsqueeze(-1)
            JJt = J @ J.transpose(1, 2) + (0.05 ** 2) * torch.eye(6, device=self.device)
            dq = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e)).squeeze(-1)
            ids = self._ik_tid[h]
            q_now = ed.joint_pos[:, ids]
            qi = self._ik_q[h]
            fresh = (env.episode_length_buf == 0) | ~torch.isfinite(qi).all(-1)          # (re)start at the current pose
            qi = torch.where(fresh.unsqueeze(-1), q_now, qi)
            # persistent IK target: moves toward the DLS solution at <= IK_RATE rad/s, stays within IK_LEASH of q
            qi = qi + (q_now + dq - qi).clamp(-self._ik_step, self._ik_step)
            qi = torch.minimum(torch.maximum(qi, q_now - IK_LEASH), q_now + IK_LEASH)
            lo, hi = self._ik_lim[h][..., 0], self._ik_lim[h][..., 1]
            qi = torch.minimum(torch.maximum(qi, lo), hi)
            self._ik_q[h] = qi
            tgt = qi
            if ARM_IK == "residual":                                                    # learned offset on top
                tgt = tgt + IK_RES * (self._ik_pol[h] - self._default_q[:, ids])
            self._entity.set_joint_position_target(torch.nan_to_num(tgt), joint_ids=ids)
            if IK_DEBUG:
                self._ik_dbg = getattr(self, "_ik_dbg", 0) + (h == 1)
                if h == 1 and self._ik_dbg % 20 == 0 and self._ik_dbg <= 800:
                    print(f"[ikdbg] sub {self._ik_dbg} t={float(env.episode_length_buf[0]) * float(env.step_dt):.2f} "
                          f"ep={float(ep[0].norm()):.3f} eo={float(eo[0].norm()):.3f} dq={float(dq[0].abs().max()):.3f} "
                          f"qi-q={float((qi[0] - q_now[0]).abs().max()):.3f} q={[round(float(x), 2) for x in q_now[0]]} "
                          f"tgt={[round(float(x), 2) for x in tgt[0]]} pol={[round(float(x), 2) for x in self._ik_pol[h][0]]} "
                          f"pelz={float(ed.root_link_pos_w[0, 2]):.2f}", flush=True)
                    if self._ik_dbg <= 60:
                        from mjlab.utils.lab_api.math import quat_apply_inverse
                        pr = quat_apply_inverse(ed.root_link_quat_w, p - ed.root_link_pos_w)
                        print(f"[ikdbg2] torso_rel={cmd.torso_relative} tl={cmd.target_local(h)[0].tolist()} "
                              f"hp_b={cmd.hand_pose_b[0, 3:].tolist()} p_pelvis={pr[0].tolist()} "
                              f"pt_w={pt[0].tolist()} p_w={p[0].tolist()} rp={rp[0].tolist()} "
                              f"site_pos_w={ed.site_pos_w[0].tolist() if hasattr(ed, 'site_pos_w') else None}", flush=True)

    def bucket(self) -> torch.Tensor:
        """Per env, which curriculum bucket the current moment belongs to: band of the load being applied (or of
        the carried mass: 0), the previous cycle's band during the rest that follows it, NB for none-mode cycles."""
        mass = self._env._palm_mass_kg.sum(-1) > 0
        prof = self._profile()
        cur = torch.where(prof > 0, self.band, self.prev_band)
        out = torch.where(cur >= 0, cur, torch.full_like(cur, NB))
        return torch.where(mass, torch.zeros_like(out), out)

    def process_actions(self, actions: torch.Tensor):
        if ARM_ACTION_CLIP > 1.0:                        # legs/waist keep +-1; arms get +-ARM_ACTION_CLIP
            if not hasattr(self, "_arm_mask"):
                self._arm_mask = torch.tensor([any(k in n for k in ("shoulder", "elbow", "wrist"))
                                               for n in self.target_names], device=actions.device)
            lim = torch.where(self._arm_mask, ARM_ACTION_CLIP, 1.0)
            actions = torch.maximum(torch.minimum(actions, lim), -lim)
        super().process_actions(actions)
        if ARM_RX_CHECK:                                 # predicted vs realized arm reaction (decision time)
            from humanoid_carry_mjlab.mdp import arm_reaction
            arm_reaction.check(self._env)
        if ARM_IK:                                       # the policy's own arm targets (residual mode)
            pa = self._processed_actions
            self._ik_pol = [pa[:, a] for a in self._ik_aidx]
        if not (V2 and self.cfg.schedule):
            return
        env = self._env
        mass = env._palm_mass_kg.sum(-1) > 0
        prof = self._profile()
        loaded = mass | ((prof > 0.5) & (self.band >= 0))
        unloaded = ~mass & (self.band < 0)
        b = torch.where(mass, torch.zeros_like(self.band), self.band.clamp(min=0))
        b = torch.where(unloaded, torch.full_like(b, NB), b)
        sel = loaded | unloaded
        dt = float(env.step_dt)
        self.acc["loaded_s"].index_add_(0, b[sel], torch.full((int(sel.sum()),), dt, device=self.device))
        cmd = env.command_manager.get_command("twist")[:, :2]
        cn = cmd.norm(dim=-1)
        v = self._entity.data.root_link_lin_vel_b[:, :2]
        deficit = cn - (v * cmd).sum(-1) / cn.clamp(min=1e-6)          # m/s short of the command along it
        mv = sel & (cn > 0.15) & (env.episode_length_buf > 50)
        self.acc["def_sum"].index_add_(0, b[mv], deficit[mv])
        self.acc["def_n"].index_add_(0, b[mv], torch.ones(int(mv.sum()), device=self.device))

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if self.cfg.schedule:
            self._sample(env_ids)
            self.prev_band[env_ids] = -1
            self.force_h[env_ids] = 0.0


# ------------------------------------------------------------------------------------------------- observations
def palm_force_obs(env, actor: bool = False) -> torch.Tensor:
    """Oracle: both hands' current force in the heading frame, (N, 6), in units of 50 N (scale set in cfg).
    actor=True: as the actor senses it (actor_view: noise / bias / delay, or nothing)."""
    pw = getattr(env, "_palm_wrench", None)
    if pw is None:
        return torch.zeros(env.num_envs, 6, device=env.device)
    f = pw.force_h
    kg = getattr(env, "_palm_mass_kg", None)
    if kg is not None:                                   # a carried mass's weight (V2 episodes), heading frame
        f = f.clone()
        fr = getattr(env, "_palm_mass_frac", None)       # CARRY_PALM_RATE: the part that has come in so far
        f[..., 2] -= 9.81 * kg * (fr.unsqueeze(-1) if fr is not None else 1.0)
    g = getattr(env, "_force_obs_gain", None)        # eval hook (eval/tasks_sim.py): 0 = force-blind
    if g is not None:
        f = f * g
    if actor:
        f = actor_view(env, f, "force")
        env._actor_force_h = f                          # the balance features use the same sensed force
    return f.reshape(env.num_envs, 6)


def palm_torque_obs(env, actor: bool = False) -> torch.Tensor:
    """Oracle: both hands' current palm torque in the heading frame, (N, 6), N m (scale set in cfg)."""
    pw = getattr(env, "_palm_wrench", None)
    if pw is None:
        return torch.zeros(env.num_envs, 6, device=env.device)
    f = pw.torque_h
    g = getattr(env, "_force_obs_gain", None)
    if g is not None:
        f = f * g
    if actor:
        f = actor_view(env, f, "torque")
    return f.reshape(env.num_envs, 6)


# ------------------------------------------------------------------------------------------------- carried mass
_MASS_CACHE: dict = {}


@requires_model_fields("body_mass", "body_ipos", recompute=RecomputeLevel.set_const)
def palm_mass_episode(env, env_ids, prob: float = float(os.environ.get("CARRY_PALM_MASS_PROB", "0.2"))):
    """V2: per episode, with probability `prob`, a real mass at each palm (same on both hands, a box), up to
    rho_band[down] x the downward static limit / g; otherwise no mass. Mass sits at the grasp site."""
    import mujoco
    sim = env.sim
    if "bodies" not in _MASS_CACHE:
        mjm = sim.mj_model
        out = []
        for side in ("left", "right"):
            b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"robot/{side}_wrist_yaw_link")
            s = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, f"robot/{side}_hand_grasp")
            out.append((b, float(mjm.body_mass[b]), torch.tensor(mjm.body_ipos[b], device=env.device, dtype=torch.float32),
                        torch.tensor(mjm.site_pos[s], device=env.device, dtype=torch.float32)))
        _MASS_CACHE["bodies"] = out
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if not hasattr(env, "_palm_mass_kg"):
        env._palm_mass_kg = torch.zeros(env.num_envs, 2, device=env.device)
    pw = getattr(env, "_palm_wrench", None)
    down = torch.tensor([[0.0, 0.0, -1.0]], device=env.device)
    lim = float(pw.table(down)[0]) if (pw is not None and pw.table is not None) else 40.0
    kg = torch.rand(n, device=env.device) * STATE["rho_band"][0] * lim / 9.81
    kg = torch.where(torch.rand(n, device=env.device) < prob, kg, torch.zeros_like(kg))
    for h, (b, m0, ip0, sp) in enumerate(_MASS_CACHE["bodies"]):
        sim.model.body_mass[env_ids, b] = m0 + kg
        sim.model.body_ipos[env_ids, b] = (m0 * ip0 + kg.unsqueeze(-1) * sp) / (m0 + kg).unsqueeze(-1)
        env._palm_mass_kg[env_ids, h] = kg
    if RATE is not None:                                 # this episode's fade-in rate (N/s per hand)
        if not hasattr(env, "_palm_mass_rate"):
            env._palm_mass_rate = torch.full((env.num_envs,), 0.5 * (RATE[0] + RATE[1]), device=env.device)
        env._palm_mass_rate[env_ids] = RATE[0] + (RATE[1] - RATE[0]) * torch.rand(n, device=env.device)


# ------------------------------------------------------------------------------------------------- reward
def palm_steady(env, std: float = 0.10) -> torch.Tensor:
    """exp(-|v|^2 / std^2) of the palms' velocity in the pelvis frame (both hands, mean): the hands should hold
    their place relative to the body with little oscillation while the body walks and the force changes."""
    from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE
    from humanoid_carry_mjlab.mdp.observations import _site_pos_b
    robot = env.scene["robot"]
    p = torch.stack([_site_pos_b(env, LEFT_HAND_SITE), _site_pos_b(env, RIGHT_HAND_SITE)], dim=1)
    prev = getattr(env, "_palm_prev_b", None)
    env._palm_prev_b = p.clone()
    if prev is None or prev.shape != p.shape:
        return torch.ones(env.num_envs, device=env.device)
    v = (p - prev) / env.step_dt
    fresh = env.episode_length_buf <= 1
    r = torch.exp(-(v.norm(dim=-1) ** 2).mean(-1) / std ** 2)
    return torch.where(fresh, torch.ones_like(r), r)


# ------------------------------------------------------------------------------------------------- curriculum
def palm_wrench_curriculum_v2(env, env_ids, step: float = 0.05, rho_cap: float = 1.2,
                              advance_rate: float = float(os.environ.get("CARRY_PALM_ADV_FALLS_PER_MIN", "0.4")),
                              retreat_rate: float = float(os.environ.get("CARRY_PALM_RET_FALLS_PER_MIN", "1.0")),
                              advance_speed_gap: float = float(os.environ.get("CARRY_PALM_ADV_SPEED_GAP", "0.10")),
                              advance_hand_err_m: float = 0.04,
                              window_steps: int = int(os.environ.get("CARRY_PALM_WINDOW_STEPS", "3600")),
                              min_loaded_min: float = float(os.environ.get("CARRY_PALM_MIN_LOADED_MIN", "10")),
                              alpha: float = 0.05, hand_command: str = "hand_pose"):
    """Per direction band b: falls per loaded env-minute r_b, and the along-command speed deficit under that load
    minus the unloaded deficit, g_b, measured over windows of `window_steps`. At the end of a window: r_b >
    retreat_rate -> rho_b - step; r_b < advance_rate, g_b < advance_speed_gap and the hand error EMA < 4 cm -> rho_b
    + step. Falls are attributed to the band whose load was on (or just released) when the robot fell."""
    from humanoid_carry_mjlab.constants import LEFT_HAND_SITE, RIGHT_HAND_SITE
    from humanoid_carry_mjlab.mdp.observations import hand_tracking_error_left, hand_tracking_error_right
    pw = getattr(env, "_palm_wrench", None)
    if pw is None:
        return {}
    tm = env.termination_manager
    if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0 and getattr(env, "common_step_counter", 0) > 0:
        try:
            fell = tm.get_term("fell_over")[env_ids].bool()
            STATE["fall_ema"] = (1 - alpha) * STATE["fall_ema"] + alpha * float(fell.float().mean())
            if fell.any():
                bk = pw.bucket()[env_ids[fell]]
                pw.acc["falls"].index_add_(0, bk, torch.ones(bk.numel(), device=bk.device))
        except (KeyError, ValueError):
            pass
    el = torch.linalg.norm(hand_tracking_error_left(env, LEFT_HAND_SITE, hand_command), dim=-1)
    er = torch.linalg.norm(hand_tracking_error_right(env, RIGHT_HAND_SITE, hand_command), dim=-1)
    STATE["hand_ema"] = (1 - alpha) * STATE["hand_ema"] + alpha * float(torch.maximum(el, er).mean())
    stepc = int(getattr(env, "common_step_counter", 0))
    last = STATE.setdefault("last_step", stepc)
    STATE["steps_since"] += max(0, stepc - last)
    STATE["last_step"] = stepc
    A = {k: v.detach().cpu().numpy() for k, v in pw.acc.items()}
    mins = A["loaded_s"] / 60.0
    rate = A["falls"] / np.maximum(mins, 1e-6)
    deficit = A["def_sum"] / np.maximum(A["def_n"], 1.0)
    gap = deficit - deficit[NB]
    if STATE["steps_since"] >= window_steps:
        rb = list(STATE["rho_band"])
        for b in range(NB):
            if mins[b] < min_loaded_min:
                continue
            if rate[b] > retreat_rate:
                rb[b] = max(0.05, rb[b] - step)
            elif rate[b] < advance_rate and gap[b] < advance_speed_gap and STATE["hand_ema"] < advance_hand_err_m:
                rb[b] = min(rho_cap, rb[b] + step)
        STATE["rho_band"] = rb
        STATE["last_window"] = {"rate": rate.tolist(), "gap": gap.tolist(), "mins": mins.tolist()}
        STATE["steps_since"] = 0
        for v in pw.acc.values():
            v.zero_()
    _CALLS["n"] += 1
    if _STATE_FILE and _CALLS["n"] % 200 == 0:
        json.dump({k: STATE[k] for k in _PERSIST + ("last_window",) if k in STATE}, open(_STATE_FILE, "w"))
    out = {"fall_ema": STATE["fall_ema"], "hand_err_ema_m": STATE["hand_ema"],
           "force_mag_mean": float(pw.force_h.norm(dim=-1).mean()), "ff_util_mean": float(pw.ff_util.mean()),
           "mass_kg_mean": float(env._palm_mass_kg.mean())}
    lw = STATE.get("last_window")
    for b, name in enumerate(BAND_NAMES):
        out[f"rho_{name}"] = STATE["rho_band"][b]
        if lw:
            out[f"falls_per_min_{name}"] = lw["rate"][b]
            out[f"speed_gap_{name}"] = lw["gap"][b]
    if lw:
        out["unloaded_speed_deficit"] = float(deficit[NB])
    return out


def palm_wrench_curriculum(env, env_ids, step: float = 0.05, rho_cap: float = 1.2, advance_fall: float = 0.10,
                           retreat_fall: float = 0.25, advance_hand_err_m: float = 0.04,
                           advance_vel_err: float = float(os.environ.get("CARRY_PALM_ADV_VEL_ERR", "0.40")), dwell_steps: int = 7200, alpha: float = 0.05,
                           hand_command: str = "hand_pose"):
    """rho_max (fraction of the static limit) advances when falls, hand error AND walking-velocity error are low:
    the force may not grow while the robot gives up walking (the failure of the uncapped run, §6.2)."""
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
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("twist")[:, :2]
    verr = (robot.data.root_link_lin_vel_b[:, :2] - cmd).norm(dim=-1)
    STATE["vel_ema"] = (1 - alpha) * STATE["vel_ema"] + alpha * float(verr.mean())
    stepc = int(getattr(env, "common_step_counter", 0))
    last = STATE.setdefault("last_step", stepc)
    STATE["steps_since"] += max(0, stepc - last)
    STATE["last_step"] = stepc
    if STATE["steps_since"] >= dwell_steps and STATE["ends"] >= 512:
        if STATE["fall_ema"] > retreat_fall:
            STATE["rho_max"] = max(0.05, STATE["rho_max"] - step); STATE["steps_since"] = 0
        elif (STATE["fall_ema"] < advance_fall and STATE["hand_ema"] < advance_hand_err_m
              and STATE["vel_ema"] < advance_vel_err):
            STATE["rho_max"] = min(rho_cap, STATE["rho_max"] + step); STATE["steps_since"] = 0
    _CALLS["n"] += 1
    if _STATE_FILE and _CALLS["n"] % 200 == 0:
        json.dump({k: STATE[k] for k in ("rho_max", "fall_ema", "hand_ema", "vel_ema")}, open(_STATE_FILE, "w"))
    pw = getattr(env, "_palm_wrench", None)
    out = {"rho_max": STATE["rho_max"], "fall_ema": STATE["fall_ema"], "hand_err_ema_m": STATE["hand_ema"],
           "vel_err_ema": STATE["vel_ema"]}
    if pw is not None:
        out["force_mag_mean"] = float(pw.force_h.norm(dim=-1).mean())
        out["ff_util_mean"] = float(pw.ff_util.mean())
    return out
