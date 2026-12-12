"""Randomized mechanical loads at the palms (CARRY_MECH=1, EXPERIMENT_LOG §11).

Still force fields at the hands (no objects in the training scene), but the force now depends on what the robot
does: F_{t+1} = f(x_t, xdot_t, a_t, theta). Each load cycle of the palm wrench (mdp/palm_wrench.py) draws one
mechanism per env; its state is integrated here at the physics rate (semi-implicit Euler) from the palm sites'
positions and velocities, and the resulting force ON each hand replaces the prescribed force (observation,
xfrc and the -J^T F feedforward all use it).

  const   the prescribed force field (unchanged)                                     reference
  box     virtual rigid object: point mass m held by both hands through stiff        inertia, bimanual coupling,
          spring-dampers (K = 3000 N/m) at fixed offsets that turn with the heading  internal squeeze
  anchor  each hand on a spring K to a point moving with the commanded velocity     elastic / partner loads
          (+ a random static offset): F = -K (x - x0) - B (v - v0)
  cart    virtual cart: a ground-plane point mass m_c with rolling (Coulomb mu m g)  inertia + friction + damping,
          and viscous (b) resistance, pulled / pushed through horizontal springs    rolling / sliding resistance
          to both hands
  pend    a bob hanging L below the hands' midpoint on a stiff rod (k_r), lightly   oscillating hidden state
          damped; the rod force is shared by both hands                             (bucket, sloshing)

Load fade-in: the cycle profile p (0 -> 1, rate-limited by CARRY_PALM_RATE) scales gravity on the virtual masses,
the cart's friction and the anchor stiffness, so the load comes on gradually; the inertia is there from the start.
Size: from the same per-direction budget as the prescribed forces (band level x static limit), so the curriculum
still controls the static load: box / pend mass = 2 F_down / g; cart mu m g = 2 F_fb; anchor K d = F.
Probabilities: CARRY_MECH_P = "const,box,anchor,cart,pend" (default 0.3,0.25,0.15,0.15,0.15).
"""
from __future__ import annotations

import math
import os

import torch

MECH = os.environ.get("CARRY_MECH", "0") == "1"
TYPES = ("const", "box", "anchor", "cart", "pend")
P = tuple(float(x) for x in os.environ.get("CARRY_MECH_P", "0.3,0.25,0.15,0.15,0.15").split(","))
G = 9.81
F_CAP = float(os.environ.get("CARRY_MECH_FCAP", "250"))     # N per hand, safety clamp
# corrected version (EXPERIMENT_LOG §13, run M1): CARRY_MECH_BUDGET=1 caps each cycle's force at 1.5 x its curriculum
# budget (5-150 N per hand) so the mechanisms are no harder than the prescribed forces; softer couplings and lighter
# carts (CARRY_MECH_K, CARRY_MECH_CART_MAX). Defaults reproduce runs C / C1.
BUDGET = os.environ.get("CARRY_MECH_BUDGET", "0") == "1"
K_C = float(os.environ.get("CARRY_MECH_K", "3000"))
CART_MAX = float(os.environ.get("CARRY_MECH_CART_MAX", "60"))


class MechLoads:
    def __init__(self, N: int, dev):
        self.N, self.dev = N, dev
        z3 = lambda: torch.zeros(N, 3, device=dev)              # noqa: E731
        self.kind = torch.zeros(N, dtype=torch.long, device=dev)
        self.init = torch.zeros(N, dtype=torch.bool, device=dev)
        self.m = torch.ones(N, device=dev)                       # virtual mass (box, cart, pend)
        self.K = torch.full((N,), 3000.0, device=dev)            # coupling stiffness
        self.B = torch.zeros(N, device=dev)
        self.mu = torch.zeros(N, device=dev)                     # cart rolling coefficient
        self.b = torch.zeros(N, device=dev)                      # cart viscous (N s/m)
        self.L = torch.full((N,), 0.4, device=dev)               # pendulum length
        self.p, self.v = z3(), z3()                              # virtual body state (world)
        self.r = torch.zeros(N, 2, 3, device=dev)                # attach offsets (heading frame)
        self.a0 = torch.zeros(N, 2, 3, device=dev)               # anchor points (world) / static offsets
        self.prev_h = None                                        # previous palm positions (finite-difference v)
        self.cap = torch.full((N,), F_CAP, device=dev)

    # ------------------------------------------------------------------ sampling (one per load cycle)
    def sample(self, ids: torch.Tensor, f_down: torch.Tensor, f_fb: torch.Tensor, f_any: torch.Tensor,
               kind: torch.Tensor | None = None):
        """f_down / f_fb / f_any: this cycle's per-hand force budget (N) for down, forward-back and a random
        direction, from the curriculum. Returns the kind drawn per env."""
        n = ids.numel()
        dev = self.dev
        k = torch.multinomial(torch.tensor(P, device=dev), n, replacement=True) if kind is None else kind
        self.kind[ids] = k
        self.init[ids] = True
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)        # noqa: E731
        m_w = (2.0 * f_down / G).clamp(min=0.5)                              # weight budget -> mass (both hands)
        mc = u(5.0, CART_MAX)
        m = torch.where(k == 3, mc, m_w)
        self.m[ids] = m
        self.K[ids] = torch.where(k == 2, u(50.0, 600.0), torch.full((n,), K_C, device=dev))
        self.B[ids] = 2.0 * 0.7 * torch.sqrt(self.K[ids] * m.clamp(min=0.5) / 2.0)
        self.B[ids] = torch.where(k == 2, u(5.0, 40.0), self.B[ids])
        self.mu[ids] = (2.0 * f_fb / (mc * G)).clamp(0.005, 0.3)
        self.b[ids] = u(0.0, 30.0)
        self.L[ids] = u(0.3, 0.6)
        d = u(0.02, 0.10)                                                     # anchor: static offset so K d = F
        self.K[ids] = torch.where(k == 2, (f_any / d).clamp(20.0, 3000.0), self.K[ids])
        self._anchor_d = getattr(self, "_anchor_d", torch.zeros(self.N, device=dev))
        self._anchor_d[ids] = d
        if BUDGET:
            bud = torch.where((k == 1) | (k == 4), f_down, torch.where(k == 3, f_fb, f_any))
            self.cap[ids] = (1.5 * bud).clamp(5.0, 150.0)
        return k

    # ------------------------------------------------------------------ physics (every substep)
    def step(self, h: torch.Tensor, R: torch.Tensor, v_cmd_w: torch.Tensor, p: torch.Tensor, dt: float,
             active: torch.Tensor) -> torch.Tensor:
        """h: palm positions (N, 2, 3) world; R: heading rotation (N, 3, 3); v_cmd_w: commanded velocity (N, 3)
        world; p: load profile (N,) in [0, 1]; active: (N,) envs in a mechanism cycle. Returns force ON each hand
        (N, 2, 3) world (zero where inactive)."""
        dev, N = self.dev, self.N
        vh = torch.zeros_like(h) if self.prev_h is None else (h - self.prev_h) / dt
        self.prev_h = h.clone()
        mid = h.mean(1)
        # (re)initialize the cycles that just started, from the current palms
        if bool(self.init.any()):
            ii = self.init
            rel = h - mid.unsqueeze(1)
            self.r[ii] = torch.einsum("nji,nhj->nhi", R[ii], rel[ii])          # world -> heading frame
            p0 = mid.clone()
            pend0 = mid - torch.stack([torch.zeros(N, device=dev), torch.zeros(N, device=dev), self.L], -1)
            pend0 = pend0 + 0.05 * torch.randn(N, 3, device=dev) * torch.tensor([1.0, 1.0, 0.0], device=dev)
            cart0 = mid.clone()
            cart0[:, 2] = 0.0
            init_p = torch.where((self.kind == 4).unsqueeze(-1), pend0, torch.where((self.kind == 3).unsqueeze(-1), cart0, p0))
            self.p[ii] = init_p[ii]
            self.v[ii] = vh.mean(1)[ii]
            u = torch.randn(N, 3, device=dev)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            off = u * self._anchor_d.unsqueeze(-1)                               # pulls the hands along +off
            self.a0[ii] = (h + off.unsqueeze(1))[ii]
            self.init[ii] = False
        F = torch.zeros(N, 2, 3, device=dev)
        gz = torch.tensor([0.0, 0.0, -G], device=dev)
        k = self.kind
        att = self.p.unsqueeze(1) + torch.einsum("nij,nhj->nhi", R, self.r)     # attach points of box / cart
        # box: hands <-> point mass
        Fb = self.K.view(N, 1, 1) * (att - h) + self.B.view(N, 1, 1) * (self.v.unsqueeze(1) - vh)
        # cart: horizontal coupling only (the handle carries no weight)
        attc = att.clone()
        attc[..., 2] = h[..., 2]
        Fc = self.K.view(N, 1, 1) * (attc - h) + self.B.view(N, 1, 1) * (self.v.unsqueeze(1) - vh)
        Fc[..., 2] = 0.0
        # anchor: spring to a point moving with the commanded velocity
        self.a0 = self.a0 + v_cmd_w.unsqueeze(1) * dt
        Fa = (self.K * p).view(N, 1, 1) * (self.a0 - h) + self.B.view(N, 1, 1) * (v_cmd_w.unsqueeze(1) - vh)
        # pendulum: rod from the hands' midpoint to the bob
        dvec = self.p - mid
        dist = dvec.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        ur = dvec / dist
        vrel = self.v - vh.mean(1)
        k_r = 5000.0
        Frod = -(k_r * (dist - self.L.unsqueeze(-1)) + 60.0 * (vrel * ur).sum(-1, keepdim=True)) * ur - 0.05 * vrel
        Fp = -0.5 * Frod.unsqueeze(1).expand(N, 2, 3)                          # rod force on the pivot, per hand
        sel = lambda i: (k == i).view(N, 1, 1)                                  # noqa: E731
        F = torch.where(sel(1), Fb, F)
        F = torch.where(sel(2), Fa, F)
        F = torch.where(sel(3), Fc, F)
        F = torch.where(sel(4), Fp, F)
        F = F * active.view(N, 1, 1)
        nrm = F.norm(dim=-1, keepdim=True)
        cap = self.cap.view(N, 1, 1)
        F = F * (cap / torch.maximum(nrm, cap))
        # integrate the virtual bodies (box, cart, pend); the reaction of the hand forces acts on them
        acc = torch.zeros(N, 3, device=dev)
        mm = self.m.clamp(min=0.5).unsqueeze(-1)
        acc_box = (-Fb.sum(1) + mm * gz * p.unsqueeze(-1)) / mm
        vxy = self.v.clone()
        vxy[:, 2] = 0.0
        sp = vxy.norm(dim=-1, keepdim=True)
        fric = -(self.mu * self.m * G * p).unsqueeze(-1) * vxy / (sp + 0.05) - self.b.unsqueeze(-1) * vxy
        acc_cart = (-Fc.sum(1) + fric) / mm
        acc_cart[:, 2] = 0.0
        acc_pend = (Frod + mm * gz * p.unsqueeze(-1)) / mm
        acc = torch.where((k == 1).unsqueeze(-1), acc_box, acc)
        acc = torch.where((k == 3).unsqueeze(-1), acc_cart, acc)
        acc = torch.where((k == 4).unsqueeze(-1), acc_pend, acc)
        acc = torch.nan_to_num(acc).clamp(-200.0, 200.0) * active.unsqueeze(-1)
        self.v = self.v + acc * dt
        self.p = self.p + self.v * dt
        # inactive envs follow the hands so a new cycle starts clean
        self.p = torch.where(active.unsqueeze(-1), self.p, mid)
        self.v = torch.where(active.unsqueeze(-1), self.v, vh.mean(1))
        return torch.nan_to_num(F)
