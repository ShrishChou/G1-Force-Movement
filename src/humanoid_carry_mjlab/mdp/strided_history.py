"""Strided observation history (2026-07-26, Architecture B actor).

WHY
---
Probe C (``logs/deploy/probe_C.json``) measured how long an arm joint takes
to settle after a step command: mean 30.8 control steps (0.62 s), worst
joint 125.75 steps (2.52 s), fastest 7.4 steps. ZERO of the 14 arm joints
settle inside the 5-step (100 ms) uniform history the lean contract ships,
so the actor sees roughly 8% of a shoulder step response and cannot read
the transient the force inference depends on. A uniform 32-step history
would cover it but re-inflates the actor past 3000 dims -- exactly the
bloat the lean contract just removed.

Strided history keeps the SAME slot count as a short uniform history while
spanning the whole measured transient, by sampling it logarithmically:

    offsets (control steps into the past) = [0, 1, 2, 4, 8, 16, 32]
    7 slots, span 0.64 s at 50 Hz control.

SLOT ORDER (stable, part of the actor contract)
-----------------------------------------------
NEWEST FIRST. The flattened per-term vector is

    [ x(t) | x(t-1) | x(t-2) | x(t-4) | x(t-8) | x(t-16) | x(t-32) ]

i.e. slot index 0 is the current step. This is the REVERSE of mjlab's own
``CircularBuffer.buffer`` layout (chronological, oldest first) -- a
deliberate choice for readability of the strided offsets, and free to make
because the lean contract already changed the actor layout, so no
checkpoint transfer depends on the old ordering.

RESET / WARMUP SEMANTICS (matched to mjlab, not invented)
---------------------------------------------------------
mjlab's ``CircularBuffer`` zeroes a row on ``reset(batch_ids)`` and sets
its push count to 0; the NEXT append BACKFILLS every slot of that row with
the first post-reset frame (see the module docstring of
``mjlab/utils/buffers/circular_buffer.py``). We reuse that exact buffer, so
the behaviour is identical rather than merely similar:

  * no pre-reset sample can appear in any post-reset slot -- the row is
    zeroed at reset and every slot is overwritten by the first post-reset
    frame before the observation is next read;
  * during the first 32 steps after a reset, the deep slots hold a REPEAT
    of the oldest available post-reset frame (never zeros, never stale
    pre-reset data);
  * resets are per-env (``batch_ids``), because envs terminate at
    different times.

The manager drives this for us: ``ObservationManager.reset`` calls
``term_cfg.func.reset(env_ids=...)`` for every term whose func exposes a
``reset`` attribute, and ``ManagerBasedRlEnv._reset_idx`` calls that before
the post-reset observation is computed.

WHY A TERM WRAPPER RATHER THAN A MANAGER PATCH
----------------------------------------------
Strided selection is NOT expressible through mjlab's observation cfg: a
term's history is a ``CircularBuffer`` of depth ``history_length`` and
``flatten_history_dim`` flattens ALL of it (observation_manager.py:352-360)
-- there is no gather/stride hook anywhere in that path. The two workable
options were (a) keep the manager's buffer at depth 33 and patch the
flatten step, or (b) a self-contained term wrapper with its own buffer.
(b) is chosen: (a) would require subclassing ``ObservationManager`` (the
flatten is inline in ``compute_group``) AND re-writing the manager's
private ``_group_obs_term_dim`` / ``_group_obs_dim`` after construction, at
every one of the many env-construction sites (train + 8 eval scripts + the
deployability gate). (b) is declared entirely in the env cfg, so every
construction site picks it up automatically, dims are derived by the
manager's own probe call, and the NaN policy / concatenation path are
untouched.

NOISE
-----
mjlab applies a term's noise AFTER ``func`` returns. If the wrapper simply
returned the stack, noise would be re-drawn on every slot on every step,
so a given past frame would jitter as it aged -- today each frame's noise
realization is frozen when it enters the history. To preserve that, the
wrapper applies the noise ITSELF, once, immediately before the frame is
pushed. The noise cfg is parked in ``ObservationTermCfg.noise`` inside a
``DeferredNoise`` holder: it is neither a ``NoiseCfg`` nor a
``NoiseModelCfg``, so the manager's two isinstance branches skip it (it
never double-applies), while the manager's own ``enable_corruption`` gate
(``observation_manager.py:436`` sets ``term_cfg.noise = None``) still works
unchanged -- which is how the wrapper knows, at call time, whether
corruption is on.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.noise.noise_cfg import NoiseCfg

__all__ = ["STRIDED_OFFSETS", "DeferredNoise", "StridedHistory", "make_strided_history"]

# Newest first. See the SLOT ORDER note above.
STRIDED_OFFSETS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)


@dataclass
class DeferredNoise:
    """Holder that parks a noise cfg on a term so the ObservationManager's
    ``enable_corruption`` gate still applies to it, while the manager's own
    noise application skips it (it is not a NoiseCfg/NoiseModelCfg). The
    StridedHistory term applies the wrapped noise per FRAME instead."""

    noise: NoiseCfg


class StridedHistory(ManagerTermBase):
    """Observation term that wraps another term function and returns a
    strided stack of its recent values, newest first.

    Configured through ``params``:
      ``base_func``: the wrapped term function (a plain function; class-based
        terms are rejected -- none of the wrapped terms are classes, and
        supporting them would need a second instantiation pass).
      ``offsets``:  strided lags in control steps, ascending, starting at 0.
      every other key is forwarded to ``base_func`` unchanged (so
      SceneEntityCfg params are still resolved by the manager, which walks
      ``params`` before instantiating this class).
    """

    def __init__(self, cfg: ObservationTermCfg, env) -> None:
        super().__init__(env)
        self._cfg = cfg
        params: dict[str, Any] = dict(cfg.params)
        self._base_func = params.pop("base_func")
        self._offsets: tuple[int, ...] = tuple(params.pop("offsets", STRIDED_OFFSETS))
        self._base_params = params
        if self._offsets[0] != 0 or list(self._offsets) != sorted(set(self._offsets)):
            raise ValueError(f"offsets must be strictly ascending and start at 0, got {self._offsets}")
        self._buffer = CircularBuffer(
            max_len=self._offsets[-1] + 1,
            batch_size=env.num_envs,
            device=env.device,
        )
        # Push exactly once per control step. The manager may call a term
        # several times within one step (a cache-invalidating reset, a direct
        # probe such as the deployability gate's raw_terms()), and every extra
        # push would corrupt the lag alignment. ``common_step_counter`` is
        # incremented once per ``ManagerBasedRlEnv.step`` BEFORE the
        # ``compute(update_history=True)`` that closes the step, and
        # ``ManagerBasedRlEnv.reset`` does not bump it -- hence the explicit
        # post-reset flag as the second trigger.
        self._last_push_step: int | None = None
        self._pending_reset = True

    @property
    def offsets(self) -> tuple[int, ...]:
        return self._offsets

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        # Same batch_ids convention the ObservationManager uses for its own
        # history buffers (observation_manager.py:247): a slice means "all".
        self._buffer.reset(batch_ids=None if isinstance(env_ids, slice) else env_ids)
        self._pending_reset = True

    def __call__(self, env, **kwargs) -> torch.Tensor:
        del kwargs  # Params were captured (already resolved) at construction.
        obs = self._base_func(env, **self._base_params).clone()
        noise = self._cfg.noise
        if isinstance(noise, DeferredNoise):
            obs = noise.noise.apply(obs)

        step = int(env.common_step_counter)
        if self._pending_reset or self._last_push_step != step or not self._buffer.is_initialized:
            self._buffer.append(obs)
            self._last_push_step = step
            self._pending_reset = False

        # Slot 0 is the freshly computed frame rather than buffer[0]: they are
        # equal on a pushing call, and on a non-pushing call (direct probe) the
        # fresh value is what a probe must see, so leak/positive-control tests
        # stay sharp.
        return torch.cat([obs] + [self._buffer[lag] for lag in self._offsets[1:]], dim=-1)


def make_strided_history(term: ObservationTermCfg, offsets: tuple[int, ...] = STRIDED_OFFSETS) -> None:
    """Rewrite ``term`` IN PLACE into its strided-history form.

    The caller must have already deep-copied the term if it is shared with
    another observation group (the base velocity cfg builds its critic dict
    as ``{**actor_terms}``, i.e. the SAME cfg objects).
    """
    if isinstance(term.func, StridedHistory) or term.func is StridedHistory:
        raise ValueError("term is already strided")
    if inspect.isclass(term.func):
        raise ValueError(f"class-based term funcs are not supported by StridedHistory: {term.func}")
    if term.scale is not None or term.clip is not None:
        # The manager applies scale/clip to whatever func returns, i.e. to the
        # whole stack; a per-dim scale tuple would not even broadcast. None of
        # the nine strided Architecture B terms has either, so this is a guard
        # against a future term being wrapped silently incorrectly.
        raise NotImplementedError(f"strided history does not support scale/clip on term func {term.func}")
    if term.delay_max_lag > 0:
        raise NotImplementedError("strided history does not support the manager's delay buffer")
    term.params = {**term.params, "base_func": term.func, "offsets": offsets}
    term.func = StridedHistory
    if term.noise is not None:
        term.noise = DeferredNoise(term.noise)  # type: ignore[assignment]
    # The wrapper owns the history; the manager must not add one on top.
    term.history_length = 0
    term.flatten_history_dim = True
