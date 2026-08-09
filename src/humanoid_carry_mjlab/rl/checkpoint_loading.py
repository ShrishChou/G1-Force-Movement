"""Utilities for fine-tuning when the observation vector grows."""

from __future__ import annotations

import torch

_OBS_NORMALIZER_KEYS = frozenset(
    {
        "obs_normalizer._mean",
        "obs_normalizer._var",
        "obs_normalizer._std",
    }
)


def merge_obs_growth_state_dict(
    checkpoint: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    *,
    zero_pad_new_dims: bool = True,
) -> dict[str, torch.Tensor]:
    """Copy checkpoint weights into *current*, padding new obs dims at the end.

    Assumes new observation terms are appended after the checkpoint layout
    (Stage 0 locomotion → Stage 1 hand-pose → Stage 2 force/stiffness, etc.).

    When ``zero_pad_new_dims`` is True, new columns of ``mlp.0.weight`` are set
    to 0 so a Stage-N policy transfers intact until those dims learn. Random
    fresh weights × large-magnitude new obs (e.g. force cmds) otherwise wipe
    the transferred policy on the first forward pass.
    """
    merged = {key: value.clone() for key, value in current.items()}
    copied, padded = 0, 0

    for key, ckpt_val in checkpoint.items():
        if key not in merged:
            continue
        cur_val = merged[key]
        if ckpt_val.shape == cur_val.shape:
            merged[key] = ckpt_val.clone()
            copied += 1
            continue

        if key in _OBS_NORMALIZER_KEYS:
            if (
                ckpt_val.ndim == 2
                and cur_val.ndim == 2
                and ckpt_val.shape[0] == cur_val.shape[0]
                and ckpt_val.shape[1] < cur_val.shape[1]
            ):
                out = cur_val.clone()
                out[:, : ckpt_val.shape[1]] = ckpt_val
                # Identity normalizer on new dims (mean=0, var/std=1).
                if key.endswith("_mean"):
                    out[:, ckpt_val.shape[1] :] = 0.0
                elif key.endswith("_var") or key.endswith("_std"):
                    out[:, ckpt_val.shape[1] :] = 1.0
                merged[key] = out
                padded += 1
            continue

        if key == "mlp.0.weight":
            if (
                ckpt_val.ndim == 2
                and cur_val.ndim == 2
                and ckpt_val.shape[0] == cur_val.shape[0]
                and ckpt_val.shape[1] < cur_val.shape[1]
            ):
                out = cur_val.clone()
                out[:, : ckpt_val.shape[1]] = ckpt_val
                if zero_pad_new_dims:
                    out[:, ckpt_val.shape[1] :] = 0.0
                merged[key] = out
                padded += 1

    return merged


def merge_obs_history_growth_state_dict(
    checkpoint: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    *,
    term_dims: list[int],
    old_history: int,
    new_history: int,
    input_weight_key: str,
    normalizer_mean_key: str,
    normalizer_var_key: str,
    normalizer_std_key: str,
) -> dict[str, torch.Tensor]:
    """Grow a first-layer weight matrix + normalizer stats from ``old_history``
    to ``new_history`` observation-history steps, term-major layout.

    ``flatten_history_dim`` stores each term's history **chronologically,
    oldest to newest** (confirmed directly against mjlab's ``CircularBuffer``
    docstring: "buffer property returns chronologically ordered data (oldest
    to newest)") -- so the *current* (most-recent) frame for a term sits in
    the LAST ``term_dim`` columns of that term's block, not the first. Getting
    this backwards would silently place the transplanted weights on a stale
    historical slot instead of the current one.

    For each term (in term-major order): copies the old block's weights
    (``old_history`` frames, oldest→newest) into the last
    ``old_history * term_dim`` columns of the new (larger) block, and
    zero-pads the first ``(new_history - old_history) * term_dim`` columns
    (the newly-added *older* history slots). Because those columns are
    zero-weighted, whatever normalizer stats end up on them cannot affect the
    network's output (``0 * anything_finite == 0``) -- so their stats are set
    to a sane identity default (mean=0, var=1, std=1) without needing to be
    otherwise meaningful.
    """
    merged = {key: value.clone() for key, value in current.items()}

    def term_slices(history: int) -> list[tuple[int, int]]:
        slices = []
        offset = 0
        for dim in term_dims:
            slices.append((offset, offset + dim * history))
            offset += dim * history
        return slices

    old_slices = term_slices(old_history)
    new_slices = term_slices(new_history)

    ckpt_w = checkpoint[input_weight_key]
    cur_w = merged[input_weight_key]
    new_w = torch.zeros_like(cur_w)
    for dim, (old_lo, old_hi), (new_lo, new_hi) in zip(term_dims, old_slices, new_slices):
        old_block = ckpt_w[:, old_lo:old_hi]  # (out_dim, dim*old_history), oldest->newest
        keep = dim * old_history
        # Place the old block into the LAST `keep` columns of the new block
        # (the most-recent-frame slots) -- zero elsewhere (older slots).
        new_w[:, new_hi - keep : new_hi] = old_block
    merged[input_weight_key] = new_w

    for key, identity_value in (
        (normalizer_mean_key, 0.0),
        (normalizer_var_key, 1.0),
        (normalizer_std_key, 1.0),
    ):
        ckpt_v = checkpoint[key]
        cur_v = merged[key]
        new_v = torch.full_like(cur_v, identity_value)
        for dim, (old_lo, old_hi), (new_lo, new_hi) in zip(term_dims, old_slices, new_slices):
            old_block = ckpt_v[:, old_lo:old_hi]
            keep = dim * old_history
            new_v[:, new_hi - keep : new_hi] = old_block
        merged[key] = new_v

    return merged


def describe_obs_growth_merge(
    checkpoint: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    *,
    label: str,
) -> str:
    ckpt_in = checkpoint.get("mlp.0.weight")
    cur_in = current.get("mlp.0.weight")
    if ckpt_in is None or cur_in is None:
        return f"{label}: no input layer to compare"
    return (
        f"{label}: checkpoint in_features={ckpt_in.shape[1]} → "
        f"current in_features={cur_in.shape[1]} (prefix copy + zero-padded tail)"
    )
