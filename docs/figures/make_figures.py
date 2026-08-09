#!/usr/bin/env python3
"""Regenerate the figures in docs/figures/.

    python docs/figures/make_figures.py

Unlike the balance project, this project's evaluation JSONs live in gitignored
`logs/` on the training workstation and are not part of this repository. The
values below are therefore transcribed from the dated experiment records in
docs/ENGINEERING_LOG.md and docs/DEPLOYMENT_CONTRACT.md; each series carries the
record it came from so any number can be traced back. They are NOT recomputed at
plot time -- see docs/RESULTS.md for the provenance caveat.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
MUTED = "#b9b8b2"
RED = "#e34948"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def caption(fig, text, width=150):
    wrapped = "\n".join(
        "\n".join(textwrap.wrap(para, width=width)) for para in text.split("\n")
    )
    fig.text(0.007, 0.006, wrapped, fontsize=7.6, color=INK_2, ha="left", va="bottom")


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


# ---------------------------------------------------------------------------
# Figure 1 -- two-head force estimator: magnitude solved, direction did not
# ---------------------------------------------------------------------------
def fig_estimator() -> None:
    variants = [
        "single combined\n6-vector head",
        "two heads,\nSHARED trunk",
        "two heads,\nSEPARATE trunks",
    ]
    # (mean plotted, exact reported values in the label)
    magnitude = [(0.265, "0.27 / 0.26"), (0.750, "0.74 / 0.76"), (0.940, "0.94")]
    leak = [(0.150, "0.15"), (0.975, "0.99 / 0.96"), (0.053, "0.054 / 0.052")]
    colors = [MUTED, RED, BLUE]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))

    ax = axes[0]
    ax.bar(range(3), [m for m, _ in magnitude], width=0.55, color=colors, zorder=2)
    for i, (v, lab) in enumerate(magnitude):
        ax.text(i, v + 0.03, lab, ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), variants, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("force-magnitude R²   ↑ better", fontsize=8)
    ax.set_title("Magnitude accuracy", fontsize=9.5, color=INK, loc="left", pad=8)
    style(ax)

    ax = axes[1]
    ax.bar(range(3), [m for m, _ in leak], width=0.55, color=colors, zorder=2)
    for i, (v, lab) in enumerate(leak):
        ax.text(i, v + 0.03, lab, ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), variants, fontsize=8)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("cross-talk leak ratio   ↓ better", fontsize=8)
    ax.set_title("Left/right disentanglement", fontsize=9.5, color=INK, loc="left", pad=8)
    style(ax)

    fig.suptitle("Learned force estimator — the architecture that finally separated magnitude from direction",
                 fontsize=11, color=INK, x=0.007, ha="left", y=0.985)
    caption(fig,
            "Offline evaluation on logged rollouts; the live PPO pipeline was untouched. Bars show the mean "
            "where left/right were reported separately; labels give the exact values. Splitting a single "
            "6-number regression loss into a direction head (cosine) and a magnitude head (log1p + Huber) "
            "roughly tripled magnitude R² — but sharing a trunk between the two heads destroyed left/right "
            "disentanglement (leak ratio 0.15 → ~0.97, near-total leakage). Giving each head its own "
            "parameter stack fixed both at once: best-ever magnitude R² 0.94 AND the best leak ratio of any "
            "variant tested, beating even the single-head baseline. Shared parameters, not the cosine loss "
            "and not regularization, were the disentanglement failure mode — both of those were tested and "
            "cleared first.",
            width=140)
    fig.tight_layout(rect=(0, 0.22, 1, 0.94))
    fig.savefig(OUT / "force_estimator.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 -- the IK solver was diverging inside its own iteration budget
# ---------------------------------------------------------------------------
def fig_ik() -> None:
    iters = [7, 12, 16]
    resid = [0.101, 0.139, 0.216]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(iters, resid, color=ORANGE, lw=2.0, marker="o", ms=8, zorder=3,
            label="last-iterate (shipped behaviour)")
    for xi, yi in zip(iters, resid):
        ax.annotate(f"{yi:.3f} m", (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color=INK)
    ax.axhline(0.1020, color=AQUA, lw=2.0, ls="--", zorder=2,
               label="best-iterate tracking, budget 24 (the fix)")
    ax.text(17.4, 0.1020 + 0.005, "0.102 m", va="bottom", ha="right", fontsize=8.5, color=INK)

    ax.annotate("shipped budget", (12, 0.139), textcoords="offset points",
                xytext=(14, -3), ha="left", fontsize=8, color=INK_2)
    ax.set_xticks(iters, [str(i) for i in iters])
    ax.set_xlim(5.5, 18.5)
    ax.set_ylim(0.06, 0.245)
    ax.set_xlabel("IK iteration budget", fontsize=8)
    ax.set_ylabel("hand-target residual (m)   ↓ better", fontsize=8)
    ax.set_title("A fixed-iteration IK budget was diverging, not converging",
                 fontsize=11, color=INK, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK_2)
    style(ax)
    caption(fig,
            "Measured at target (0.45, 0.05, −0.10) m. The residual bottoms out at iteration 7 and then "
            "gets monotonically worse — raising the budget made the solver worse, because returning the "
            "last iterate is not the same as returning the best one. Per-env best-iterate tracking cut the "
            "nominal residual 0.1406 → 0.1020 m (−27%) and made the budget safe to raise to 24.",
            width=118)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(OUT / "ik_divergence.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 -- what retraining actually bought (causal decomposition)
# ---------------------------------------------------------------------------
def fig_attribution() -> None:
    # Fall rate was only measured for the two configurations that share the
    # corrected upper controller; the pw-0.3 baseline's fall rate is not on
    # record, so that panel deliberately has one fewer bar.
    hand_err = ([
        "baseline\n(posture weight 0.3)",
        "corrected upper only\n(pw 0.03, OLD lower policy)",
        "corrected upper\n+ retrained lower policy",
    ], [0.1877, 0.0948, 0.0971])
    fall_rate = ([
        "corrected upper only\n(OLD lower policy)",
        "corrected upper\n+ retrained lower policy",
    ], [0.2266, 0.0026])

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
    for ax, (labels, vals), title, ylab, fmt, col, ylim in [
        (axes[0], hand_err, "Hand-tracking error", "metres   ↓ better", "{:.4f}", BLUE, 0.23),
        (axes[1], fall_rate, "Fall rate", "fraction of episodes   ↓ better", "{:.4f}", ORANGE, 0.28),
    ]:
        ax.bar(range(len(labels)), vals, width=0.5, color=col, zorder=2)
        for i, v in enumerate(vals):
            ax.text(i, v + ylim * 0.03, fmt.format(v), ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlim(-0.7, len(hand_err[0]) - 0.3)
        ax.set_ylim(0, ylim)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        style(ax)

    fig.suptitle("Decomposing a result that was first attributed to the wrong component",
                 fontsize=11, color=INK, x=0.007, ha="left", y=0.985)
    caption(fig,
            "The improvement was originally credited to retraining the lower-body policy. Independent "
            "re-derivation showed otherwise: the corrected analytic upper controller produces essentially "
            "all of the hand-error reduction — the OLD lower policy under the NEW upper already reaches "
            "0.0948 m — while retraining buys balance and nothing else. The middle bar is the "
            "counterfactual that separates the two. The right panel has one fewer bar because the pw-0.3 "
            "baseline's fall rate was never measured under the corrected pipeline; it is not inferred here.",
            width=140)
    fig.tight_layout(rect=(0, 0.19, 1, 0.94))
    fig.savefig(OUT / "attribution.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 -- reward budget explains the zero-command gait pathology
# ---------------------------------------------------------------------------
def fig_reward_budget() -> None:
    terms = ["locomotion tracking\n(of which foot_gait: 12.2%)", "hand tracking", "uprightness", "all other terms"]
    share = [67.5, 10.7, 3.0, 18.8]
    colors = [ORANGE, BLUE, AQUA, MUTED]

    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.barh(range(len(terms)), share, color=colors, height=0.6, zorder=2)
    for i, v in enumerate(share):
        ax.text(v + 1.0, i, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(terms)), terms, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 78)
    ax.set_xlabel("share of total positive reward (%)", fontsize=8)
    ax.set_title("Reward budget of the whole-body policy",
                 fontsize=11, color=INK, loc="left", pad=10)
    style(ax, axis="x")
    caption(fig,
            "Measured while diagnosing a policy that stands quietly for ~4.5 s and then breaks into a "
            "bouncing gait under a ZERO velocity command (base height 0.765 → 0.742 m, hand error 0.03 → "
            "0.08–0.13 m). The foot_gait term alone outweighs every uprightness term combined by 4.1×, "
            "which is the most likely single contributor to the residual 9.6 cm hand error.",
            width=118)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    fig.savefig(OUT / "reward_budget.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_estimator()
    fig_ik()
    fig_attribution()
    fig_reward_budget()
    print(f"wrote figures to {OUT}")
