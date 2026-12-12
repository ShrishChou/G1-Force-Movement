#!/usr/bin/env python
"""Milestone comparison on the held-out MILE set: baseline walker vs uncapped walker (selected + final checkpoint).

Reads eval_out/partc/{mile_base,mile_unc_sel,mile_unc_final}/seed*/MILE.json. Writes
eval_out/partc/milestone_summary.{md,json} and docs/figures/baselines_2026-12-07/fig_milestone_*.png.
Metrics per condition (mean ± std over seeds): task success (upright + speed within 20 % + both palms ≤ 2 cm for
≥ 95 % of the carry), upright rate, fraction of carry time within 2 cm, palm error, achieved speed, pickup /
release peaks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("eval_out/partc")
FIG = Path("docs/figures/baselines_2026-12-07")
TAGS = {"baseline": "mile_base", "new (4k, before vel. curriculum switch)": "mile_unc_4k", "new (VAL-selected)": "mile_unc_sel", "new (final 16k)": "mile_unc_final"}
K = ["success_rate", "upright_rate", "frac_time_within2cm_upright", "err_L_cm", "err_R_cm", "achieved_v_upright",
     "onset_peak_cm", "release_peak_cm"]


def load(tag):
    out = {}
    for d in sorted((ROOT / tag).glob("seed*")):
        f = d / "MILE.json"
        if f.exists():
            out[d.name] = {r["cond"]: r for r in json.load(open(f))["results"]}
    return out


def ms(per_seed, c, k):
    v = np.array([np.nan if (c not in r or r[c].get(k) is None) else r[c][k] for r in per_seed.values()], float)
    return (float(np.nanmean(v)), float(np.nanstd(v))) if np.isfinite(v).any() else (np.nan, np.nan)


def main():
    data = {name: load(tag) for name, tag in TAGS.items()}
    data = {k: v for k, v in data.items() if v}
    conds = list(next(iter(data.values()))[next(iter(next(iter(data.values()))))].keys())
    summary = {name: {c: {k: ms(ps, c, k) for k in K} for c in conds} for name, ps in data.items()}
    json.dump({"seeds": {n: list(ps) for n, ps in data.items()}, "summary": summary},
              open(ROOT / "milestone_summary.json", "w"), indent=1)
    L = ["# Milestone: 2 kg carry at 0.3 m/s, both palms within 2 cm", "",
         "Held-out test set (MILE). Mean ± std over seeds. Success = upright whole trial + achieved speed within 20 % "
         "of the command (standing: < 0.06 m/s drift) + both palms within 2 cm for ≥ 95 % of the carry (5–13 s).", ""]
    for name, ps in data.items():
        L.append(f"- **{name}**: seeds {', '.join(ps)}")
    f = lambda m: "—" if not np.isfinite(m[0]) else f"{m[0]:.2f} ± {m[1]:.2f}"
    for setname, sel in (("Load sweep, milestone target (0.275, ±0.15, 0.20)", lambda c: c[0] == "m"),
                         ("Target grid, 2 kg walking", lambda c: c.startswith("grid")),
                         ("Torso pushes at t = 8 s, 2 kg walking", lambda c: c.startswith("push"))):
        L += ["", f"## {setname}", "", "| condition | walker | success | upright | time within 2 cm | palm err L / R (cm) | speed (m/s) | pickup / release peak (cm) |",
              "|---|---|---|---|---|---|---|---|"]
        for c in [c for c in conds if sel(c)]:
            for name in data:
                S = summary[name][c]
                L.append(f"| {c} | {name} | {f(S['success_rate'])} | {f(S['upright_rate'])} | {f(S['frac_time_within2cm_upright'])} | "
                         f"{f(S['err_L_cm'])} / {f(S['err_R_cm'])} | {f(S['achieved_v_upright'])} | {f(S['onset_peak_cm'])} / {f(S['release_peak_cm'])} |")
    (ROOT / "milestone_summary.md").write_text("\n".join(L))
    print("\n".join(L))
    # figure: success and palm error vs payload, stand / walk, 0 / 20 ms
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]; MK = ["o", "s", "^", "D"]; TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True)
    cols = [("stand", 0), ("walk", 0), ("stand", 1), ("walk", 1)]
    for j, (mode, dl) in enumerate(cols):
        for i, name in enumerate(data):
            x = [0, 1, 2, 3, 4]
            for row, (k, lab, sc) in enumerate((("success_rate", "task success (fraction of trials)", 1),
                                               ("err_L_cm", "palm error, left (cm, upright trials)", 1))):
                m = [summary[name][f"m{kg}_{mode}_d{dl}"][k][0] * sc for kg in x]
                s_ = [summary[name][f"m{kg}_{mode}_d{dl}"][k][1] * sc for kg in x]
                ax = axes[row, j]
                ax.errorbar(x, m, yerr=s_, color=CAT[i], marker=MK[i], ms=6, lw=2, capsize=3, label=name)
                ax.set_title(f"{'standing' if mode == 'stand' else 'walking 0.3 m/s'}, delay {20 * dl} ms", color=TEXT, fontsize=10, loc="left")
                if j == 0:
                    ax.set_ylabel(lab, color=TEXT)
                if row == 1:
                    ax.set_xlabel("payload (kg, attached at 3 s)", color=TEXT)
                    ax.axhline(2.0, color="#999999", lw=1, ls=":")
    for ax in axes.flat:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=9); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Milestone test set: baseline vs uncapped walker (mean ± std over seeds; dotted line = 2 cm)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_milestone_load_sweep.png", dpi=120)


if __name__ == "__main__":
    main()
