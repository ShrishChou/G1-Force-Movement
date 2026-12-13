"""Walking capability report (EXPERIMENT_LOG §14): tables + figures from eval/capability_sweep.py outputs.
Writes analysis/results/capability/capability.md and docs/figures/capability/*.png.

Success = upright AND speed along the command within 10 % (0.05 m/s at low speed) AND palms within 2 cm.
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sys
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_out/capability")
FIG = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/capability")
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "analysis/results/capability/capability.md")
ORDER = ["G0c", "W1", "R0", "R1", "R2e", "R2n", "R3", "R4"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]           # reference palette, categorical slots 1-4
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load(w, kind):
    P = {}
    fs = sorted(glob.glob(str(ROOT / w / "seed*" / f"capability_{kind}*.json")) + glob.glob(str(ROOT / w / f"capability_{kind}*.json")))
    for f in [x for x in fs if "_fb" not in x]:
        p = json.load(open(f))["per_env"]
        for k, v in p.items():
            P.setdefault(k, []).extend(v)
    out = {}
    for k, v in P.items():
        try:
            out[k] = np.array(v, dtype=object if k in ("dir", "dirname", "dist") else float)
        except (TypeError, ValueError):
            out[k] = np.array(v, dtype=object)
    return out


B = {w: load(w, "base") for w in ORDER if load(w, "base")}
E = {w: load(w, "extras") for w in ORDER if load(w, "extras")}
W = [w for w in ORDER if w in B]
md = ["# Walking capability under hand loads (screening, seed 0)", "",
      "Command held from 1 s; load ramps on over 0.5 s at 4 s + gait phase; metrics 7-15 s. Success = upright AND "
      "speed along the command within 10 % (0.05 m/s at low speed) AND palm error <= 2 cm. Loads are per hand.", ""]


def m_(P, mask, key):
    a = P[key][mask].astype(float)
    return float(np.mean(a)) if a.size else float("nan")


# --- 1. speed tracking (0 N)
SP = [0.0, 0.3, 0.5, 1.0]
md += ["## 1. Speed tracking without load (mean over 8 headings)", "",
       "Cell: achieved speed along the command m/s / success %.", "",
       "| walker | " + " | ".join(f"cmd {s:g}" for s in SP) + " | lateral drift at 0.5 m/s | yaw-rate error at 0.5 |",
       "|---|" + "---|" * (len(SP) + 2)]
for w in W:
    P = B[w]
    row = []
    for s in SP:
        k = (P["speed"] == s) & (P["mag"] == 0)
        row.append(f"{m_(P, k, 'v_par'):.2f} / {100 * m_(P, k, 'success'):.0f}")
    k5 = (P["speed"] == 0.5) & (P["mag"] == 0)
    md.append(f"| {w} | " + " | ".join(row) + f" | {np.mean(np.abs(P['v_perp'][k5])):.2f} | {m_(P, k5, 'yaw_err'):.2f} |")
md.append("")

# --- 2. force: success vs magnitude, by speed
md += ["## 2. Success under load (all 14 force directions and 8 headings pooled)", "",
       "Cell: success % (upright %).", "",
       "| walker | speed | 0 N | 10 N | 20 N | 30 N |", "|---|---|---|---|---|---|"]
for w in W:
    P = B[w]
    for s in SP:
        row = []
        for mg in (0, 10, 20, 30):
            k = (P["speed"] == s) & (P["mag"] == mg)
            row.append(f"{100 * m_(P, k, 'success'):.0f} ({100 * m_(P, k, 'upright'):.0f})")
        md.append(f"| {w} | {s:g} | " + " | ".join(row) + " |")
md.append("")

# --- 3. max sustainable force per speed (success >= 80 % over directions x headings)
md += ["## 3. Largest load sustained while doing the commanded motion (success >= 80 %, all directions pooled)", "",
       "| walker | " + " | ".join(f"cmd {s:g}" for s in SP) + " |", "|---|" + "---|" * len(SP)]
MAXF = {}
for w in W:
    P = B[w]
    row = []
    for s in SP:
        best = 0 if m_(P, (P["speed"] == s) & (P["mag"] == 0), "success") >= 0.8 else None   # none qualifying
        for mg in (10, 20, 30):
            if best is None:
                break
            if m_(P, (P["speed"] == s) & (P["mag"] == mg), "success") >= 0.8:
                best = mg
        MAXF[(w, s)] = best
        row.append("none (fails at 0 N)" if best is None else f"{best} N")
    md.append(f"| {w} | " + " | ".join(row) + " |")
md.append("")

# --- 3b. which condition fails (split success) and hand-error decomposition, when recorded
if all("speed_ok" in B[w] for w in W):
    md += ["## 3b. Split success (0.5 m/s): speed / hand position / orientation <= 10 deg / yaw / drift / all six", "",
           "| walker | load | speed ok | hand ok | orientation ok | yaw ok | drift ok | 6D success |",
           "|---|---|---|---|---|---|---|---|"]
    for w in W:
        P = B[w]
        for mg in (0, 10, 20, 30):
            k = (P["speed"] == 0.5) & (P["mag"] == mg)
            if not k.any():
                continue
            md.append(f"| {w} | {mg} N | " + " | ".join(f"{100 * m_(P, k, c):.0f}" for c in
                      ("speed_ok", "hand_ok", "ori_ok", "yaw_ok", "drift_ok", "success_6d")) + " |")
    md += ["", "## 3c. Palm error decomposition (0.5 m/s, upright): bias (constant) / oscillation (RMS about the mean) / "
           "common-mode / left-right (cm)", "", "| walker | 0 N | 10 N | 20 N | 30 N |", "|---|---|---|---|---|"]
    for w in W:
        P = B[w]
        row = []
        for mg in (0, 10, 20, 30):
            k = (P["speed"] == 0.5) & (P["mag"] == mg) & (P["upright"] > 0.5)
            row.append(" / ".join(f"{m_(P, k, c):.1f}" for c in ("bias_cm", "osc_cm", "common_cm", "relative_cm")) if k.any() else "–")
        md.append(f"| {w} | " + " | ".join(row) + " |")
    md.append("")

# --- 4. by force direction at 20 N, 0.5 m/s
DN = ["fwd", "back", "left", "right", "up", "down", "diag"]
md += ["## 4. By force direction (20 N per hand, 0.5 m/s, 8 headings)", "", "Cell: success % (upright %).", "",
       "| walker | " + " | ".join(DN) + " |", "|---|" + "---|" * len(DN)]
for w in W:
    P = B[w]
    row = []
    for d in DN:
        k = (P["speed"] == 0.5) & (P["mag"] == 20) & (P["dirname"] == d)
        row.append(f"{100 * m_(P, k, 'success'):.0f} ({100 * m_(P, k, 'upright'):.0f})")
    md.append(f"| {w} | " + " | ".join(row) + " |")
md.append("")

# --- 5. hand accuracy vs force (upright robots, 0.5 m/s)
md += ["## 5. Hand accuracy vs load (0.5 m/s, upright robots)", "",
       "Cell: palm position error cm / palm orientation error deg (inward-palm command).", "",
       "| walker | 0 N | 10 N | 20 N | 30 N |", "|---|---|---|---|---|"]
for w in W:
    P = B[w]
    row = []
    for mg in (0, 10, 20, 30):
        k = (P["speed"] == 0.5) & (P["mag"] == mg) & (P["upright"] > 0.5)
        row.append(f"{m_(P, k, 'pos_err_cm'):.1f} / {m_(P, k, 'ori_err_deg'):.0f}")
    md.append(f"| {w} | " + " | ".join(row) + " |")
md.append("")

# --- 6. gait and actuators
md += ["## 6. Gait and actuators (0.5 m/s, 0 N / 20 N)", "",
       "| walker | foot slip m/s | step width m | step frequency Hz | time at a motor limit % |", "|---|---|---|---|---|"]
for w in W:
    P = B[w]
    c = []
    for key in ("slip", "step_width", "step_freq", "torque_sat"):
        a = m_(P, (P["speed"] == 0.5) & (P["mag"] == 0), key)
        b = m_(P, (P["speed"] == 0.5) & (P["mag"] == 20), key)
        c.append(f"{a:.2f} / {b:.2f}" if key != "torque_sat" else f"{100 * a:.1f} / {100 * b:.1f}")
    md.append(f"| {w} | " + " | ".join(c) + " |")
md.append("")

# --- 7. extras: asymmetric / single-hand, turning
md += ["## 7. Asymmetric and single-hand loads (20 N, 0.5 m/s); turning under load (0.3 m/s, +-0.5 rad/s)", "",
       "| walker | asym 70/30 success (upright) | single-hand success (upright) | turning 0 N: upright / yaw err | turning 20 N: "
       "upright / yaw err |", "|---|---|---|---|---|"]
for w in W:
    if w not in E:
        continue
    P = E[w]
    a = P["dist"] == "asym"
    s1 = P["dist"] == "single"
    t0 = (P["yaw_cmd"] != 0) & (P["mag"] == 0)
    t2 = (P["yaw_cmd"] != 0) & (P["mag"] == 20)
    md.append(f"| {w} | {100 * m_(P, a, 'success'):.0f} ({100 * m_(P, a, 'upright'):.0f}) | {100 * m_(P, s1, 'success'):.0f} "
              f"({100 * m_(P, s1, 'upright'):.0f}) | {100 * m_(P, t0, 'upright'):.0f} / {m_(P, t0, 'yaw_err'):.2f} | "
              f"{100 * m_(P, t2, 'upright'):.0f} / {m_(P, t2, 'yaw_err'):.2f} |")
md.append("")

# ------------------------------------------------------------------ figures
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "text.color": TEXT})
top = [w for w in ("B5", "T0", "G0c", "W1") if w in B][:4]
# F1 polar achieved speed by heading (0 N), commanded 0.5 and 1.0
fig, axs = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(9, 4.2))
for ax, s in zip(axs, (0.5, 1.0)):
    th = np.radians(np.array([0, 45, 90, 135, 180, 225, 270, 315, 360]))
    ax.plot(th, [s] * 9, color=TEXT2, lw=1, ls="--")
    for i, w in enumerate(top):
        P = B[w]
        v = [m_(P, (P["speed"] == s) & (P["mag"] == 0) & (P["heading"] == h), "v_par") for h in (0, 45, 90, 135, 180, 225, 270, 315)]
        ax.plot(th, v + v[:1], color=SERIES[i], lw=2, marker="o", ms=4, label=w)
    ax.set_title(f"commanded {s:g} m/s (dashed)", pad=12)
    ax.set_rlim(0, max(1.05 * s, 0.2))
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["fwd", "left", "back", "right"])
    ax.grid(color=GRID)
axs[1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False)
fig.suptitle("Achieved speed along the command, by walking direction, no load", color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "speed_polar.png", dpi=150)
plt.close(fig)
# F2 heading x force direction success heatmap (20 N, 0.5 m/s) for the best walker by section 2
best = max(W, key=lambda w: m_(B[w], (B[w]["speed"] == 0.5) & (B[w]["mag"] == 20), "success"))
P = B[best]
HEAD = [0, 45, 90, 135, 180, 225, 270, 315]
dirs = sorted({tuple(d) for d in P["dir"] if any(d)})
lab = [P["dirname"][[tuple(x) == d for x in P["dir"]].index(True)] if P["dirname"][[tuple(x) == d for x in P["dir"]].index(True)] != "diag"
       else "".join({1: "+", -1: "-"}[c] + a for c, a in zip(d, "xyz")) for d in dirs]
M = np.full((len(HEAD), len(dirs)), np.nan)
for i, h in enumerate(HEAD):
    for j, d in enumerate(dirs):
        k = (P["speed"] == 0.5) & (P["mag"] == 20) & (P["heading"] == h) & np.array([tuple(x) == d for x in P["dir"]])
        M[i, j] = 100 * m_(P, k, "success")
from matplotlib.colors import ListedColormap  # noqa: E402
fig, ax = plt.subplots(figsize=(10, 3.8))
im = ax.imshow(M, cmap=ListedColormap(SEQ), vmin=0, vmax=100, aspect="auto")
ax.set_yticks(range(len(HEAD)), [f"walk {h}°" for h in HEAD])
ax.set_xticks(range(len(dirs)), lab, rotation=45, ha="right")
cb = fig.colorbar(im, ax=ax, fraction=0.03)
cb.set_label("success %")
ax.set_title(f"{best}: success by walking direction x force direction (20 N per hand, 0.5 m/s; one trial per cell)")
fig.tight_layout()
fig.savefig(FIG / "heading_x_force.png", dpi=150)
plt.close(fig)
# F3 success vs load magnitude at 0.5 m/s
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for i, w in enumerate(top):
    P = B[w]
    y = [100 * m_(P, (P["speed"] == 0.5) & (P["mag"] == mg), "success") for mg in (0, 10, 20, 30)]
    ax.plot([0, 10, 20, 30], y, color=SERIES[i], lw=2, marker="o", ms=5, label=w)
    ax.annotate(w, (30, y[-1]), xytext=(4, 0), textcoords="offset points", color=TEXT2, va="center")
ax.set_xlabel("load per hand (N), 14 directions pooled")
ax.set_ylabel("success % (commanded 0.5 m/s)")
ax.set_ylim(0, 100)
ax.grid(color=GRID)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "success_vs_load.png", dpi=150)
plt.close(fig)
# F4 hand position error vs load
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for i, w in enumerate(top):
    P = B[w]
    y = [m_(P, (P["speed"] == 0.5) & (P["mag"] == mg) & (P["upright"] > 0.5), "pos_err_cm") for mg in (0, 10, 20, 30)]
    ax.plot([0, 10, 20, 30], y, color=SERIES[i], lw=2, marker="o", ms=5, label=w)
ax.axhline(2.0, color=TEXT2, lw=1, ls="--")
ax.set_xlabel("load per hand (N)")
ax.set_ylabel("palm position error (cm), upright robots")
ax.grid(color=GRID)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "hand_error_vs_load.png", dpi=150)
plt.close(fig)
md += ["## Figures", "", "- `docs/figures/capability/speed_polar.png` achieved speed by walking direction (no load)",
       f"- `docs/figures/capability/heading_x_force.png` success by walking x force direction ({best}, 20 N, 0.5 m/s)",
       "- `docs/figures/capability/success_vs_load.png` success vs load at 0.5 m/s",
       "- `docs/figures/capability/hand_error_vs_load.png` palm error vs load (2 cm target dashed)", ""]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(md) + "\n")
print("\n".join(md))
