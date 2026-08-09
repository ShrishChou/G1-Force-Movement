"""ARCHITECTURE-LEVEL PARETO + BEHAVIOURAL-VALIDITY GATING.

Primary metric is e_hold (loaded hand error) SUBJECT TO gates -- not delta-e.
Rationale (user, 2026-07-25): delta-e alone rewards a policy that is barely doing
the task. B2 posts the smallest delta-e in the whole set (+0.0261 at 11 N vs
+0.068-0.084 for everyone else) purely because it crouches and tracks the
velocity command at 0.40 m/s error, so there is less motion to disturb. Ranking
on delta-e would put the worst policy first.

TWO-STAGE EVALUATION
  Stage 1 BEHAVIOURAL VALIDITY (nominal, zero force -- is it doing the task?)
      cmd_err  < 0.15    -- follows the commanded velocity at all
      |pitch|  < 5 deg   -- not walking hunched
      frac cells with tilt_peak>15deg < 0.15  -- not lurching BROADLY.
                         NOT the global max: a single known-bad cell
                         (low_symmetric|stand) out of 30 must not disqualify a
                         policy. My first version used the max and rejected 6/7
                         including both contenders -- a gate that discriminates
                         nothing.
      base_z   > 0.70 m  -- not crouch-cheating
    A policy failing here is REJECTED and is not ranked on force metrics, because
    its force numbers describe a different (easier) behaviour.
  Stage 2 CARRYING PERFORMANCE (ramped protocol, gated)
      e_hold at 11 N down, alive-only  -- PRIMARY
      F50 down / back                  -- survival reserve
      success_conj                     -- upright AND holding AND not tipping

Gates come from the NOMINAL matrix because behavioural validity is a property of
the policy's baseline behaviour, not of the disturbance; force performance comes
from the ramped protocol. Mixing them is deliberate and stated.
"""
import json
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V = "outputs/viz"
# nominal-matrix label -> ramped-protocol label
PAIR = {
    "A_no-balance": "A_nobal", "C_zmp-only": "C_zmp", "D_NOMINAL": "D_NOMINAL",
    "COMBINED_rejected": "COMBINED", "B2_fresh-init": "B2",
    "TRACK3_s0_500_handopt": "TRACK3_m500", "TRACK3_s0_2999": "TRACK3",
}
SHORT = {"A_no-balance": "A", "C_zmp-only": "C", "D_NOMINAL": "D",
         "COMBINED_rejected": "COMBINED", "B2_fresh-init": "B2",
         "TRACK3_s0_500_handopt": "Track3 m500", "TRACK3_s0_2999": "Track3 m2999"}
GATES = {"cmd_err": 0.15, "pitch_abs": 5.0, "tilt_frac": 0.15, "tilt_cell": 15.0, "base_z": 0.70}
HN = ["near_symmetric", "far_symmetric", "high_symmetric", "low_symmetric",
      "narrow_carry", "asymmetric"]
VN = ["stand", "fwd", "back", "lat", "turn"]
VE = {"stand": "vx_err", "fwd": "vx_err", "back": "vx_err", "lat": "vy_err", "turn": "yaw_err"}

M = {os.path.basename(f).replace("_cells.json", ""): json.load(open(f))["cells"]
     for f in glob.glob(f"{V}/matrix/*_cells.json")}
P = {os.path.basename(f).replace("_protocol.json", ""): json.load(open(f))
     for f in glob.glob(f"{V}/proto/*_protocol.json")}

rows = []
for nm, pl in PAIR.items():
    if nm not in M:
        continue
    c = M[nm]
    mv = ["fwd", "back", "lat", "turn"]
    cmd = float(np.mean([c[f"{h}|{v}"][VE[v]] for h in HN for v in mv]))
    pit = float(np.mean([abs(c[f"{h}|{v}"]["pitch_mean"]) for h in HN for v in VN]))
    tp = [c[f"{h}|{v}"]["tilt_peak"] for h in HN for v in VN]
    tfrac = float(np.mean([x > GATES["tilt_cell"] for x in tp]))
    tpk = float(np.median(tp))
    bz = float(np.mean([c[f"{h}|{v}"]["base_z"] for h in HN for v in VN]))
    fails = []
    if cmd >= GATES["cmd_err"]: fails.append(f"cmd_err {cmd:.3f}")
    if pit >= GATES["pitch_abs"]: fails.append(f"|pitch| {pit:.2f}")
    if tfrac >= GATES["tilt_frac"]: fails.append(f"tilt>15 in {tfrac:.0%} of cells")
    if bz <= GATES["base_z"]: fails.append(f"base_z {bz:.3f}")
    nom = float(np.mean([c[f"{h}|{v}"]["hand_err_mean"] for h in HN for v in VN]))
    r = {"name": nm, "short": SHORT[nm], "valid": not fails, "fails": fails,
         "cmd_err": cmd, "pitch": pit, "tilt_pk": tpk, "tilt_frac": tfrac, "base_z": bz, "nominal_hand": nom}
    if pl in P:
        pc = P[pl]["cells"]
        r["e_hold_11N"] = pc["11N|down"]["hand_err_hold_alive"]
        r["e_pre"] = pc["11N|down"]["hand_err_pre"]
        r["d_hand_11N"] = pc["11N|down"]["d_hand_m"]
        r["surv_11N"] = pc["11N|down"]["survive_hold"]
        r["succ_11N"] = pc["11N|down"]["success_conj"]
        r["tilt_11N"] = pc["11N|down"]["tilt_hold"]
        f50 = P[pl]["F50_per_direction_N"]
        r["F50_down"] = f50["down"]
        r["F50_back"] = f50["back"] if isinstance(f50["back"], (int, float)) else np.nan
    rows.append(r)

print("=" * 108)
print("STAGE 1 — BEHAVIOURAL VALIDITY (nominal matrix, zero force)")
print(f"{'policy':14} {'cmd_err':>8} {'|pitch|':>8} {'tiltmed':>8} {'t>15':>6} {'base_z':>7}  verdict")
for r in rows:
    print(f"{r['short']:14} {r['cmd_err']:8.3f} {r['pitch']:8.2f} {r['tilt_pk']:8.1f} {r['tilt_frac']:6.0%} "
          f"{r['base_z']:7.3f}  {'VALID' if r['valid'] else 'REJECT: ' + '; '.join(r['fails'])}")

print("\n" + "=" * 108)
print("STAGE 2 — CARRYING PERFORMANCE (ramped, 11 N down) — VALID policies ranked by e_hold")
print(f"{'policy':14} {'e_pre':>7} {'e_hold':>8} {'d_hand':>8} {'surv':>6} {'succ':>6} "
      f"{'tilt':>6} {'F50dn':>7} {'F50bk':>7}")
have = [r for r in rows if "e_hold_11N" in r]
for r in sorted([x for x in have if x["valid"]], key=lambda x: x["e_hold_11N"]):
    print(f"{r['short']:14} {r['e_pre']:7.4f} {r['e_hold_11N']:8.4f} {r['d_hand_11N']:+8.4f} "
          f"{r['surv_11N']:6.3f} {r['succ_11N']:6.3f} {r['tilt_11N']:6.2f} "
          f"{str(r['F50_down']):>7} {r['F50_back']:7.2f}")
rej = [x for x in have if not x["valid"]]
if rej:
    print("  --- REJECTED at stage 1, shown for reference only, NOT ranked ---")
    for r in rej:
        print(f"{r['short']:14} {r['e_pre']:7.4f} {r['e_hold_11N']:8.4f} {r['d_hand_11N']:+8.4f} "
              f"{r['surv_11N']:6.3f} {r['succ_11N']:6.3f} {r['tilt_11N']:6.2f} "
              f"{str(r['F50_down']):>7} {r['F50_back']:7.2f}")
missing = [r["short"] for r in rows if "e_hold_11N" not in r]
if missing:
    print(f"\n  NO RAMPED DATA YET: {', '.join(missing)}")

# ---- Pareto plots ----
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
for r in have:
    col = "tab:green" if r["valid"] else "tab:red"
    mk = "o" if r["valid"] else "x"
    for a, (xk, yk) in zip(ax, [("F50_back", "e_hold_11N"), ("tilt_11N", "e_hold_11N"),
                                ("nominal_hand", "d_hand_11N")]):
        x = r[xk]
        if isinstance(x, str):
            continue
        a.scatter(x, r[yk], c=col, marker=mk, s=90, zorder=3)
        a.annotate(r["short"], (x, r[yk]), fontsize=8,
                   xytext=(4, 4), textcoords="offset points")
for a, (xl, yl, t) in zip(ax, [
        ("F50 horizontal (N/hand)", "loaded hand error @11 N (m)",
         "PRIMARY: accuracy under load vs survival reserve\n(down-left = better)"),
        ("tilt during hold (deg)", "loaded hand error @11 N (m)",
         "accuracy vs postural cost"),
        ("nominal hand error (m)", "force-induced displacement (m)",
         "is disturbance response policy-dependent?\n(flat = shared arm compliance)")]):
    a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(t, fontsize=10); a.grid(alpha=0.3)
fig.suptitle("Architecture-level Pareto — green = behaviourally valid, red x = REJECTED "
             "at stage 1 (not doing the task)", fontsize=12)
fig.tight_layout(); fig.savefig(f"{V}/COMPARE_pareto.png", dpi=110); plt.close(fig)
print(f"\nWROTE {V}/COMPARE_pareto.png")
