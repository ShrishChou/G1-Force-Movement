"""R7 factorial report (EXPERIMENT_LOG §16): R7a-d vs the reference walkers on capability (individual criteria),
orientation (palm normal + finger axis), B1 force resistance, B2 dynamic adaptation, B4 deployment realism and a
constraint audit. Mean over seeds, with the per-seed spread. The 12-object matrix and the calibrated benchmark use
analysis/matrix_report.py (--root eval_out/matrix, --root eval_out/calib).

    python analysis/r7_report.py [--md analysis/results/r7/r7.md]

Criteria are the original ones:
- capability (eval/capability_sweep.py): speed_ok, hand_ok (palms <= 2 cm), ori_ok (palm normal <= 10 deg),
  ori_full_ok (normal AND finger axis <= 10 deg), yaw_ok, upright; success = upright & speed & hand & yaw;
  success_6d adds ori_ok; success_6d_full adds ori_full_ok.
- B1 (wrench_sweep): per (force direction, walking direction) the "held" limit = the largest magnitude where >= 90 %
  stay upright, mean palm error <= 2 cm and forward speed >= 0.2 m/s (analysis/wrench_report.py).
- B2 (change_sweep): fell, fell after the change, recovered, recovery time, walking after.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--md", default="analysis/results/r7/r7.md")
ap.add_argument("--json", default="analysis/results/r7/r7.json")
A = ap.parse_args()
WALKERS = ["G0c", "R2n", "R6", "R3", "R7a", "R7b", "R7c", "R7d"]
NOTE = {"G0c": "reference", "R2n": "reference", "R6": "reference", "R3": "parent (IK arms)",
        "R7a": "R3 continued", "R7b": "+ exact base velocity", "R7c": "+ predicted arm reaction", "R7d": "+ both"}
OUT = {}


def seeds(root, w):
    return sorted(glob.glob(f"{root}/{w}/seed*"))


def ms(v, d=0, pct=False):
    """mean (sd over seeds) [n seeds]"""
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    k = 100.0 if pct else 1.0
    s = f"{k * np.mean(v):.{d}f}"
    if len(v) > 1:
        s += f" ±{k * np.std(v):.{d}f}"
    return s


def nseed(v):
    return len([x for x in v if x is not None and np.isfinite(x)])


def capfile(w, s, kind):
    fs = [f for f in glob.glob(f"{s}/capability_{kind}*.json") if ("fbyaw" in f) == (kind == "base_fb")]
    if kind == "base_fb":
        fs = glob.glob(f"{s}/capability_base*fbyaw*.json")
    elif kind == "base":
        fs = [f for f in glob.glob(f"{s}/capability_base*.json") if "fbyaw" not in f]
    return json.load(open(fs[0]))["per_env"] if fs else None


md = ["# R7 factorial: IK arms x base velocity x predicted arm reaction", "",
      "Mean ± sd over seeds (R7a-d: seeds 0-2; references: seeds 0 and 2). All walkers evaluated with the same "
      "commands, forces and criteria. " + ", ".join(f"{w} = {NOTE[w]}" for w in WALKERS) + ".", ""]

# ---------------------------------------------------------------- capability, individual criteria
CRIT = ["upright", "speed_ok", "hand_ok", "ori_ok", "ori_full_ok", "yaw_ok", "success", "success_6d", "success_6d_full"]
for kind, title, speeds, mags in (
        ("base", "Capability (no outer loop): walking 0.3 / 0.5 / 1.0 m/s pooled", (0.3, 0.5, 1.0), (0, 10, 20, 30)),
        ("base_fb", "Capability with velocity + heading feedback (outer loop): 0.3 / 0.5 m/s pooled", (0.3, 0.5),
         (0, 10, 20))):
    md += [f"## {title}", "",
           "Percent of episodes meeting each criterion. Columns: survival (upright), speed, hand position (≤ 2 cm), "
           "palm normal (≤ 10°), palm normal + finger axis (≤ 10°), yaw, combined success (upright + speed + hand + "
           "yaw), + palm normal (6-D), + finger axis (full 6-D).", ""]
    for mag in mags:
        md += [f"**{mag} N per hand**", "", "| walker | seeds | " + " | ".join(CRIT) + " | pos err cm | normal err ° | "
               "finger err ° |", "|---|---|" + "---|" * (len(CRIT) + 3)]
        for w in WALKERS:
            per = defaultdict(list)
            for s in seeds("eval_out/r7/cap", w):
                p = capfile(w, s, kind)
                if p is None:
                    continue
                sp, mg = np.array(p["speed"]), np.array(p["mag"])
                m = np.isin(np.round(sp, 2), speeds) & (mg == mag)
                if not m.any():
                    continue
                for c in CRIT:
                    if c in p:
                        per[c].append(np.mean(np.array(p[c], float)[m]))
                for c, k in (("pos_err_cm", "pos"), ("ori_err_deg", "nerr"), ("finger_err_deg", "ferr")):
                    if c in p:
                        per[k].append(np.nanmedian(np.array(p[c], float)[m]))
            if not per:
                continue
            OUT.setdefault(w, {}).setdefault(kind, {})[mag] = {k: list(map(float, v)) for k, v in per.items()}
            md.append(f"| {w} | {nseed(per['upright'])} | " + " | ".join(ms(per[c], pct=True) for c in CRIT) +
                      f" | {ms(per['pos'], 1)} | {ms(per['nerr'])} | {ms(per['ferr'])} |")
        md.append("")

# ---------------------------------------------------------------- orientation set
md += ["## Commanded palm orientation (orient set: grips x hand heights x 0 / 0.3 m/s x 0 / 20 N)", "",
       "Median palm-normal and finger-axis errors (°), median palm position error (cm), % within 10° on both axes, % "
       "upright.", "", "| walker | grip | normal ° | finger ° | pos cm | both ≤ 10° % | upright % |",
       "|---|---|---|---|---|---|---|"]
for w in WALKERS:
    rows = defaultdict(lambda: defaultdict(list))
    for s in seeds("eval_out/r7/cap", w):
        p = capfile(w, s, "orient")
        if p is None:
            continue
        g = np.array(p["grip"])
        for gr in sorted(set(g)):
            m = g == gr
            rows[gr]["n"].append(np.nanmedian(np.array(p["ori_err_deg"], float)[m]))
            rows[gr]["f"].append(np.nanmedian(np.array(p.get("finger_err_deg", [np.nan] * len(g)), float)[m]))
            rows[gr]["p"].append(np.nanmedian(np.array(p["pos_err_cm"], float)[m]))
            rows[gr]["ok"].append(np.mean(np.array(p.get("ori_full_ok", [np.nan] * len(g)), float)[m]))
            rows[gr]["u"].append(np.mean(np.array(p["upright"], float)[m]))
    for gr, r in rows.items():
        OUT.setdefault(w, {}).setdefault("orient", {})[gr] = {k: list(map(float, v)) for k, v in r.items()}
        md.append(f"| {w} | {gr} | {ms(r['n'])} | {ms(r['f'])} | {ms(r['p'], 1)} | {ms(r['ok'], pct=True)} | "
                  f"{ms(r['u'], pct=True)} |")
md.append("")

# ---------------------------------------------------------------- constraint audit
md += ["## Constraint audit (capability base set, all speeds and forces)", "",
       "arm_at_limit = fraction of time an arm joint target is at its soft limit; torque_sat = fraction of time any "
       "motor is at its rating; upper_tq_util = peak upper-body torque / rating; arm_dev = arm target − default (rad).",
       "", "| walker | arm_at_limit % (mean / max) | torque_sat % (mean) | upper_tq_util (median / p95) | arm_dev p95 rad |",
       "|---|---|---|---|---|"]
for w in WALKERS:
    r = defaultdict(list)
    for s in seeds("eval_out/r7/cap", w):
        p = capfile(w, s, "base")
        if p is None:
            continue
        al = np.array(p["arm_at_limit"], float)
        r["al"].append(np.nanmean(al)); r["alm"].append(np.nanmax(al))
        r["ts"].append(np.nanmean(np.array(p["torque_sat"], float)))
        u = np.array(p["upper_tq_util"], float)
        r["um"].append(np.nanmedian(u)); r["u95"].append(np.nanpercentile(u, 95))
        r["dev"].append(np.nanpercentile(np.array(p["arm_dev_p95_rad"], float), 95))
    if r:
        md.append(f"| {w} | {ms(r['al'], 1, True)} / {ms(r['alm'], 1, True)} | {ms(r['ts'], 1, True)} | "
                  f"{ms(r['um'], 2)} / {ms(r['u95'], 2)} | {ms(r['dev'], 2)} |")
md.append("")


# ---------------------------------------------------------------- B1
def b1(f):
    p = json.load(open(f))["per_env"]
    az, el, mg, cd = (np.array(p[k], float) for k in ("az", "el", "mag", "cmd_dir"))
    up = np.array(p["upright"], bool)
    ok = up & (np.array(p["err_mean_cm"], float) <= 2.0) & (np.array(p["v_par"], float) >= 0.2)
    mags = sorted(set(mg))
    lim, ulim = [], []
    for key in sorted(set(zip(az, el, cd))):
        k = (az == key[0]) & (el == key[1]) & (cd == key[2])
        held = upl = 0.0
        hh = uu = True
        for m in mags:
            km = k & (mg == m)
            if not km.any():
                continue
            hh = hh and ok[km].mean() >= 0.9
            uu = uu and up[km].mean() >= 0.9
            held = m if hh else held
            upl = m if uu else upl
        lim.append(held); ulim.append(upl)
    per_mag = {m: (up[mg == m].mean(), ok[mg == m].mean()) for m in mags}
    return np.median(lim), np.mean(np.array(lim) >= max(mags)), np.median(ulim), per_mag


md += ["## B1: omnidirectional force resistance while walking 0.3 m/s (wrench_sweep, 8 walking directions)", "",
       "held limit per (force direction, walking direction): largest magnitude with ≥ 90 % upright, palm error ≤ 2 cm "
       "and ≥ 0.2 m/s along the walking command (the frozen B1 walks in 8 directions; the original forward-only sweeps used forward speed). Median over directions; share of directions held at the largest magnitude (45 N); per "
       "magnitude: % upright / % held.", "",
       "| walker | seeds | held limit N (median) | held at 45 N % | upright limit N | 0 N | 10 N | 20 N | 30 N | 45 N |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for w in WALKERS:
    r = defaultdict(list)
    for f in sorted(glob.glob(f"eval_out/bench/F/{w.lower()}/seed*/wrench_walk_ff1_obs1_d0.json")):
        a, b, c, pm = b1(f)
        r["lim"].append(a); r["full"].append(b); r["ulim"].append(c)
        for m, (u, h) in pm.items():
            r[f"u{int(m)}"].append(u); r[f"h{int(m)}"].append(h)
    if r:
        OUT.setdefault(w, {})["B1"] = {k: list(map(float, v)) for k, v in r.items()}
        md.append(f"| {w} | {nseed(r['lim'])} | {ms(r['lim'])} | {ms(r['full'], pct=True)} | {ms(r['ulim'])} | " +
                  " | ".join(f"{ms(r[f'u{m}'], pct=True)} / {ms(r[f'h{m}'], pct=True)}" for m in (0, 10, 20, 30, 45)) + " |")
md.append("")

# ---------------------------------------------------------------- B2
md += ["## B2: dynamic adaptation (change_sweep, 12 scenarios, step change at 8 s, 0.3 m/s)", "",
       "| walker | seeds | fell % | fell after change % | recovered % | recovery s (median) | walking after % |",
       "|---|---|---|---|---|---|---|"]
for w in WALKERS:
    r = defaultdict(list)
    for f in sorted(glob.glob(f"eval_out/bench/D/{w.lower()}/seed*/change.json")):
        p = json.load(open(f))["per_env"]
        rec = np.array(p["recovered"], bool)
        r["f"].append(np.mean(p["fell"])); r["fa"].append(np.mean(p["fell_after_event"])); r["r"].append(rec.mean())
        rs = np.array(p["recovery_s"], float)[rec]
        r["rs"].append(np.median(rs) if rs.size else np.nan); r["wa"].append(np.mean(p["walking_after"]))
    if r:
        OUT.setdefault(w, {})["B2"] = {k: list(map(float, v)) for k, v in r.items()}
        md.append(f"| {w} | {nseed(r['f'])} | {ms(r['f'], pct=True)} | {ms(r['fa'], pct=True)} | {ms(r['r'], pct=True)} | "
                  f"{ms(r['rs'], 2)} | {ms(r['wa'], pct=True)} |")
md.append("")

# ---------------------------------------------------------------- B4
COND = ["exact", "noise3", "delay40", "bias5_tq01", "combined_tq01"]
md += ["## B4: deployment realism (force sensing noise 3 N, bias 5 N, delay 40 ms, 10 % torque noise, combined)", "",
       "Per condition: B1-style wrench sweep (0-30 N, 1 trial) % upright / % held, and real-object success (uni) on "
       "pole and bucket.", "", "| walker | " + " | ".join(COND) + " |", "|---|" + "---|" * len(COND)]
for w in WALKERS:
    cells, any_ = [], False
    for c in COND:
        u, h, po, bu = [], [], [], []
        for s in seeds("eval_out/r7/sense", w):
            d = f"{s}/{c}"
            for f in glob.glob(f"{d}/wrench_*.json"):
                p = json.load(open(f))["per_env"]
                up = np.array(p["upright"], bool)
                ok = up & (np.array(p["err_mean_cm"], float) <= 2.0) & (np.array(p["v_par"], float) >= 0.2)
                u.append(up.mean()); h.append(ok.mean())
            for t, L in (("pole", po), ("bucket", bu)):
                for f in glob.glob(f"{d}/tasks_{t}.json"):
                    x = json.load(open(f))["results"].get("uni")
                    if x:
                        nan = np.array(x["nan"], bool)
                        L.append(np.array(x["success"], bool)[~nan].mean())
        if u or po:
            any_ = True
            OUT.setdefault(w, {}).setdefault("B4", {})[c] = dict(u=u, h=h, pole=po, bucket=bu)
        cells.append(f"{ms(u, pct=True)} / {ms(h, pct=True)}; pole {ms(po, pct=True)}, bucket {ms(bu, pct=True)}")
    if any_:
        md.append(f"| {w} | " + " | ".join(cells) + " |")
md.append("")

Path(A.md).parent.mkdir(parents=True, exist_ok=True)
Path(A.md).write_text("\n".join(md) + "\n")
Path(A.json).write_text(json.dumps(OUT, indent=1, default=float))
print(f"wrote {A.md}")
