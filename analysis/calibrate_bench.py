"""Calibrated difficulty benchmark (EXPERIMENT_LOG §16): per object and path, the load masses at which a perfect
walker needs 10 / 20 / 30 / 40 N per hand (p95), under validated physics (frictionless casters, TASK_CASTER_MODEL=
frictionless) and the lowest-force strategy (rigid / object-yaw / wheel-led or follower, whichever is lowest).

Ground objects: from analysis/results/objects/feasibility_frictionless.json (ideal follower at 0.3 m/s, two masses per
object), required force fitted as a + b m per path and inverted. Carried objects (box, water, drop, tray, pole, bucket):
the hands' share of the whole object's weight, m_total g / 2, with m_total = load + the object's fixed parts.
A level that would need less than M_MIN kg is not reachable at that path (the resistances that do not scale with mass
already exceed it): it is set to M_MIN and flagged. Output: analysis/results/objects/calibrated_levels.json, the
table tasks_sim.py reads through TASK_LEVEL_TABLE (masses per task, path, level) + a markdown summary.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
sys.argv = [sys.argv[0], "--task", "box"]
import tasks_sim as TS  # noqa: E402

TARGETS = [10.0, 20.0, 30.0, 40.0]
M_MIN, M_MAX = 2.0, 150.0
G = 9.81
ROOT = Path(__file__).resolve().parents[1]
FEAS = ROOT / "analysis/results/objects/feasibility_frictionless.json"
GROUND = {"trolley": "trolley", "trolley_swivel": "trolley_swivel", "sidecart": "sidecart", "sled": "sled",
          "wheelbarrow": "wheelbarrow", "collab": "collab"}
CARRIED = ("box", "water", "drop", "tray", "pole", "bucket")


def fixed_mass(T):
    """Mass of the object's parts that the load level does not set (kg)."""
    spec = mujoco.MjSpec()
    T.build(spec)
    m = spec.compile()
    loads = list(T.mass_bodies_all) if T.mass_bodies_all else ([T.mass_body] if T.mass_body else [])
    tot = sum(float(m.body_mass[b]) for b in range(1, m.nbody))
    return tot - sum(float(m.body_mass[m.body(n).id]) for n in loads)


def main():
    feas = json.load(open(FEAS))["feasibility"]
    table, rows = {}, []
    for task, fname in GROUND.items():
        T = TS.TASKS[task]
        table[task] = {}
        for pth in dict.fromkeys(T.paths):
            pts = []
            for k, v in feas.items():
                n, mk, p, mode = k.split("|")
                if n == fname and p == pth:
                    pts.append((float(mk[:-2]), mode, v["hand_force_p95_N"]))
            if not pts:
                continue
            ms = sorted({p[0] for p in pts})
            best = {m: min(f for mm, _, f in pts if mm == m) for m in ms}
            mode_best = {m: min((f, md) for mm, md, f in pts if mm == m)[1] for m in ms}
            (m1, f1), (m2, f2) = (ms[0], best[ms[0]]), (ms[-1], best[ms[-1]])
            b = (f2 - f1) / (m2 - m1)
            a = f1 - b * m1
            lv, flags = [], []
            for F in TARGETS:
                m = (F - a) / b if b > 1e-9 else M_MAX
                flags.append(bool(m < M_MIN))
                lv.append(float(np.clip(m, M_MIN, M_MAX)))
            table[task][pth] = [round(x, 2) for x in lv]
            rows.append((task, pth, f"{a:.1f} + {b:.2f} m", mode_best[ms[-1]], lv, flags, f1, f2, m1, m2))
    for task in CARRIED:
        T = TS.TASKS[task]
        mf = fixed_mass(T)
        lv, flags = [], []
        for F in TARGETS:
            m = 2 * F / G - mf
            flags.append(bool(m < 0.5))
            lv.append(float(max(m, 0.5)))
        table[task] = {"*": [round(x, 2) for x in lv]}
        rows.append((task, "*", f"(m + {mf:.1f}) g / 2", "weight", lv, flags, None, None, None, None))
    out = ROOT / "analysis/results/objects/calibrated_levels.json"
    json.dump({"targets_N": TARGETS, "caster_model": "frictionless", "speed_ms": 0.3, "levels": table}, open(out, "w"),
              indent=1)
    md = ["| object | path | required force per hand (p95) | lowest-force strategy | masses for 10 / 20 / 30 / 40 N (kg) |",
          "|---|---|---|---|---|"]
    for task, pth, fit, mode, lv, flags, *_ in rows:
        ms = " / ".join(f"{m:.1f}{'*' if fl else ''}" for m, fl in zip(lv, flags))
        md.append(f"| {task} | {pth} | {fit} | {mode} | {ms} |")
    md.append("\n`*` not reachable: needs more than that force even at the minimum mass.")
    (ROOT / "analysis/results/objects/calibrated_levels.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
