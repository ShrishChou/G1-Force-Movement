#!/usr/bin/env python
"""H4/H5: does an oracle force input help? Compare finetunes on H7 conditions.

Reads eval_out/partc/ft_{ctrl,true,expected}/seed*/H7.json. "Loaded" = 1, 2, 4 kg (both splits,
standing + walking) — the range where the control still has survivors; 6/8 kg reported separately.
Reduction is per seed: 1 - err(oracle)/err(ctrl), then mean ± std over seeds.
Usage: python analysis/h45_compare.py [root]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_out/partc")
LOADED = lambda c: c["tags"].get("kg") in (1, 2, 4) and "variant" not in c["tags"]
HEAVY = lambda c: c["tags"].get("kg") in (6, 8) and "variant" not in c["tags"]


def per_seed(tag):
    out = {}
    for d in sorted((root / tag).glob("seed*")):
        f = d / "H7.json"
        if f.exists():
            out[d.name] = {r["cond"]: r for r in json.load(open(f))["results"]}
    return out


def agg(rs, sel, key):
    v = [r[key] for r in rs.values() if sel(r) and np.isfinite(r[key])]
    return float(np.mean(v)) if v else float("nan")


data = {t: per_seed(f"ft_{t}") for t in ("ctrl", "true", "expected")}
seeds = sorted(set(data["ctrl"]) & set(data["true"]) | set(data["ctrl"]) & set(data["expected"]))
print(f"seeds with ctrl results: {sorted(data['ctrl'])}; true: {sorted(data['true'])}; expected: {sorted(data['expected'])}\n")
print("| finetune | loaded hand err (m) | loaded fall rate | 6–8 kg hand err | 6–8 kg fall rate | 0 kg hand err |")
print("|---|---|---|---|---|---|")
rows = {}
for t, ps in data.items():
    if not ps:
        continue
    m = {k: [agg(rs, sel, key) for rs in ps.values()] for k, sel, key in (
        ("le", LOADED, "hand_err_mean"), ("lf", LOADED, "fall_rate"), ("he", HEAVY, "hand_err_mean"),
        ("hf", HEAVY, "fall_rate"), ("ze", lambda c: c["tags"].get("kg") == 0, "hand_err_mean"))}
    rows[t] = {s: {k: m[k][i] for k in m} for i, s in enumerate(ps)}
    f = lambda k: f"{np.nanmean(m[k]):.3f} ± {np.nanstd(m[k]):.3f}"
    print(f"| {t} (n={len(ps)}) | {f('le')} | {f('lf')} | {f('he')} | {f('hf')} | {f('ze')} |")
print()
for t in ("true", "expected"):
    common = sorted(set(rows.get("ctrl", {})) & set(rows.get(t, {})))
    if not common:
        continue
    red = [1 - rows[t][s]["le"] / rows["ctrl"][s]["le"] for s in common]
    dfall = [rows[t][s]["lf"] - rows["ctrl"][s]["lf"] for s in common]
    print(f"{t} vs ctrl over seeds {common}: loaded hand-error reduction {100*np.mean(red):.1f} ± {100*np.std(red):.1f} %, "
          f"fall-rate change {100*np.mean(dfall):+.1f} ± {100*np.std(dfall):.1f} pts")
