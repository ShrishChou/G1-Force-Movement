"""Collect the task-simulation videos into one folder per task (symlinks; the videos stay on scratch).

    python analysis/collect_task_videos.py            # -> ~/orcd/scratch/G1FM/task_videos/<task>/..., + README.md

Each link is named <walker>_<mode>_<path>_<level>_<outcome>.mp4, e.g. balance_aware_left90_8kg_FELL4.4s.mp4.
walker: balance (wr3-bal-seed0) or control (wr3-ctl-seed0); mode: aware (sees the measured load), raw (unfiltered
measured load), blind (no force input). The README lists every video with its result row from the task JSON.
"""
import json
import re
from pathlib import Path

SRC = Path.home() / "orcd/scratch/G1FM/tasks"
DST = Path.home() / "orcd/scratch/G1FM/task_videos"
RES = Path(__file__).resolve().parents[1] / "eval_out/tasks"
WALKER = {"val1": "original", "valB4": "B4orient"}   # latest validated runs only (pre-fix runs: archived)
UNIT = {"trolley": "kg", "trolley_swivel": "kg", "box": "kg", "water": "kg", "drop": "kg ball", "tray": "kg ball",
        "sled": "kg", "collab": "kg", "pole": "kg pole", "bucket": "kg bucket", "wheelbarrow": "kg",
        "sidecart": "kg"}
MODES = ("known", "field", "measured", "aware", "raw", "blind")
pat = re.compile(r"^(?P<task>.+?)_(?P<mode>known|measured|field|aware|raw|blind)_(?P<path>.+)_(?P<lvl>[0-9.]+)_e(?P<env>\d+)(?:_(?P<tag>OK|FELL[0-9.]+s|DROP[0-9.]+s))?\.mp4$")
pat_old = re.compile(r"^(?P<task>.+?)_(?P<mode>known|measured|field|aware|raw|blind)_(?P<path>.+)_(?P<lvl>[0-9.]+)(?:_(?P<tag>OK|FELL[0-9.]+s|DROP[0-9.]+s))?\.mp4$")

DST.mkdir(parents=True, exist_ok=True)
for old in DST.rglob("*.mp4"):
    if old.is_symlink():
        old.unlink()
rows = {}
for wdir, walker in WALKER.items():
    for f in sorted((SRC / wdir).glob("*.mp4")):
        m = pat.match(f.name) or pat_old.match(f.name)
        if not m:
            continue
        g = m.groupdict()
        task, mode, path, lvl, tag = g["task"], g["mode"], g["path"], g["lvl"], g["tag"] or "unfinished"
        res = RES / wdir / f"tasks_{task}.json"
        info = ""
        if res.exists():
            r = json.load(open(res))["results"].get(mode)
            if r is not None:
                ids = [int(g["env"])] if g.get("env") else [i for i in range(len(r["path"]))
                                                            if r["path"][i] == path and f"{r['level'][i]:g}" == lvl]
                if ids:
                    i = ids[0]
                    st = "SUCCESS" if r["success"][i] else ("fell" if not r["alive"][i] else (
                        "dropped" if r["dropped"][i] else "upright, did not finish"))
                    info = (f"{st}; progress {100 * r['progress'][i]:.0f} %; mean force L/R {r['mean_f_l'][i]:.0f}/"
                            f"{r['mean_f_r'][i]:.0f} N; path error {100 * r['mean_lat'][i]:.0f} cm; palm error "
                            f"{100 * r['mean_abs'][i]:.1f} cm")
                    tag = {"SUCCESS": "SUCCESS", "fell": tag, "dropped": tag}.get(st, "STALLED" if tag == "OK" else tag)
        name = f"{walker}_{mode}_{path}_{lvl}kg_{tag}.mp4"
        (DST / task).mkdir(exist_ok=True)
        link = DST / task / name
        k = 2
        while link.exists() or link.is_symlink():
            link = DST / task / f"{walker}_{mode}_{path}_{lvl}kg_{tag}_{k}.mp4"; k += 1
        link.symlink_to(f)
        rows.setdefault(task, []).append((walker, MODES.index(mode), link.name, info))

notes = {}
for wdir in WALKER:
    for res in sorted((RES / wdir).glob("tasks_*.json")):
        meta = json.load(open(res))["meta"]
        notes[res.stem[6:]] = meta.get("note", "")
md = ["# Task simulation videos", "",
      "One folder per task; links to the videos on scratch. Name: walker_mode_path_level_outcome. walker: balance or "
      "control (seed 0). mode: **aware** = the walker is told the measured load on its hands (filtered, squeeze "
      "removed); **raw** = told the unfiltered measured force; **blind** = no force input. Outcome: SUCCESS (finished "
      "the path upright, object held), FELL<t>, DROP<t> (grasp broke), STALLED (upright but did not finish). The grasp "
      "closes at 2 s, the object's weight is handed over during 2–3 s, walking starts at 4 s. Yellow arrows = force "
      "on each hand.", ""]
for task in sorted(rows):
    md += [f"## {task}", "", notes.get(task, ""), ""]
    for walker, _, name, info in sorted(rows[task], key=lambda x: (x[0], x[1], x[2])):
        md.append(f"- [{name}]({task}/{name}) — {info}")
    md.append("")
(DST / "README.md").write_text("\n".join(md) + "\n")
print(f"{sum(len(v) for v in rows.values())} videos in {len(rows)} task folders -> {DST}")
