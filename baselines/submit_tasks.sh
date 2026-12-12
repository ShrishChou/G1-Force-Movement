#!/bin/bash
# Task simulations with real objects (eval/tasks_sim.py, EXPERIMENT_LOG §9): every task, balance walker seed 0
# (aware / raw / blind) and control walker seed 0 (aware / blind). Videos to scratch (home quota).
set -euo pipefail
cd "$HOME/G1-Force-Movement"
V=$HOME/orcd/scratch/G1FM/tasks
TASKS="${TASKS:-trolley trolley_swivel box water drop tray sled collab pole bucket wheelbarrow sidecart}"
for t in $TASKS; do
  a=$(sbatch --parsable -J g1fm-task-bal-$t --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=wr3-bal-seed0,ARGS="--task $t --out eval_out/tasks/bal0 --modes aware;raw;blind --video-dir $V/bal0" eval/tasks.sbatch)
  b=$(sbatch --parsable -J g1fm-task-ctl-$t --export=ALL,CARRY_PALM_BALANCE=0,CKPT_RUN=wr3-ctl-seed0,ARGS="--task $t --out eval_out/tasks/ctl0 --modes aware;blind --video-dir $V/ctl0" eval/tasks.sbatch)
  echo "$t: bal $a ctl $b"
done
