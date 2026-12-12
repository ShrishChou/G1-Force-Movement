#!/bin/bash
# Task simulations with real objects (eval/tasks_sim.py). CKPT_RUN=<run>, CARRY_PALM_BALANCE per policy, ARGS.
#SBATCH -J g1fm-task
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -euo pipefail
cd "$HOME/G1-Force-Movement"; source .venv/bin/activate
export MUJOCO_GL=egl WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID:-local}
L=logs/rsl_rl/humanoid_force_reactive
D=$(ls -d $L/*_${CKPT_RUN} $L/*_${CKPT_RUN}-r* 2>/dev/null | sort | tail -1 || true)
C=$D/model_$(ls $D | grep -E "^model_[0-9]+\.pt$" | sed "s/model_//;s/\.pt//" | sort -n | tail -1).pt
echo "[$(date)] $(hostname) ckpt=$C ARGS=$ARGS"
python -u eval/tasks_sim.py --ckpt $PWD/$C $ARGS
echo "[$(date)] done"
