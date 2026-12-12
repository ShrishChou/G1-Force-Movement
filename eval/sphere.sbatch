#!/bin/bash
# Full-sphere ramp-to-failure map (eval/sphere_sweep.py). ARGS = full argument string.
#SBATCH -J g1fm-sphere
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -euo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
export MUJOCO_GL=egl
export WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID:-local}
# optional: CKPT_RUN=<run name> [CKPT_IT=<iteration>] -> newest checkpoint of that run (latest segment)
if [[ -n "${CKPT_RUN:-}" ]]; then
  D=$(ls -d logs/rsl_rl/humanoid_force_reactive/*_${CKPT_RUN} logs/rsl_rl/humanoid_force_reactive/*_${CKPT_RUN}-r* 2>/dev/null | sort | tail -1 || true)
  if [[ -n "${CKPT_IT:-}" ]]; then C=$D/model_${CKPT_IT}.pt; else C=$D/model_$(ls $D | grep -E "^model_[0-9]+\.pt$" | sed "s/model_//;s/\.pt//" | sort -n | tail -1).pt; fi
  ARGS="--ckpt $PWD/$C $ARGS"
fi
echo "[$(date)] $(hostname) ARGS=$ARGS"
python -u eval/sphere_sweep.py $ARGS
echo "[$(date)] done"
