#!/bin/bash
# Part C eval job: CKPT, GROUP, OUT (+ EXTRA args) -> eval/baseline_eval.py
#SBATCH -J g1fm-eval
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -euo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
export MUJOCO_GL=egl
export WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID:-local}
echo "[$(date)] $(hostname) CKPT=$CKPT GROUP=$GROUP OUT=$OUT EXTRA=${EXTRA:-}"
python eval/baseline_eval.py --ckpt "$CKPT" --group "$GROUP" --out "$OUT" ${EXTRA:-}
echo "[$(date)] done"
