#!/bin/bash
#SBATCH -J g1fm-falls
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -eo pipefail
cd "$HOME/G1-Force-Movement"; source .venv/bin/activate
export MUJOCO_GL=egl WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID}
echo "[$(date)] $(hostname) ARGS=$ARGS"
python -u eval/fall_diag.py $ARGS
