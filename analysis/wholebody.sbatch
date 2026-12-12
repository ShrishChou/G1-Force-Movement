#!/bin/bash
# Whole-body static hand-force limits (analysis/wholebody_force_limits.py), CPU only. ARGS passes options.
#SBATCH -J g1fm-wbl
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -euo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[$(date)] $(hostname) ARGS=${ARGS:-}"
python -u analysis/wholebody_force_limits.py --workers ${SLURM_CPUS_PER_TASK} ${ARGS:-}
echo "[$(date)] done"
