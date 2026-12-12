#!/bin/bash
# Fall budget in the training distribution (eval/fall_budget.py). CKPT_RUN=<run> -> newest checkpoint of its latest
# segment and logs/.../<run>.palm_state.json; ARGS = remaining arguments (--out, --balance, --no-push, ...).
#SBATCH -J g1fm-budget
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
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
python -u eval/fall_budget.py --ckpt $PWD/$C --state $L/${CKPT_RUN}.palm_state.json $ARGS
echo "[$(date)] done"
