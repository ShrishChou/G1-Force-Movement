#!/bin/bash
# One stage of the baseline pipeline (Part B). Auto-resumes: on the 6 h cap (USR1 5 min
# before) or on preemption the job requeues itself, and run_segment.py continues from the
# newest checkpoint as segment <run>-r<k>.
#
#   STAGE=s2 SEED=0 RUN=bl-s2-seed0 TOTAL=25000 PARENT_DIR=... PARENT_CKPT=... sbatch baselines/train.sbatch
#SBATCH -J g1fm-bl
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -uo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
export MUJOCO_GL=egl
export WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=${RUN}

requeue() { echo "[$(date)] USR1: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap requeue USR1

echo "[$(date)] host=$(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} git=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(--stage "$STAGE" --seed "$SEED" --run "$RUN" --total "$TOTAL")
[[ -n "${PARENT_DIR:-}" ]] && ARGS+=(--parent-dir "$PARENT_DIR" --parent-ckpt "${PARENT_CKPT:-}")
python baselines/run_segment.py "${ARGS[@]}" &
wait $!
rc=$?
echo "[$(date)] exit rc=$rc"
exit $rc
