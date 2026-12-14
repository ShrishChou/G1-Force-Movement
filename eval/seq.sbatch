#!/bin/bash
# Runs the evaluation commands listed in $CMDS (one per line: "<script> <args>") for one walker (CKPT_RUN), in order;
# --ckpt is added to each. A failing command is logged and the rest still run. (Keeps the job count under the QOS
# submit limit: EXPERIMENT_LOG §12.)
#SBATCH -J g1fm-seq
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o baselines/slurm_logs/%x-%j.out
set -uo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
export MUJOCO_GL=egl
export WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${SLURM_JOB_ID:-local}
D=$(ls -d logs/rsl_rl/humanoid_force_reactive/*_${CKPT_RUN} logs/rsl_rl/humanoid_force_reactive/*_${CKPT_RUN}-r* 2>/dev/null | sort | tail -1 || true)
C=$D/model_$(ls $D | grep -E "^model_[0-9]+\.pt$" | sed "s/model_//;s/\.pt//" | sort -n | tail -1).pt
echo "[$(date)] $(hostname) walker $CKPT_RUN ckpt $C"
while IFS= read -r line; do
  [[ -z "$line" ]] && continue
  pre=()                                    # optional leading KEY=VAL settings for this line only (§16)
  while [[ "${line%% *}" =~ ^[A-Z_][A-Z0-9_]*= ]]; do pre+=("${line%% *}"); line=${line#* }; done
  script=${line%% *}; args=${line#* }
  echo "[$(date)] >>> ${pre[*]} $script $args"
  env "${pre[@]}" python -u $script --ckpt "$PWD/$C" $args || echo "[$(date)] FAILED: ${pre[*]} $script $args"
done < "$CMDS"
echo "[$(date)] done"
