#!/bin/bash
# Post-training evaluation chain for one uncapped seed (runs inside small CPU SLURM jobs).
#   stage A (after training): VAL over every 1000-it checkpoint + MILE (with videos) on the final checkpoint,
#                             then queue stage B to run after VAL finishes.
#   stage B (after VAL):      select the checkpoint on VAL (analysis/select_ckpt.py), MILE (with videos) on it.
# Usage: bash baselines/post_seed.sh A <seed> | bash baselines/post_seed.sh B <seed>
set -uo pipefail
cd "$HOME/G1-Force-Movement"
source .venv/bin/activate
S=$2
VIDS="m2_walk_d0,m4_walk_d0,m2_walk_d1,m0_walk_d0,push20_back_m2_walk,grid_x0.35_z0.35_m2_walk"
COMMON=(--run-pattern 'unc-s2-seed{seed}' --extra-env CARRY_UNCAPPED=1 --seeds "$S")
if [[ "$1" == "A" ]]; then
  out=$(python baselines/submit_partc.py --tag val_unc --h9 --stride 1000 --groups VAL "${COMMON[@]}")
  echo "$out"
  vj=$(echo "$out" | awk '/^ev-val_unc/ {print $2}' | tail -1)
  python baselines/submit_partc.py --tag mile_unc_final --iter 16000 --groups MILE "${COMMON[@]}" \
      --extra "--video-conds $VIDS --video-envs 0,1,2,3 --video-tag new-s$S-final"
  sbatch --parsable -p mit_normal -c 1 --mem=4G -t 00:20:00 -J post-B-s$S --dependency=afterok:$vj \
      -o baselines/slurm_logs/%x-%j.out --wrap "bash $HOME/G1-Force-Movement/baselines/post_seed.sh B $S"
else
  python analysis/select_ckpt.py eval_out/partc/val_unc
  it=$(python -c "import json;print(json.load(open('eval_out/partc/val_unc/selected.json'))['seed$S']['global_iter'])")
  python baselines/submit_partc.py --tag mile_unc_sel --iter $((it - 1)) --groups MILE "${COMMON[@]}" \
      --extra "--video-conds $VIDS --video-envs 0,1,2,3 --video-tag new-s$S-sel-it$it"
fi
