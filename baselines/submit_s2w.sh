#!/bin/bash
# Oracle palm-wrench walkers (EXPERIMENT_LOG §8): 3 seeds of stage s2w + dependent palm-force sweeps.
set -euo pipefail
cd "$HOME/G1-Force-Movement"
L=logs/rsl_rl/humanoid_force_reactive
declare -A PAR=([0]=$L/2026-12-08_23-26-12_unc-s2-seed0 [1]=$L/2026-12-08_23-26-12_unc-s2-seed1 [2]=$L/2026-12-08_23-29-49_unc-s2-seed2)
TOTAL=${TOTAL:-12000}
VID=$HOME/orcd/scratch/G1FM/wrench_s2w
for s in 0 1 2; do
  RUN=wr2-s2w-seed$s
  T=$(STAGE=s2w SEED=$s RUN=$RUN TOTAL=$TOTAL PARENT_DIR=${PAR[$s]} PARENT_CKPT=model_4000.pt \
      sbatch --parsable -J g1fm-s2w-$s -p mit_normal_gpu,mit_preemptable baselines/train.sbatch)
  echo "train $RUN: $T"
  for cfg in "walk 0" "stand 0" "walk 1"; do
    set -- $cfg
    V=""; [[ $s == 0 && $1 == walk && $2 == 0 ]] && V="--video-dir $VID --video-mag 30 --tag s2w-s$s"
    E=$(sbatch --parsable -d afterok:$T -J g1fm-wr-w$s$1d$2 \
        --export=ALL,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/s2w/seed$s --mode $1 --ff 1 --obs 1 --delay $2 --mags=0;10;20;30;45;60;80 --els=-60;-30;0;30;60 $V" \
        eval/wrench.sbatch)
    echo "  sweep $1 delay$2: $E"
  done
done
