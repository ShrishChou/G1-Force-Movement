#!/bin/bash
# Second Stage-1 run (EXPERIMENT_LOG §8.6): 3 seeds with the balance model (stage s2w2) and 3 without (s2w2c), both
# warm-started from the final s2w walkers, plus dependent palm-force sweeps (walk, stand, all walking directions).
set -euo pipefail
cd "$HOME/G1-Force-Movement"
L=logs/rsl_rl/humanoid_force_reactive
declare -A PAR=([0]=$L/2026-12-09_12-57-06_wr2-s2w-seed0 [1]=$L/2026-12-09_12-57-10_wr2-s2w-seed1 [2]=$L/2026-12-09_12-58-08_wr2-s2w-seed2)
TOTAL=${TOTAL:-12000}
VID=$HOME/orcd/scratch/G1FM/wrench_s2w2
ALLCMD="0;45;90;135;180;225;270;315"
for arm in bal ctl; do
  if [[ $arm == bal ]]; then STAGE=s2w2; BAL=1; else STAGE=s2w2c; BAL=0; fi
  for s in 0 1 2; do
    RUN=wr3-$arm-seed$s
    T=$(STAGE=$STAGE SEED=$s RUN=$RUN TOTAL=$TOTAL PARENT_DIR=${PAR[$s]} PARENT_CKPT=model_11999.pt \
        sbatch --parsable -J g1fm-$arm-$s -p mit_normal_gpu,mit_preemptable baselines/train.sbatch)
    echo "train $RUN: $T"
    for mode in walk stand; do
      V=""; [[ $s == 0 && $mode == walk ]] && V="--video-dir $VID --video-mag 30 --tag $arm-s$s"
      E=$(sbatch --parsable -d afterok:$T -J g1fm-wr3-$arm$s$mode \
          --export=ALL,CARRY_PALM_BALANCE=$BAL,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/wr3_$arm/seed$s --mode $mode --ff 1 --obs 1 --delay 0 --mags=0;10;20;30;45;60;80 --els=-60;-30;0;30;60 $V" \
          eval/wrench.sbatch)
      echo "  sweep $mode: $E"
    done
    E=$(sbatch --parsable -d afterok:$T -J g1fm-wr3-$arm${s}omni \
        --export=ALL,CARRY_PALM_BALANCE=$BAL,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/wr3_${arm}_omni/seed$s --mode walk --ff 1 --obs 1 --delay 0 --trials 2 --mags=0;10;20;30;45 --els=-30;0;30 --cmd-dirs=$ALLCMD" \
        eval/wrench.sbatch)
    echo "  sweep omni: $E"
  done
done
