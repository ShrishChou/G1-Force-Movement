#!/bin/bash
# Learning-rate tests (EXPERIMENT_LOG §8.6): continue the finished balance-model walkers (wr3-bal seeds 0, 2) for
# 3000 it with (k) desired KL 0.03 or (f) fixed LR 1e-4 + std floor 0.15; the curriculum starts from where each run
# ended. Walk + all-directions sweeps chained.
set -euo pipefail
cd "$HOME/G1-Force-Movement"
L=logs/rsl_rl/humanoid_force_reactive
declare -A PAR=([0]=$L/2026-12-09_18-54-46_wr3-bal-seed0 [2]=$L/2026-12-09_18-57-35_wr3-bal-seed2)
ALLCMD="0;45;90;135;180;225;270;315"
for v in k f; do
  for s in 0 2; do
    RUN=lr$v-bal-seed$s
    [[ -e $L/$RUN.palm_state.json ]] || cp $L/wr3-bal-seed$s.palm_state.json $L/$RUN.palm_state.json
    T=$(STAGE=s2w2$v SEED=$s RUN=$RUN TOTAL=3000 PARENT_DIR=${PAR[$s]} PARENT_CKPT=model_11999.pt \
        sbatch --parsable -J g1fm-lr$v-$s -p mit_normal_gpu,mit_preemptable baselines/train.sbatch)
    echo "train $RUN: $T"
    E=$(sbatch --parsable -d afterok:$T -J g1fm-lr$v${s}walk \
        --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/lr${v}_bal/seed$s --mode walk --ff 1 --obs 1 --delay 0 --mags=0;10;20;30;45;60;80 --els=-60;-30;0;30;60" \
        eval/wrench.sbatch)
    O=$(sbatch --parsable -d afterok:$T -J g1fm-lr$v${s}omni \
        --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/lr${v}_bal_omni/seed$s --mode walk --ff 1 --obs 1 --delay 0 --trials 2 --mags=0;10;20;30;45 --els=-30;0;30 --cmd-dirs=$ALLCMD" \
        eval/wrench.sbatch)
    echo "  sweeps walk $E omni $O"
  done
done
