#!/bin/bash
# Bottleneck tests (EXPERIMENT_LOG §8.8).
#  1. Fall budget in the training distribution (eval/fall_budget.py): balance seeds 0, 2 (+ seed 0 without pushes),
#     control seed 0 once trained.
#  2. Short training tests from the finished balance walker seed 0 (3000 it, desired KL 0.03; matched control =
#     lrk-bal-seed0): s2w2r relative-hand constraint with loose absolute targets, s2w2p posture tolerances x3.
#     Each chained to the walk sweep, the all-directions sweep and the full-sphere map.
set -euo pipefail
cd "$HOME/G1-Force-Movement"
L=logs/rsl_rl/humanoid_force_reactive
ALLCMD="0;45;90;135;180;225;270;315"
fb() {  # run balance out [extra] [dependency]
  local d=""; [[ -n "${5:-}" ]] && d="-d afterok:$5"
  sbatch --parsable $d -J g1fm-budget-$1${4:+-nopush} --export=ALL,CKPT_RUN=$1,ARGS="--out $3 --balance $2 ${4:-}" eval/fall_budget.sbatch
}
echo "budget bal0 $(fb wr3-bal-seed0 1 eval_out/fall_budget/wr3_bal_seed0)"
echo "budget bal2 $(fb wr3-bal-seed2 1 eval_out/fall_budget/wr3_bal_seed2)"
echo "budget bal0 no push $(fb wr3-bal-seed0 1 eval_out/fall_budget/wr3_bal_seed0_nopush --no-push)"
echo "budget ctl0 $(fb wr3-ctl-seed0 0 eval_out/fall_budget/wr3_ctl_seed0 '' 32450149)"
PAR=$L/2026-12-09_18-54-46_wr3-bal-seed0
for v in r p; do
  RUN=${v}x-bal-seed0
  [[ -e $L/$RUN.palm_state.json ]] || cp $L/wr3-bal-seed0.palm_state.json $L/$RUN.palm_state.json
  T=$(STAGE=s2w2$v SEED=0 RUN=$RUN TOTAL=3000 PARENT_DIR=$PAR PARENT_CKPT=model_11999.pt \
      sbatch --parsable -J g1fm-${v}x-0 -p mit_normal_gpu,mit_preemptable baselines/train.sbatch)
  E=$(sbatch --parsable -d afterok:$T -J g1fm-${v}x0walk \
      --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/${v}x_bal/seed0 --mode walk --ff 1 --obs 1 --delay 0 --mags=0;10;20;30;45;60;80 --els=-60;-30;0;30;60" \
      eval/wrench.sbatch)
  O=$(sbatch --parsable -d afterok:$T -J g1fm-${v}x0omni \
      --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN,ARGS="--out eval_out/wrench/${v}x_bal_omni/seed0 --mode walk --ff 1 --obs 1 --delay 0 --trials 2 --mags=0;10;20;30;45 --els=-30;0;30 --cmd-dirs=$ALLCMD" \
      eval/wrench.sbatch)
  S=$(sbatch --parsable -d afterok:$T -J g1fm-sph-$RUN --export=ALL,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN,ARGS="--out eval_out/sphere/${v}x_bal/seed0" eval/sphere.sbatch)
  echo "train $RUN: $T  (walk $E, omni $O, sphere $S)"
done
