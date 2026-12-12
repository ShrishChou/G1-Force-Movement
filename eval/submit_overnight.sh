#!/bin/bash
# Overnight evaluation (EXPERIMENT_LOG §12), one job per walker per evaluation (QOS submit limit):
# A object matrix (development suite), B velocity tracking, C feedforward ablation, D changing loads.
# Seed 0 of each walker; walkers still training are evaluated after their job (afterok).
set -euo pipefail
cd "$HOME/G1-Force-Movement"
V=$HOME/orcd/scratch/G1FM/tasks/overnight
L=eval_out/overnight/cmds
mkdir -p $L
OR="CARRY_HAND_ORIENT=1,CARRY_PALM_TORQUE_MAX=3,"
WALKERS=(
  "orig wr3-bal-seed0 - -"
  "B4 orient-bal-seed0 $OR -"
  "B5 velo-bal-seed0 $OR -"
  "C mech-bal-seed0 $OR ${JOB_C:--}"
  "C1 c1-bal-seed0 $OR ${JOB_C1:--}"
  "T0 t0-bal-seed0 ${OR}CARRY_MOTOR_LIMIT=1, ${JOB_T0:--}"
  "T1 t1-bal-seed0 ${OR}CARRY_MOTOR_LIMIT=1, ${JOB_T1:--}"
  "H0 h0-bal-seed0 ${OR}CARRY_MOTOR_LIMIT=1,CARRY_INTERACTION_HISTORY=1, ${JOB_H0:--}"
)
DEV="box tray pole trolley bucket sled"
SPEEDS="0 0.1 0.2 0.3 0.4 0.5 0.7 1.0"
ALLCMD="0;45;90;135;180;225;270;315"
sub() {  # name dep env run cmdfile
  local dep=""; [[ "$2" != "-" ]] && dep="-d afterok:$2"
  sbatch --parsable $dep -J "$1" --export=ALL,$3CARRY_PALM_BALANCE=1,CKPT_RUN=$4,CMDS=$5 eval/seq.sbatch
}
for w in "${WALKERS[@]}"; do
  read -r nm run extra dep <<< "$w"; [[ "$extra" == "-" ]] && extra=""
  ids=""
  if [[ "$nm" =~ ^(orig|B4|B5|C|C1|T1)$ ]]; then
    f=$L/A_$nm.txt; : > $f
    for t in $DEV; do echo "eval/tasks_sim.py --task $t --n-env 48 --out eval_out/overnight/A/$nm --modes field;known;measured;blind --video-dir $V/A/$nm --video-envs 0;5;10;15" >> $f; done
    ids+=" A:$(sub g1fm-A-$nm $dep "$extra" $run $f)"
  fi
  if [[ "$nm" =~ ^(orig|B4|B5|C1|T0|T1)$ ]]; then
    f=$L/B_$nm.txt; : > $f
    for s in $SPEEDS; do echo "eval/wrench_sweep.py --out eval_out/overnight/B/$nm/v$s --mode walk --ff 1 --obs 1 --delay 0 --trials 1 --mags=0;10;20;30 --els=0 --az-step 90 --cmd-dirs=$ALLCMD --cmd-speed $s" >> $f; done
    ids+=" B:$(sub g1fm-B-$nm $dep "$extra" $run $f)"
  fi
  if [[ "$nm" =~ ^(orig|B4)$ ]]; then
    f=$L/C_$nm.txt; : > $f
    for t in pole trolley bucket sled tray; do echo "eval/tasks_sim.py --task $t --out eval_out/overnight/C/$nm --modes ff0;ff1;ff2;ff3;ff4;ff5" >> $f; done
    ids+=" C:$(sub g1fm-C-$nm $dep "$extra" $run $f)"
  fi
  f=$L/D_$nm.txt; echo "eval/change_sweep.py --out eval_out/overnight/D/$nm --trials 4" > $f
  ids+=" D:$(sub g1fm-D-$nm $dep "$extra" $run $f)"
  echo "$nm:$ids"
done
