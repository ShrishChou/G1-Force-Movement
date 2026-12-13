#!/bin/bash
# Permanent object matrix (benchmark 3, EXPERIMENT_LOG §13-14): walker x seed x all 12 objects, 48 episodes per object
# and mode (4 loads x 4 paths x 3 trials). Modes: field (static load prescribed, object parked away), uni (real object,
# universal compensation: static load + 25 % of the measured dynamic part), blind. Same physics, seeds and settings
# for every walker. Usage: bash eval/submit_matrix.sh WALKER[:SEED] ...   (default seeds 0 and 2); OUT=eval_out/matrix
set -euo pipefail
cd "$HOME/G1-Force-Movement"
OUT=${OUT:-eval_out/matrix}
V=$HOME/orcd/scratch/G1FM/tasks/matrix
L=$OUT/cmds; mkdir -p $L
OR="CARRY_HAND_ORIENT=1,CARRY_PALM_TORQUE_MAX=3,"
ML="${OR}CARRY_MOTOR_LIMIT=1,"
declare -A RUN=( [orig]=wr3 [B4]=orient [B5]=velo [C]=mech [C1]=c1 [T0]=t0 [T1]=t1 [H0]=h0 [N0]=n0 [N1]=n1
                 [G0c]=g0c [W1]=w1 [W2]=w2 [W3]=w3 [M1]=m1 [G2]=g2 [N0t]=tn0 [N1t]=tn1 [N1at]=tn1a
                 [R0]=r0 [R1]=r1 [R2e]=r2e [R2n]=r2n [R3]=r3 [R4]=r4 [R6]=r6 [R6g]=r6g )
declare -A ENV=( [orig]="" [B4]=$OR [B5]=$OR [C]=$OR [C1]=$OR [T0]=$ML [T1]=$ML [H0]="${ML}CARRY_INTERACTION_HISTORY=1,"
                 [N0]="${ML}CARRY_FORCE_OBS_NOISE=3:5:4," [N1]="${ML}CARRY_FORCE_OBS_ACTOR=0,CARRY_PALM_WRENCH_FF=0,"
                 [G0c]=$ML [W1]="${ML}CARRY_NET_WRENCH=1," [W2]=$ML [W3]="${ML}CARRY_NET_WRENCH=1," [M1]=$ML [G2]=$ML
                 [N0t]="${ML}CARRY_FORCE_OBS_NOISE=3:5:4," [N1t]="${ML}CARRY_FORCE_OBS_ACTOR=0,CARRY_PALM_WRENCH_FF=0,"
                 [N1at]="${ML}CARRY_FORCE_OBS_ACTOR=0,"
                 [R0]=$ML [R1]="${ML}CARRY_NET_WRENCH=1," [R2e]="${ML}CARRY_ACTOR_LINVEL=exact,"
                 [R2n]="${ML}CARRY_ACTOR_LINVEL=noisy," [R3]="${ML}CARRY_ARM_IK=full," [R4]="${ML}CARRY_ARM_IK=residual,"
                 [R6]="${ML}CARRY_ARM_ACTION_CLIP=4," [R6g]="${ML}CARRY_ARM_ACTION_CLIP=4," )
TASKS="box water drop tray pole trolley trolley_swivel sled collab bucket wheelbarrow sidecart"
for item in "$@"; do
  w=${item%%:*}; seeds="0 2"; [[ "$item" == *:* ]] && seeds=${item#*:}
  [[ -z "${RUN[$w]+x}" ]] && { echo "unknown walker $w"; continue; }
  for sd in $seeds; do
    f=$L/${w}_s$sd.txt; : > $f
    for t in $TASKS; do
      [[ -f $OUT/$w/seed$sd/tasks_$t.json ]] && continue
      vid=""; [[ $sd == 0 ]] && vid="--video-dir $V/$w/$t --video-envs 0;5;10;15"
      echo "eval/tasks_sim.py --task $t --n-env 48 --out $OUT/$w/seed$sd --modes field;uni;blind $vid" >> $f
    done
    [[ -s $f ]] || { echo "$w seed$sd: complete"; continue; }
    dep=""; [[ -n "${DEP:-}" ]] && dep="-d afterok:$DEP"
    j=$(sbatch --parsable $dep --nice=${NICE:-0} -J g1fm-M-$w-$sd --export=ALL,${ENV[$w]}CARRY_PALM_BALANCE=1,CKPT_RUN=${RUN[$w]}-bal-seed$sd,CMDS=$f eval/seq.sbatch)
    echo "$w seed$sd: $j ($(wc -l < $f) objects)"
  done
done
