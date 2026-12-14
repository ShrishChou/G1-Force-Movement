#!/bin/bash
# EXPERIMENT_LOG §16: the four fixed benchmarks + capability sweeps for one walker seed, two jobs (bench, matrix).
#   bash eval/submit_r7_eval.sh <LABEL> <seed> <ckpt run name> "<walker env, comma separated>" [dependency jobid]
# bench job: capability base / orient / fbyaw (individual speed, hand, palm normal + finger, yaw, survival, combined),
#            B1 wrench_sweep (eval_out/bench/F), B2 change_sweep (eval_out/bench/D), B4 realism (exact, noise 3 N,
#            delay 40 ms, bias 5 N with torque noise 0.1, combined with torque noise 0.1: wrench_sweep + pole + bucket).
# matrix job: B3, all 12 objects, field / uni / blind, matched videos (envs 0;5;10;15) on scratch.
set -euo pipefail
cd "$HOME/G1-Force-Movement"
L=$1; S=$2; RUN=$3; WENV=$4; DEP=${5:-}
l=$(echo "$L" | tr 'A-Z' 'a-z')
C=eval_out/r7/cmds; mkdir -p $C
B=$C/${L}_s${S}_bench.txt; M=$C/${L}_s${S}_matrix.txt
CAP=eval_out/r7/cap/$L/seed$S; SEN=eval_out/r7/sense/$L/seed$S
WS="--mode walk --ff 1 --obs 1 --delay 0"
cat > $B <<EOT
eval/capability_sweep.py --out $CAP --set base --speeds 0,0.3,0.5,1.0 --mags 0,10,20,30
eval/capability_sweep.py --out $CAP --set orient
eval/capability_sweep.py --out $CAP --set base --speeds 0.3,0.5,1.0 --mags 0,10,20 --vel-fb 1.0:0.5:0.3 --yaw-fb 2.0:0.5 --tag fbyaw
eval/wrench_sweep.py --out eval_out/bench/F/$l/seed$S $WS --trials 2 --mags=0;10;20;30;45 --els=-30;0;30 --cmd-dirs=0;45;90;135;180;225;270;315
eval/change_sweep.py --out eval_out/bench/D/$l/seed$S --trials 4
EOT
for cond in "exact:" "noise3:CARRY_FORCE_OBS_NOISE=3:0:0:1" "delay40:CARRY_FORCE_OBS_NOISE=0:0:2:1" \
            "bias5_tq01:CARRY_TORQUE_NOISE_SCALE=0.1 CARRY_FORCE_OBS_NOISE=0:5:0:1" \
            "combined_tq01:CARRY_TORQUE_NOISE_SCALE=0.1 CARRY_FORCE_OBS_NOISE=3:5:4:0"; do
  n=${cond%%:*}; e=${cond#*:}; [[ -n "$e" ]] && e="$e "
  echo "${e}eval/wrench_sweep.py --out $SEN/$n $WS --trials 1 --mags=0;10;20;30 --els=-30;0;30 --cmd-dirs=0;45;90;135;180;225;270;315" >> $B
  echo "${e}eval/tasks_sim.py --task pole --out $SEN/$n --modes uni" >> $B
  echo "${e}eval/tasks_sim.py --task bucket --out $SEN/$n --modes uni" >> $B
done
: > $M
for t in box water drop tray pole trolley trolley_swivel sled collab bucket wheelbarrow sidecart; do
  echo "eval/tasks_sim.py --task $t --n-env 48 --out eval_out/matrix/$L/seed$S --modes field;uni;blind --video-dir $HOME/orcd/scratch/G1FM/tasks/matrix/$L/$t --video-envs 0;5;10;15" >> $M
done
K=$C/${L}_s${S}_calib.txt; : > $K                # calibrated difficulty benchmark (§16), same physics for every walker
for t in box water drop tray pole trolley trolley_swivel sled collab bucket wheelbarrow sidecart; do
  echo "TASK_CASTER_MODEL=frictionless TASK_LEVEL_TABLE=analysis/results/objects/calibrated_levels.json eval/tasks_sim.py --task $t --n-env 48 --out eval_out/calib/$L/seed$S --modes field;uni --video-dir $HOME/orcd/scratch/G1FM/tasks/calib/$L/$t --video-envs 0;5;10;15" >> $K
done
D=(); [[ -n "$DEP" ]] && D=(-d afterok:$DEP)
E="ALL,CARRY_HAND_ORIENT=1,CARRY_PALM_TORQUE_MAX=3,CARRY_MOTOR_LIMIT=1,CARRY_PALM_BALANCE=1,CKPT_RUN=$RUN${WENV:+,$WENV}"
jb=skipped; [[ "${BENCH:-1}" == "1" ]] && jb=$(sbatch --parsable -G 1 --nice=${NICE:-0} "${D[@]}" -J g1fm-B-$L-$S -t 04:00:00 --export=$E,CMDS=$B eval/seq.sbatch)
jm=skipped; [[ "${MATRIX:-1}" == "1" ]] && jm=$(sbatch --parsable -G 1 --nice=${NICE:-100} "${D[@]}" -J g1fm-M-$L-$S -t 04:00:00 --export=$E,CMDS=$M eval/seq.sbatch)
jc=skipped; [[ "${CALIB:-1}" == "1" ]] && jc=$(sbatch --parsable -G 1 --nice=${NICE:-100} "${D[@]}" -J g1fm-K-$L-$S -t 04:00:00 --export=$E,CMDS=$K eval/seq.sbatch)
echo "$L seed$S bench $jb matrix $jm calib $jc"
