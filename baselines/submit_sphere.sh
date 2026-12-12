#!/bin/bash
# Full-sphere ramp-to-failure maps (eval/sphere_sweep.py, EXPERIMENT_LOG §8.7) for every Stage-1 walker:
# s2w (old curriculum), wr3 balance, wr3 control, and the learning-rate tests. Each waits for its training job.
# Usage: bash baselines/submit_sphere.sh [skip...]   (names to skip, e.g. wr3-bal-seed0 if already submitted)
set -euo pipefail
cd "$HOME/G1-Force-Movement"
SKIP=" $* "
sub() {  # run-name  outdir  balance  [dependency job]
  local run=$1 out=$2 bal=$3 dep=${4:-}
  [[ "$SKIP" == *" $run "* ]] && return
  local d=""; [[ -n "$dep" ]] && squeue -h -j "$dep" 2>/dev/null | grep -q . && d="-d afterok:$dep"
  local j; j=$(sbatch --parsable $d -J g1fm-sph-$run --export=ALL,CARRY_PALM_BALANCE=$bal,CKPT_RUN=$run,ARGS="--out $out" eval/sphere.sbatch)
  echo "$run -> $j${dep:+ (after $dep)}"
}
for s in 0 1 2; do
  sub wr2-s2w-seed$s eval_out/sphere/s2w/seed$s 0
  sub wr3-bal-seed$s eval_out/sphere/wr3_bal/seed$s 1
done
CTL=(32450149 32450153 32450157)
for s in 0 1 2; do sub wr3-ctl-seed$s eval_out/sphere/wr3_ctl/seed$s 0 ${CTL[$s]}; done
sub lrk-bal-seed0 eval_out/sphere/lrk_bal/seed0 1 32474386
sub lrk-bal-seed2 eval_out/sphere/lrk_bal/seed2 1 32474390
sub lrf-bal-seed0 eval_out/sphere/lrf_bal/seed0 1 32474393
sub lrf-bal-seed2 eval_out/sphere/lrf_bal/seed2 1 32474399
