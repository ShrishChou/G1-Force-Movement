#!/bin/bash
# H4/H5: 1500-it finetunes from the force-aware walker's 8000-it checkpoint (model_8000 of segment 0).
#   bash baselines/submit_finetunes.sh <seed> [<seed> ...]
cd "$HOME/G1-Force-Movement"
for s in "$@"; do
  d=$(ls -d logs/rsl_rl/humanoid_force_reactive/*_bl-s2-seed$s 2>/dev/null | head -1)
  if [[ -z "$d" || ! -f "$d/model_8000.pt" ]]; then echo "seed $s: model_8000.pt not there yet"; continue; fi
  for c in ctrl true expected; do
    STAGE=ft_$c SEED=$s RUN=bl-ft-$c-seed$s TOTAL=1500 PARENT_DIR=$d PARENT_CKPT=model_8000.pt \
      sbatch --parsable -p mit_normal_gpu,mit_preemptable -t 01:00:00 -J bl-ft-$c-s$s baselines/train.sbatch
  done
done
