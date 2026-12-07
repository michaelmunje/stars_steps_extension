#!/usr/bin/env bash
# bash runs/model_fixes/ft.sh NAME SEED [extra train args]: short RFT fine-tune of STREAM † (ep_rft_tsg_s<SEED>) with
# exactly the recipe of the walkability control wm_ft_nomap_s<SEED> (runs/walkability/ft.sh: runs/paper_runs/rft.sh, 4
# datasets, LR 5e-5, 300 batches/epoch, closed-loop val selection, RFT seed 42, 6 epochs, 12-step rollouts from the
# start) plus ONE change given as extra args. Output experiments/stars_ma/runs/mf_<NAME>_s<SEED> (+ DONE). Resumable.
set -euo pipefail
cd /scratch/09865/mmunje/stars-fixes
name=$1; seed=$2; shift 2
R=experiments/stars_ma/runs; run=$R/mf_${name}_s$seed
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
INIT=${INIT:-$R/ep_rft_tsg_s$seed/checkpoints/best.pt} RUN=$run bash runs/model_fixes/rft.sh $seed tsg \
  --epochs 6 --rft-start-steps 12 --rft-ramp-epochs 0 "$@" 2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
