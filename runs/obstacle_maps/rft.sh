#!/usr/bin/env bash
# bash runs/obstacle_maps/rft.sh ARM SEED: closed-loop RFT of om_pre_<ARM>_s<SEED>, identical to runs/floorplan/rft.sh
# (paper RFT recipe, STEPS only) with the data-derived map bank instead of the plan. Output
# experiments/stars_ma/runs/om_rft_<ARM>_s<SEED> (+ DONE).
set -euo pipefail
cd /scratch/09865/mmunje/stars-obstmaps
arm=$1; seed=$2; shift 2
R=experiments/stars_ma/runs
run=$R/om_rft_${arm}_s$seed
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
INIT=$R/om_pre_${arm}_s$seed/checkpoints/best.pt RUN=$run bash runs/obstacle_maps/rft_base.sh $seed tsg \
  --config configs/stars_ma/steps.yaml --walk-maps experiments/obstmaps/$arm/bank.pt "$@" 2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
