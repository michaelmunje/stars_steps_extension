#!/usr/bin/env bash
# bash runs/floorplan/rft.sh ARM SEED: closed-loop RFT of fp_pre_<ARM>_s<SEED>, exactly runs/paper_runs/rft.sh (12 epochs
# x 300 batches, LR 5e-5, 12-step rollouts with curriculum 4 -> 12, progress 1, closed-loop val selection, RFT seed 42)
# with the data set to STEPS only; ARM=map also reads the floor-plan patch in every rollout step (recomputed from the
# rolled-out positions). Output experiments/stars_ma/runs/fp_rft_<ARM>_s<SEED> (+ DONE).
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
arm=$1; seed=$2; shift 2
R=experiments/stars_ma/runs
map=(); [ $arm == map ] && map=(--walk-maps experiments/floorplan/plan_bank.pt)
run=$R/fp_rft_${arm}_s$seed
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
INIT=$R/fp_pre_${arm}_s$seed/checkpoints/best.pt RUN=$run bash runs/paper_runs/rft.sh $seed tsg \
  --config configs/stars_ma/steps.yaml "${map[@]}" "$@" 2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
