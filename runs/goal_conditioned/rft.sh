#!/usr/bin/env bash
# bash runs/goal_conditioned/rft.sh NAME SEED [extra train_stars_ma flags]: STREAM † RFT, exactly runs/paper_runs/rft.sh
# (tsg). NAME = an ablation (init gc_pre_<NAME>_s<SEED>; frozen keeps the encoder frozen) or a speed variant on the
# STREAM † stage A ep_tsg_pre4_s<SEED>: prog = progress weight 3 (instead of 1), gbh = --goal-beyond-horizon in RFT.
# Output experiments/stars_ma/runs/gc_rft_<NAME>_s<SEED> (+ DONE).
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
name=$1; seed=$2; shift 2
R=experiments/stars_ma/runs
case $name in
  prog) init=$R/ep_tsg_pre4_s$seed/checkpoints/best.pt; extra=(--rft-speed-weight 3.0) ;;
  gbh)  init=$R/ep_tsg_pre4_s$seed/checkpoints/best.pt; extra=(--goal-beyond-horizon) ;;
  frozen) init=$R/gc_pre_frozen_s$seed/checkpoints/best.pt; extra=(--freeze-init-encoder) ;;
  *) init=$R/gc_pre_${name}_s$seed/checkpoints/best.pt; extra=() ;;
esac
init=${GC_INIT:-$init}; run=${GC_RUN:-$R/gc_rft_${name}_s$seed}
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
INIT=$init RUN=$run bash runs/paper_runs/rft.sh $seed tsg "${extra[@]}" "$@" 2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
