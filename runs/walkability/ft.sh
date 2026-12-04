#!/usr/bin/env bash
# bash runs/walkability/ft.sh SEED VARIANT [extra args]: short RFT fine-tune of STREAM † (ep_rft_tsg_s<SEED>) with the
# runs/paper_runs/rft.sh recipe (4 datasets, LR 5e-5, 300 batches/epoch, closed-loop val selection, RFT seed 42) but
# 6 epochs and 12-step rollouts from the start (the init is already RFT-trained, no 4 -> 12 curriculum).
#   VARIANT map   : + walkability rays (--walk-maps experiments/walkability/train_bank.pt), zero-initialised
#   VARIANT nomap : identical fine-tune without maps (control for the extra RFT epochs)
# Output experiments/stars_ma/runs/wm_ft_<VARIANT>_s<SEED>. Resumable.
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
seed=$1; v=$2; shift 2
extra=""; [ "$v" = map ] && extra="--walk-maps experiments/walkability/train_bank.pt"
INIT=experiments/stars_ma/runs/ep_rft_tsg_s$seed/checkpoints/best.pt RUN=experiments/stars_ma/runs/wm_ft_${v}_s$seed \
  bash runs/paper_runs/rft.sh $seed tsg --epochs 6 --rft-start-steps 12 --rft-ramp-epochs 0 $extra "$@"
