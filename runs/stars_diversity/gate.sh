#!/usr/bin/env bash
# bash runs/stars_diversity/gate.sh <seed> [pretrain|fold]: mixture-of-experts gate for seed <seed>. Features: the shared
# stage-A model det_s<seed>'s decoder context (agent + scene mean; never trained on ETH/UCY).
#   pretrain: CE to the best expert on the 4 datasets' val splits, with the pre-LOSO experts -> gates/moe_s<seed>.pt
#   fold:     refit per ETH/UCY fold on the fold's val split with that fold's LOSO experts -> gates/moe_s<seed>_<fold>.pt
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
S=$1; W=${2:-pretrain}
G=experiments/forecast_bench/diversity/gates; mkdir -p $G
BASE=experiments/stars_diversity/runs/det_s$S/checkpoints/best.pt
if [ $W = pretrain ]; then
  E=$(for d in steps ptdpes madras grandcentral; do printf "experiments/stars_diversity/runs/moe${d}_s$S/checkpoints/best.pt,"; done)
  [ -f $G/moe_s$S.pt ] || python -m forecast_bench.diversity gate --base $BASE --experts ${E%,} --data pretrain --seed $S --out $G/moe_s$S.pt
else
  for f in eth hotel univ zara1 zara2; do
    E=$(for d in steps ptdpes madras grandcentral; do printf "experiments/forecast_bench/diversity/loso/moe${d}_s$S/$f/best.pt,"; done)
    [ -f $G/moe_s${S}_$f.pt ] || python -m forecast_bench.diversity gate --base $BASE --experts ${E%,} --data fold:$f --seed $S --out $G/moe_s${S}_$f.pt
  done
fi
