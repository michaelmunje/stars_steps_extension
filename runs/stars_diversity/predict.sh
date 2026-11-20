#!/usr/bin/env bash
# bash runs/stars_diversity/predict.sh METHOD...: K = 20 test predictions on the 5 ETH/UCY folds (skip existing).
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
for m in "$@"; do
  python -m forecast_bench.predict --method $m --sets ethucy_eth,ethucy_hotel,ethucy_univ,ethucy_zara1,ethucy_zara2 --skip-existing
done
