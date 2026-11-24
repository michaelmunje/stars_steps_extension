#!/usr/bin/env bash
# bash runs/stars_diversity/cl_part.sh <method>: closed-loop realism benchmark of one method (5 rollout seeds, all 549
# windows, per-scene LOSO + RFT checkpoints) into results/stars_diversity_2026-11-23/closed_loop/parts/<method>.
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
P=results/stars_diversity_2026-11-23/closed_loop/parts/$1
[ -f $P/DONE ] && exit 0
python simplenavsim/scripts/ethucy_benchmark.py run --run $P --methods $1 --seeds 5 --device cuda --reuse
touch $P/DONE
