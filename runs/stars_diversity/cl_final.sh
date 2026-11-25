#!/usr/bin/env bash
# Merge the per-method closed-loop rollouts, rescore them with ground truth and CV, aggregate (block-bootstrap CIs),
# kinematics/realism tables and report into results/stars_diversity_2026-11-23/closed_loop.
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
C=results/stars_diversity_2026-11-23/closed_loop
mkdir -p $C/trajectories
cp $C/parts/*/trajectories/*.npz $C/trajectories/
M=$(ls $C/parts)
python simplenavsim/scripts/ethucy_benchmark.py run --run $C --methods ground_truth cv $M --seeds 5 --device cuda --reuse
for st in aggregate report; do python simplenavsim/scripts/ethucy_benchmark.py $st --run $C --methods ground_truth cv $M || true; done
python runs/stars_diversity/cl_diversity.py $C > $C/rollout_diversity.md
