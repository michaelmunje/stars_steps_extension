#!/usr/bin/env bash
# Evaluation requests (sourced by enqueue.sh): per training seed, closed-loop STEPS (5 rollouts) and probe (2 rollouts)
# of the 4 variants; then metrics / probe metrics / figures once all seeds are done.
B="python simplenavsim/scripts/floorplan_bench.py"
need=()
for s in 1 2 3; do
  ms=fp_nomap_s$s,fp_map_s$s,fp_nomap_wall_s$s,fp_map_wall_s$s
  gt=""; [ $s == 1 ] && gt="ground_truth,"
  req ${s}c_eval "$B sim --methods $gt$ms && $B probe-sim --methods $ms && touch $M/eval_s$s" $R/fp_rft_nomap_s$s/DONE $R/fp_rft_map_s$s/DONE
  need+=($M/eval_s$s)
done
req 4d_metrics "$B metrics && $B probe-metrics && $B figures && touch $M/metrics" "${need[@]}"
