#!/usr/bin/env bash
# Request files of the obstacle-map study (results/obstacle_maps_2026-12-07): static arm seeds 1-3 first, then the
# time-local arm; evaluation per seed once both arms' RFT is done. Re-running skips requests that exist in any state.
cd /scratch/09865/mmunje/stars-obstmaps
G=runs/obstacle_maps; Q=$G/queue; M=$G/markers; R=experiments/stars_ma/runs
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
for a in static local; do
  p=$([ $a == static ] && echo 1 || echo 2)
  for s in 1 2 3; do
    req ${p}${s}a_pre_$a "bash $G/pretrain.sh $a $s"
    req ${p}${s}b_rft_$a "bash $G/rft.sh $a $s" $R/om_pre_${a}_s$s/DONE
  done
done
B="python simplenavsim/scripts/obstmap_bench.py"
need=()
for a in static local; do
  p=$([ $a == static ] && echo 1 || echo 2)
  for s in 1 2 3; do
    req ${p}${s}c_eval_$a "$B sim --methods om_${a}_s$s && $B probe-sim --methods om_${a}_s$s && touch $M/eval_${a}_s$s" $R/om_rft_${a}_s$s/DONE
    need+=($M/eval_${a}_s$s)
  done
done
req 9d_metrics "$B metrics && $B probe-metrics && touch $M/metrics" "${need[@]}"
ls $Q/*.req | wc -l
