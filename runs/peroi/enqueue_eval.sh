#!/usr/bin/env bash
# Zero-shot closed-loop requests (steps 2-3 of results/peroi_2026-12-07): one request per (set, method), 5 rollout seeds.
cd /scratch/09865/mmunje/stars-peroi
G=runs/peroi; Q=$G/queue
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
B="python simplenavsim/scripts/peroi_bench.py sim"
for set in robot_test norobot_test; do
  req 0_${set}_classic "$B --set $set --methods ground_truth,cv,sfm,orca"
  for s in 1 2 3; do
    for v in stream_goal stream_nogoal; do
      req 1_${set}_${v}_s$s "$B --set $set --methods ${v}_s$s"
      [[ $set == robot_test ]] && req 1_${set}_${v}_blind_s$s "$B --set $set --methods ${v}_blind_s$s"
      # control added after the first results: the robot's path point-reflected through the crowd centroid
      [[ $set == robot_test ]] && req 1m_${set}_${v}_mirror_s$s "$B --set $set --methods ${v}_mirror_s$s"
    done
  done
done
ls $Q/*.req | wc -l
