#!/usr/bin/env bash
# Requests of the controlled-agent study (results/controlled_agent_2026-12-07). Each request runs every condition
# (controlled_agent.CONDS) of one method / rollout seed / set; re-running skips requests that exist in any state and
# the sim command skips finished trajectory files (requeue-safe).
cd /scratch/09865/mmunje/stars-controlled
G=runs/controlled_agent; Q=$G/queue; M=$G/markers
B="python simplenavsim/scripts/controlled_agent.py"
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd && touch $M/$name"; } > $Q/$name.req
}
for set in ethucy steps; do
  need=()
  req 0_${set}_det "$B sim --set $set --methods cv,sfm,orca"; need+=($M/0_${set}_det)
  for r in 0 1 2 3 4; do
    for k in 1 2 3; do
      for v in stream_goal_nofilter stream_nogoal_nofilter; do
        req 1_${set}_${v}_s${k}_r$r "$B sim --set $set --methods ${v}_s$k --seed-list $r"; need+=($M/1_${set}_${v}_s${k}_r$r)
      done
    done
    for m in socialvae socialvae_rft_s1 socialvae_rft_s2 socialvae_rft_s3; do
      for c in free,seen_most,blind_most,seen_rand blind_rand,stop,veer,fast; do
        n=2_${set}_${m}_r${r}_${c%%,*}
        req $n "$B sim --set $set --methods $m --seed-list $r --conds $c"; need+=($M/$n)
      done
    done
  done
  req 9_${set}_metrics "$B metrics --set $set && $B sanity --set $set" "${need[@]}"
done
ls $Q/*.req | wc -l
