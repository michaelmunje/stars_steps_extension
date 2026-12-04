#!/usr/bin/env bash
# Request files of the floor-plan study (results/floorplan_2026-12-04), breadth-first by seed (every seed-1 request
# sorts before seed 2's). Requests wait for their "# needs:" files; re-running skips requests that exist in any state.
cd /scratch/09865/mmunje/stars-final
G=runs/floorplan; Q=$G/queue; M=$G/markers; R=experiments/stars_ma/runs
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
for s in 1 2 3; do
  for a in nomap map; do req ${s}a_pre_$a "bash $G/pretrain.sh $a $s"; done
  for a in nomap map; do req ${s}b_rft_$a "bash $G/rft.sh $a $s" $R/fp_pre_${a}_s$s/DONE; done
done
[ -f $G/enqueue_eval.sh ] && source $G/enqueue_eval.sh
ls $Q/*.req | wc -l
