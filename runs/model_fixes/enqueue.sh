#!/usr/bin/env bash
# Request files of the model-fixes study (results/model_fixes_2026-12-07). Requests wait for their "# needs:" files;
# re-running skips requests that exist in any state. Names sort: <priority><seed>_<what>.
cd /scratch/09865/mmunje/stars-fixes
G=runs/model_fixes; Q=$G/queue; M=$G/markers; R=experiments/stars_ma/runs
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2 n; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
SC="python simplenavsim/scripts/scorecard.py"
for f in $G/enqueue.d/*.sh; do [ -e "$f" ] && source "$f"; done
ls $Q/*.req 2>/dev/null | wc -l
