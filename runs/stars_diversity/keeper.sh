#!/usr/bin/env bash
# Keep up to $1 (default 2) stars_div jobs queued/running while runnable requests remain.
cd /scratch/09865/mmunje/stars-diversity
MAX=${1:-2}
runnable() {
  for r in runs/stars_diversity/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f runs/stars_diversity/STOP_KEEPER ]]; do
  [[ -f runs/stars_diversity/KEEPER_MAX ]] && MAX=$(cat runs/stars_diversity/KEEPER_MAX)
  n=$(squeue -u $USER -h -n stars_div | wc -l)
  if [[ -n "$(runnable)" ]]; then
    for ((i=n; i<MAX; i++)); do sbatch runs/stars_diversity/node.slurm >/dev/null 2>&1 && echo "$(date +%H:%M) submitted"; done
  fi
  sleep 120
done
