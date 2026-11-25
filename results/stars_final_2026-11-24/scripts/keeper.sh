#!/usr/bin/env bash
# Keep up to $1 (default 2; runs/stars_final/KEEPER_MAX overrides) stars_fin jobs queued/running while runnable
# requests remain. Never submits when squeue fails.
cd /scratch/09865/mmunje/stars-final
MAX=${1:-2}
runnable() {
  for r in runs/stars_final/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f runs/stars_final/STOP_KEEPER ]]; do
  [[ -f runs/stars_final/KEEPER_MAX ]] && MAX=$(cat runs/stars_final/KEEPER_MAX)
  out=$(squeue -u $USER -h -n stars_fin 2>/dev/null) || { sleep 120; continue; }
  n=$(printf "%s" "$out" | grep -c .)
  if [[ -n "$(runnable)" ]]; then
    for ((i=n; i<MAX; i++)); do sbatch runs/stars_final/node.slurm >/dev/null 2>&1 && echo "$(date +%H:%M) submitted"; done
  fi
  sleep 120
done
