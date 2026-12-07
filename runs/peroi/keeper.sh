#!/usr/bin/env bash
# Keep up to MAX (runs/peroi/KEEPER_MAX, at most 2) peroi_run jobs on gpu while runnable requests remain. Never submits
# when squeue fails. Stop: touch runs/peroi/STOP_KEEPER.
cd /scratch/09865/mmunje/stars-peroi
G=runs/peroi
runnable() {
  for r in $G/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f $G/STOP_KEEPER ]]; do
  MAX=$(cat $G/KEEPER_MAX 2>/dev/null || echo 2); [[ $MAX -gt 2 ]] && MAX=2
  out=$(squeue -u $USER -h -n peroi_run -t PENDING,RUNNING -o "%P" 2>/dev/null) || { sleep 120; continue; }
  n=$(printf "%s\n" "$out" | grep -c .)
  if [[ -n "$(runnable)" ]]; then
    for ((i=n; i<MAX; i++)); do sbatch $G/node.slurm >/dev/null 2>&1 && echo "$(date +%H:%M) submitted gpu"; done
  fi
  sleep 120
done
