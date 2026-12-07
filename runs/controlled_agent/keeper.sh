#!/usr/bin/env bash
# Keep up to MAX (runs/controlled_agent/KEEPER_MAX) ca_run jobs on gpu plus one on gpu-dev (QoS: 1 running job) while
# runnable requests remain. Never submits when squeue fails. Stop: touch runs/controlled_agent/STOP_KEEPER.
cd /scratch/09865/mmunje/stars-controlled
G=runs/controlled_agent
runnable() {
  for r in $G/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f $G/STOP_KEEPER ]]; do
  MAX=$(cat $G/KEEPER_MAX 2>/dev/null || echo 2)
  out=$(squeue -u $USER -h -n ca_run -t PENDING,RUNNING -o "%P" 2>/dev/null) || { sleep 120; continue; }
  ngpu=$(printf "%s\n" "$out" | grep -cx gpu); ndev=$(printf "%s\n" "$out" | grep -cx gpu-dev)
  if [[ -n "$(runnable)" ]]; then
    for ((i=ngpu; i<MAX; i++)); do sbatch $G/node.slurm >/dev/null 2>&1 && echo "$(date +%H:%M) submitted gpu"; done
    if [[ $ndev == 0 && -f $G/USE_DEV ]]; then sbatch -p gpu-dev $G/node.slurm >/dev/null 2>&1 && echo "$(date +%H:%M) submitted gpu-dev"; fi
  fi
  sleep 120
done
