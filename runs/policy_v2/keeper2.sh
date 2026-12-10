#!/usr/bin/env bash
# Keep up to KEEPER_MAX (default 2) pv2_run jobs on gpu, plus one on gpu-dev (2 h) if runs/policy_v2/USE_DEV exists,
# while runnable requests remain. Never submits when squeue fails. Stop: touch runs/policy_v2/STOP_KEEPER.
cd /scratch/09865/mmunje/stars-policy2
S=runs/policy_v2
runnable() {
  for r in $S/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f $S/STOP_KEEPER ]]; do
  MAX=$(cat $S/KEEPER_MAX 2>/dev/null || echo 2)
  out=$(squeue -u $USER -h -n pv2_run -o "%P" 2>/dev/null) || { sleep 120; continue; }
  ngpu=$(printf "%s\n" "$out" | grep -cx gpu); ndev=$(printf "%s\n" "$out" | grep -cx gpu-dev)
  if [[ -n "$(runnable)" ]]; then
    for ((i=ngpu; i<MAX; i++)); do id=$(sbatch --parsable $S/node.slurm 2>/dev/null) && echo "$(date +%H:%M) submitted $id gpu"; done
    if [[ $ndev == 0 && -f $S/USE_DEV ]]; then id=$(sbatch --parsable -p gpu-dev --time=02:00:00 $S/node.slurm 2>/dev/null) && echo "$(date +%H:%M) submitted $id gpu-dev"; fi
  fi
  sleep 120
done
