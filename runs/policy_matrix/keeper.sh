#!/usr/bin/env bash
# Keep up to KEEPER_MAX (file; default 2) pm_run jobs queued/running while runnable requests remain.
# Partition per submission from runs/policy_matrix/PARTITIONS (space-separated, cycled; default "gpu").
cd /scratch/09865/mmunje/stars-policy-transfer
S=runs/policy_matrix; i=0
runnable() {
  for r in $S/queue/*.req; do
    [[ -e $r ]] || continue
    ok=1; for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] && { echo $r; return; }
  done
}
while [[ ! -f $S/STOP_KEEPER ]]; do
  MAX=$(cat $S/KEEPER_MAX 2>/dev/null || echo 2)
  read -ra PARTS <<< "$(cat $S/PARTITIONS 2>/dev/null || echo gpu)"
  out=$(squeue -u $USER -h -n pm_run 2>/dev/null) || { sleep 120; continue; }
  n=$(printf "%s" "$out" | grep -c .)
  if [[ -n "$(runnable)" ]]; then
    for ((k=n; k<MAX; k++)); do
      p=${PARTS[$((i % ${#PARTS[@]}))]}; i=$((i+1))
      id=$(sbatch --parsable --partition=$p $S/node.slurm 2>/dev/null) && echo "$(date +%H:%M) submitted $id on $p"
    done
  fi
  sleep 120
done
