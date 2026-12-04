#!/usr/bin/env bash
# runs/goal_conditioned/worker.sh without the idle exit: polls $1 until $(dirname $1)/STOP exists.
Q=$1; J=${SLURM_JOB_ID:-local}
while [[ ! -f $(dirname $Q)/STOP ]]; do
  ran=0
  for r in $(ls $Q/*.req 2>/dev/null | sort); do
    ok=1
    for need in $(sed -n 's/^# needs: //p' "$r"); do [[ -e $need ]] || { ok=0; break; }; done
    [[ $ok == 1 ]] || continue
    mv "$r" "${r%.req}.running.$J" 2>/dev/null || continue
    echo "== $(date) $(hostname) gpu=$CUDA_VISIBLE_DEVICES job=$J" >> "${r%.req}.log"
    bash "${r%.req}.running.$J" >> "${r%.req}.log" 2>&1; code=$?
    echo $code > "${r%.req}.done"; rm -f "${r%.req}.running.$J"
    ran=1; break
  done
  [[ $ran == 0 ]] && sleep 10
done
