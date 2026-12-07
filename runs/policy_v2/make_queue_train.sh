#!/usr/bin/env bash
# policy-v2: CMA-ES on the harder training distribution (9 base + 4 hard kinds), 6 crowds x 3 seeds, then evaluation
# of each run on the base, hard and rec scene sets in the 6 crowds (waits for the run's DONE).
cd /scratch/09865/mmunje/stars-policy2
S=runs/policy_v2; Q=$S/queue; P=simplenavsim/scripts/policy_matrix.py; T=checkpoints/policy_matrix/train
SIMS="replay social_force orca socialvae stream stream_nogoal"
req() { [[ -e $Q/$1.done || -e $Q/$1.req || -n $(ls $Q/$1.running.* 2>/dev/null) ]] && return; printf "%s\n" "${@:2}" > $Q/$1.req; }
for s in 0 1 2; do for sim in $SIMS; do
  req t0_cmaeshard_${sim}_s$s "python $P cmaes --hard --sim $sim --seed $s"
done; done
for set in base hard rec; do for col in $SIMS; do for s in 0 1 2; do
  lines=(); pols=""
  for t in $SIMS; do lines+=("# needs: $PWD/$T/cmaeshard_${t}_s$s/DONE"); pols="$pols cmaeshard_${t}_s$s"; done
  req t1_eval_${set}_${col}_cmaeshard_s$s "${lines[@]}" "python $P eval --set $set --sim $col --policies$pols"
done; done; done
ls $Q/*.req | wc -l
