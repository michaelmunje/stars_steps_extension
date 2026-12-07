#!/usr/bin/env bash
# policy-v2 evaluation queue: scene sets hard (4 kinds x 40) and rec (60 extra recorded scenes), the 6 main crowds,
# every reference and every trained policy (CMA-ES and PPO, 6 training crowds x 3 seeds). One request per
# (set, crowd, learner, seed) holding the 6 training crowds' policies.
cd /scratch/09865/mmunje/stars-policy2
S=runs/policy_v2; Q=$S/queue; P=simplenavsim/scripts/policy_matrix.py
SIMS="replay social_force orca socialvae stream stream_nogoal"
req() { [[ -e $Q/$1.done || -e $Q/$1.req || -n $(ls $Q/$1.running.* 2>/dev/null) ]] && return; printf "%s\n" "${@:2}" > $Q/$1.req; }
for set in hard rec; do
  for col in $SIMS; do
    req e0_${set}_${col}_ref "python $P eval --set $set --sim $col --policies default v4 random_s0 random_s1 random_s2"
    for s in 0 1 2; do for l in cmaes ppo; do
      pols=""; for t in $SIMS; do pols="$pols ${l}_${t}_s$s"; done
      req e1_${set}_${col}_${l}_s$s "python $P eval --set $set --sim $col --policies$pols"
    done; done
  done
done
ls $Q/*.req | wc -l
