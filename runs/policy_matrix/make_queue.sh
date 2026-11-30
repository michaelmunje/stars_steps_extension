#!/usr/bin/env bash
# Writes the full request queue (training, then evaluation). Every request waits for runs/policy_matrix/GO
# (created after the smoke tests were checked); evaluations of learned policies wait for all three seeds' DONE.
cd /scratch/09865/mmunje/stars-policy-transfer
S=runs/policy_matrix; Q=$S/queue; T=checkpoints/policy_matrix/train
P=simplenavsim/scripts/policy_matrix.py
SIMS="replay social_force orca socialvae stream"
COLS="replay social_force orca socialvae stream stream_s2 stream_s3"
req() { [[ -e $Q/$1.done || -e $Q/$1.req || -n $(ls $Q/$1.running.* 2>/dev/null) ]] && return; printf "%s\n" "${@:2}" > $Q/$1.req; }
for s in 0 1 2; do for sim in $SIMS; do
  req 10_cmaes_${sim}_s$s "# needs: $PWD/$S/GO" "python $P cmaes --sim $sim --seed $s"
  req 20_ppo_${sim}_s$s "# needs: $PWD/$S/GO" "python $P ppo --sim $sim --seed $s"
done; done
for col in $COLS; do
  req 30_eval_ref_$col "# needs: $PWD/$S/GO" "python $P eval --sim $col --policies default v4 random_s0 random_s1 random_s2"
  for l in cmaes ppo; do for sim in $SIMS; do
    needs=""; pols=""
    for s in 0 1 2; do needs+="# needs: $PWD/$T/${l}_${sim}_s$s/DONE"$'\n'; pols+=" ${l}_${sim}_s$s"; done
    req 40_eval_${col}_${l}_${sim} "# needs: $PWD/$S/GO" "${needs%$'\n'}" "python $P eval --sim $col --policies$pols"
  done; done
done
ls $Q/*.req | wc -l
