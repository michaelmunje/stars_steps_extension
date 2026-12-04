#!/usr/bin/env bash
# Writes the full request queue, breadth-first over seeds: tier t (t = 1, 2, 3 <-> seed t-1) = CMA-ES training
# (t0_), PPO training (t1_), reference evaluations (t2_), evaluation of that seed's policies in every simulator
# (t3_). Workers take runnable requests in name order, so every seed-0 job comes before any seed-1/2 job.
# Every request waits for runs/policy_matrix/GO; evaluations of a learned policy wait for its DONE file.
cd /scratch/09865/mmunje/stars-policy-transfer
S=runs/policy_matrix; Q=$S/queue; T=checkpoints/policy_matrix/train
P=simplenavsim/scripts/policy_matrix.py
SIMS="replay social_force orca socialvae stream stream_nogoal"
COLS="replay social_force orca socialvae stream stream_s2 stream_s3 stream_nogoal stream_nogoal_s2 stream_nogoal_s3"
GO="# needs: $PWD/$S/GO"
req() { [[ -e $Q/$1.done || -e $Q/$1.req || -n $(ls $Q/$1.running.* 2>/dev/null) ]] && return; printf "%s\n" "${@:2}" > $Q/$1.req; }
for s in 0 1 2; do
  t=$((s + 1))
  for sim in $SIMS; do
    req ${t}0_cmaes_${sim}_s$s "$GO" "python $P cmaes --sim $sim --seed $s"
    req ${t}1_ppo_${sim}_s$s "$GO" "python $P ppo --sim $sim --seed $s"
  done
  refs="random_s$s"; [[ $s == 0 ]] && refs="default v4 random_s0"
  for col in $COLS; do
    req ${t}2_evalref_${col}_s$s "$GO" "python $P eval --sim $col --policies $refs"
    for l in cmaes ppo; do for sim in $SIMS; do
      req ${t}3_eval_${col}_${l}_${sim}_s$s "$GO" "# needs: $PWD/$T/${l}_${sim}_s$s/DONE" \
          "python $P eval --sim $col --policies ${l}_${sim}_s$s"
    done; done
  done
done
ls $Q/*.req | wc -l
