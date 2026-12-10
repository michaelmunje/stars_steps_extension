#!/usr/bin/env bash
# D3b: CMA-ES (hard mix) in the improved STREAM crowds (stream_rf, stream_ro30), evaluations in the two new columns of
# every existing policy, evaluation of the new rows in every column, and the always_social check column (stream_as).
cd /scratch/09865/mmunje/stars-policy2
S=runs/policy_v2; Q=$S/queue; P=simplenavsim/scripts/policy_matrix.py; T=checkpoints/policy_matrix/train
OLD="replay social_force orca socialvae stream stream_nogoal"; NEW="stream_rf stream_ro30"
req() { [[ -e $Q/$1.done || -e $Q/$1.req || -n $(ls $Q/$1.running.* 2>/dev/null) ]] && return; printf "%s\n" "${@:2}" > $Q/$1.req; }
for s in 0 1 2; do for sim in $NEW; do req b0_cmaeshard_${sim}_s$s "python $P cmaes --hard --sim $sim --seed $s"; done; done
for set in base hard rec; do
  req b1_${set}_stream_as "python $P eval --set $set --sim stream_as --policies v4 cmaeshard_stream_s0"
  for col in $NEW; do
    req b1_${set}_${col}_ref "python $P eval --set $set --sim $col --policies default v4 random_s0 random_s1 random_s2"
    for s in 0 1 2; do for l in cmaeshard cmaes ppo; do
      pols=""; for t in $OLD; do pols="$pols ${l}_${t}_s$s"; done
      req b1_${set}_${col}_${l}_s$s "python $P eval --set $set --sim $col --policies$pols"
    done; done
  done
  for col in $OLD $NEW; do for s in 0 1 2; do
    req b2_${set}_${col}_new_s$s "# needs: $PWD/$T/cmaeshard_stream_rf_s$s/DONE" "# needs: $PWD/$T/cmaeshard_stream_ro30_s$s/DONE" \
        "python $P eval --set $set --sim $col --policies cmaeshard_stream_rf_s$s cmaeshard_stream_ro30_s$s"
  done; done
done
ls $Q/*.req | wc -l
