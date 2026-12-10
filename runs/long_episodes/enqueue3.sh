#!/usr/bin/env bash
# D5b atrium policy training (2026-12-09): CMA-ES warm-started from the matrix weights, 4 training crowds x
# seeds 0-2, then cross-crowd evaluation on held-out recorded atrium windows. Seed-0 evaluation + report first.
cd /scratch/09865/mmunje/stars-longsim
Q=runs/long_episodes/queue; M=runs/long_episodes/markers; mkdir -p $Q $M
P="python simplenavsim/scripts/atrium_policies.py"; A=runs/long_episodes/atrium_policies
req() { local name=$1 cmd=$2; shift 2; [ -e $Q/$name.done ] && return
  { echo "# long_episodes request $name"; for n in "$@"; do echo "# needs: $n"; done; echo "$cmd"; } > $Q/$name.req; }
s0=(); all=()
for c in stream_v2 orca sfm replay; do
  req g0_train_${c}_s0 "$P train --crowd $c --seed 0 --device cuda"; s0+=($A/cmaes_atrium_${c}_s0/DONE)
done
for c in stream_v2 orca sfm replay; do
  req g1_eval0_$c "$P eval --crowd $c --policies seed0 --max-envs 1024 --device cuda && touch $M/ap_eval0_$c $M/ap_eval0f_$c" "${s0[@]}"
done
req g2_report0 "$P report && touch $M/ap_report0" $M/ap_eval0_stream_v2 $M/ap_eval0_orca $M/ap_eval0_sfm $M/ap_eval0_replay
for s in 1 2; do for c in stream_v2 orca sfm replay; do
  req g3_train_${c}_s$s "$P train --crowd $c --seed $s --device cuda"; all+=($A/cmaes_atrium_${c}_s$s/DONE)
done; done
for c in stream_v2 orca sfm replay; do
  req g4_eval_$c "$P eval --crowd $c --policies all --max-envs 1024 --device cuda && touch $M/ap_eval_$c" "${all[@]}" $M/ap_eval0_$c
done
req g5_report "$P report && touch $M/ap_final" $M/ap_eval_stream_v2 $M/ap_eval_orca $M/ap_eval_sfm $M/ap_eval_replay
ls $Q/*.req
