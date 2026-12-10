#!/usr/bin/env bash
# D5c (2026-12-10): rf+sp10 standard rows seeds 1-2; hard-mix CMA-ES rows (Replay, STREAM v2, rf+sp10, rfmix+sp10)
# x seeds 0-2; evaluation of all policies on the standard + hard atrium test in every crowd; report.
cd /scratch/09865/mmunje/stars-longsim
Q=runs/long_episodes/queue; M=runs/long_episodes/markers; mkdir -p $Q $M
P="python simplenavsim/scripts/atrium_policies.py"; H="python simplenavsim/scripts/atrium_hard.py"
A=runs/long_episodes/atrium_policies; AH=runs/long_episodes/atrium_hard
req() { local name=$1 cmd=$2; shift 2; [ -e $Q/$name.done ] && return
  { echo "# long_episodes request $name"; for n in "$@"; do echo "# needs: $n"; done; echo "$cmd"; } > $Q/$name.req; }
need=()
for s in 1 2; do req j0_train_rf_sp10_s$s "$P train --crowd rf_sp10 --seed $s --device cuda"; need+=($A/cmaes_atrium_rf_sp10_s$s/DONE); done
for s in 0 1 2; do for c in replay stream_v2 rf_sp10 rfmix_sp10; do
  req j1_hard_s${s}_$c "$H train --crowd $c --seed $s --device cuda"; need+=($AH/cmaes_atriumhard_${c}_s$s/DONE)
done; done
ev=()
for c in stream_v2 orca sfm replay rf rf_sp10 rfmix_sp10 rfmixro30_sp10; do
  req j2_evalhard_$c "STREAM_ALWAYS_SOCIAL=1 $H eval --crowd $c --testset hard --max-envs 1024 --device cuda && touch $M/ah_hard_$c" "${need[@]}"
  req j3_evalstd_$c "STREAM_ALWAYS_SOCIAL=1 $H eval --crowd $c --testset standard --max-envs 1024 --device cuda && touch $M/ah_std_$c" "${need[@]}"
  ev+=($M/ah_hard_$c $M/ah_std_$c)
done
req j4_report "$H report && touch $M/ah_final" "${ev[@]}"
ls $Q/*.req | wc -l
