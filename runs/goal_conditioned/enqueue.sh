#!/usr/bin/env bash
# Write the request files of the goal-conditioned evidence runs (breadth-first by seed: every seed-1 request sorts before
# seed 2's). Requests wait for their "# needs:" files. Re-running skips requests that exist in any state.
cd /scratch/09865/mmunje/stars-final
G=runs/goal_conditioned; Q=$G/queue; M=$G/markers; R=experiments/stars_ma/runs; L=experiments/forecast_bench/loso
O=results/goal_conditioned_2026-12-03; F=ethucy_eth,ethucy_hotel,ethucy_univ,ethucy_zara1,ethucy_zara2
FOLDS="eth hotel univ zara1 zara2"
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
pred() { echo "python -m forecast_bench.predict --method $1 --sets $F --skip-existing && python -m forecast_bench.predict --method $1_mode --sets $F --skip-existing"; }
sim() { echo "python simplenavsim/scripts/paper_bench.py sim --set $1 --methods $2 --out $O/$1"; }
for s in 1 2 3; do
  for a in nossl nonf det frozen; do req ${s}a_pre_$a "bash $G/pretrain.sh $a $s"; done
  for v in prog gbh; do req ${s}b_rft_$v "bash $G/rft.sh $v $s"; done
  ls_need=(); sc_need=()
  for lr in 3e-5 1e-4 3e-4; do for enc in 1 0.1; do for ep in 10 30; do for f in $FOLDS; do
    c=lr${lr}_enc${enc}_e$ep; req ${s}c_loso_tsg_${c}_$f "bash $G/loso.sh loso_tsg $s $f $c"; ls_need+=($L/sweep/loso_tsg_s$s/$c/$f/summary.json)
  done; done; done; done
  for c in lr1e-3_e100 lr1e-3_e200 lr3e-4_e100; do for f in $FOLDS; do
    req ${s}c_scratch_tsg_${c}_$f "bash $G/loso.sh scratch_tsg $s $f $c"; sc_need+=($L/sweep/scratch_tsg_s$s/$c/$f/summary.json)
  done; done
  req ${s}d_sel_loso_tsg "python simplenavsim/scripts/goal_conditioned.py select --kind loso_tsg --seed $s && $(pred ep_loso_tsg_s$s) && touch $M/sel_loso_tsg_s$s" "${ls_need[@]}"
  req ${s}d_sel_scratch_tsg "python simplenavsim/scripts/goal_conditioned.py select --kind scratch_tsg --seed $s && $(pred ep_scratch_tsg_s$s) && touch $M/sel_scratch_tsg_s$s" "${sc_need[@]}"
  lr_need=(); sr_need=()
  for f in $FOLDS; do
    req ${s}e_lrft_$f "bash $G/loso.sh loso_rft_tsg $s $f lr5e-5_e12" $M/sel_loso_tsg_s$s; lr_need+=($L/sweep/loso_rft_tsg_s$s/lr5e-5_e12/$f/summary.json)
    req ${s}e_srft_$f "bash $G/loso.sh scratch_rft_tsg $s $f lr5e-5_e12" $M/sel_scratch_tsg_s$s; sr_need+=($L/sweep/scratch_rft_tsg_s$s/lr5e-5_e12/$f/summary.json)
  done
  for a in nossl nonf det frozen; do req ${s}f_rft_$a "bash $G/rft.sh $a $s" $R/gc_pre_${a}_s$s/DONE; done
  req ${s}g_eval_loso "python simplenavsim/scripts/goal_conditioned.py select --kind loso_rft_tsg --seed $s && $(pred ep_loso_rft_tsg_s$s) && $(sim ethucy stream_goal_loso_s$s) && touch $M/eval_loso_s$s" "${lr_need[@]}"
  req ${s}g_eval_ethucyonly "python simplenavsim/scripts/goal_conditioned.py select --kind scratch_rft_tsg --seed $s && $(pred ep_scratch_rft_tsg_s$s) && $(sim ethucy stream_goal_ethucyonly_s$s) && touch $M/eval_ethucyonly_s$s" "${sr_need[@]}"
  for n in nossl nonf det frozen prog gbh; do
    req ${s}h_eval_$n "$(pred ep_zs_gc_${n}_s$s) && $(sim ethucy stream_goal_${n}_s$s) && $(sim steps stream_goal_${n}_s$s) && touch $M/eval_${n}_s$s" $R/gc_rft_${n}_s$s/DONE
  done
  req ${s}h_eval_norft "$(pred ep_zs_tsg_s$s) && $(sim ethucy stream_goal_norft_nofilter_s$s) && $(sim steps stream_goal_norft_nofilter_s$s) && touch $M/eval_norft_s$s"
done
req 1h_eval_repro "$(sim ethucy stream_goal_nofilter_repro_s1) && touch $M/eval_repro_s1"
ls $Q/*.req | wc -l
