#!/usr/bin/env bash
# Request files of the data-scaling study (results/data_scaling_2026-12-07), breadth-first by seed (every seed-1 request
# sorts before seed 2's; within a seed the longest runs first). Per (subset, seed): a SSL encoder (ssl.sh), b stage A
# (pretrain.sh), c RFT (rft.sh), d evaluation: closed-loop ETH/UCY (549 windows) and STEPS test (600 windows), 5 rollout
# seeds each (paper_bench, no filter), and open-loop K = 20 + mode predictions on the 5 ETH/UCY LOSO test folds.
# Requests wait for their "# needs:" files; re-running skips requests that exist in any state.
cd /scratch/09865/mmunje/stars-scaling
G=runs/data_scaling; Q=$G/queue; M=$G/markers; R=experiments/stars_ma/runs; O=results/data_scaling_2026-12-07
F=ethucy_eth,ethucy_hotel,ethucy_univ,ethucy_zara1,ethucy_zara2
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
sim() { echo "python simplenavsim/scripts/paper_bench.py sim --set $1 --methods $2 --out $O/$1"; }
pred() { echo "python -m forecast_bench.predict --method $1 --sets $F --skip-existing && python -m forecast_bench.predict --method $1_mode --sets $F --skip-existing"; }
TAGS="p50 w44 steps_only p25 h15 p10 p05 p01"
for s in 1 2 3; do
  i=0
  for t in $TAGS; do
    i=$((i+1)); nm=$i$t
    req ${s}a_ssl_$nm "bash $G/ssl.sh $t $s"
    req ${s}b_pre_$nm "bash $G/pretrain.sh $t $s" $R/ds_${t}_ssl_s$s/DONE
    req ${s}c_rft_$nm "bash $G/rft.sh $t $s" $R/ds_${t}_pre_s$s/DONE
    req ${s}d_eval_$nm "$(sim ethucy stream_goal_ds_${t}_s$s) && $(sim steps stream_goal_ds_${t}_s$s) && $(pred ep_zs_ds_${t}_s$s) && touch $M/eval_${t}_s$s" \
      $R/ds_${t}_rft_s$s/DONE
  done
done
ls $Q/*.req | wc -l
