#!/usr/bin/env bash
# One goal-conditioned LOSO run (recipes of stars-ethucy-protocol runs/ethucy_protocol/loso.sh, + goal from the init).
# Usage: loso.sh KIND SEED FOLD CONFIG
#   loso_tsg:    B'† = fine-tune STREAM † stage A ep_tsg_pre4_s<SEED> (B' recipe, 12-config sweep), selection on val
#                single-sample ADE (--select mean_ade; B selected on val minADE20);
#   scratch_tsg: ETH/UCY only = the same goal-conditioned architecture re-initialised (scratch recipe, 3 configs),
#                --select mean_ade;
#   loso_rft_tsg / scratch_rft_tsg: per-fold RFT (loso_rft recipe) of the selected loso_tsg / scratch_tsg checkpoint,
#                selection on the 12-step closed-loop val ADE.
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
kind=$1; seed=$2; fold=$3; cfg=$4
lr=$(sed -E 's/^lr([^_]+)_.*/\1/' <<< $cfg); ep=$(sed -E 's/.*_e([0-9]+)$/\1/' <<< $cfg)
L=experiments/forecast_bench/loso
out=$L/sweep/${kind}_s${seed}/$cfg/$fold
[ -f $out/summary.json ] && { echo "complete: $out"; exit 0; }
pre=experiments/stars_ma/runs/ep_tsg_pre4_s$seed/checkpoints/best.pt
case $kind in
  loso_tsg)
    enc=$(sed -E 's/.*_enc([^_]+)_.*/\1/' <<< $cfg)
    python -m forecast_bench.finetune_stars_loo --fold $fold --init $pre --out $out --lr $lr --encoder-lr-mult $enc \
      --epochs $ep --warmup-epochs 1 --patience 8 --kl-weight 0.0799 --weight-decay 1e-4 --seed $seed --select mean_ade ;;
  scratch_tsg)
    python -m forecast_bench.finetune_stars_loo --fold $fold --init $pre --scratch --out $out --lr $lr --epochs $ep \
      --warmup-epochs 2 --kl-warmup-epochs 10 --patience 30 --kl-weight 0.0799 --weight-decay 0.00217 --seed $seed \
      --select mean_ade ;;
  loso_rft_tsg|scratch_rft_tsg)
    base=${kind/_rft/}
    python -m forecast_bench.finetune_stars_loo --fold $fold --init $L/ep_${base}_s$seed/$fold/best.pt --out $out \
      --lr $lr --epochs $ep --warmup-epochs 0.2 --kl-weight 0.0799 --weight-decay 0.00217 --seed $seed \
      --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0 ;;
  *) echo "unknown $kind"; exit 2 ;;
esac
