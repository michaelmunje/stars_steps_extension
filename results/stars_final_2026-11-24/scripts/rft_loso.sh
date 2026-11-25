#!/usr/bin/env bash
# bash runs/stars_final/rft_loso.sh SEED FOLD: B + RFT of fold FOLD for pretraining seed SEED, exactly as seed 1
# (stars-ethucy-protocol runs/ethucy_protocol/loso.sh loso_rft SEED FOLD lr5e-5_e12): closed-loop rollout fine-tuning
# of the selected LOSO checkpoint loso/ep_loso_s<SEED>/<FOLD> on that fold's 4 training scenes only, selection on the
# fold's val 12-step closed-loop ADE (epoch 0 = the input). Only one configuration, so it is the selected one:
# loso/ep_loso_rft_s<SEED>/<FOLD> links to it (as forecast_bench.protocol select does).
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
seed=$1; fold=$2; L=experiments/forecast_bench/loso
out=$L/sweep/loso_rft_s$seed/lr5e-5_e12/$fold
python -m forecast_bench.finetune_stars_loo --fold $fold --init $L/ep_loso_s$seed/$fold/best.pt \
  --out $out --lr 5e-5 --epochs 12 --warmup-epochs 0.2 --kl-weight 0.0799 --weight-decay 0.00217 --seed $seed \
  --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0
test -f $out/summary.json
mkdir -p $L/ep_loso_rft_s$seed
ln -sfn ../sweep/loso_rft_s$seed/lr5e-5_e12/$fold $L/ep_loso_rft_s$seed/$fold
