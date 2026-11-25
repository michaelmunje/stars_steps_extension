#!/usr/bin/env bash
# bash runs/stars_diversity/expert.sh <dataset> <seed> <epochs>: mixture-of-experts expert = the shared stage-A model
# det_s<seed> fine-tuned (all weights, LR 1e-4, cosine) on one pretraining dataset's train split, selected on that
# dataset's val split (single-sample ADE). Resumable; writes DONE.
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
ds=$1; seed=$2; ep=$3
run=experiments/stars_diversity/runs/${PREFIX:-moe}${ds//_/}_s$seed
[ -f $run/DONE ] && exit 0
# A run killed before its first latest.pt cannot resume and train_stars_ma refuses to overwrite it: move it aside.
[ -d $run ] && [ ! -f $run/checkpoints/latest.pt ] && mv $run $run.stale_$(date +%m%d%H%M%S)
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml --datasets $ds --val-datasets $ds \
  --init-checkpoint experiments/stars_diversity/runs/${BASE:-det}_s$seed/checkpoints/best.pt --encoder-mode scratch \
  --learning-rate 1e-4 --lr-scaling none --warmup-epochs 0.5 --weight-decay 0.00217 --epochs $ep --kl-warmup-epochs 0 \
  --max-nodes 4096 --knn 24 --radius 10 --seed $seed --data-seed 42 --selection macro_mean --cache-workers 16 ${EXTRA:-} \
  --eval-every 1 $resume --run-dir $run 2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json || exit 1
touch $run/DONE
