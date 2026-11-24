#!/usr/bin/env bash
# bash runs/stars_diversity/stagea.sh <run> <seed> <ssl seed> [train_stars_ma flags, e.g. --decoder multihyp]
# Stage A of every variant: the SSL encoder E3_s<ssl seed>_long (ENC= overrides) fine-tuned with a fresh decoder on
# STEPS, PTDPES, MADRAS, Grand Central (four_no_ethucy.yaml). A' recipe (ep_ts_pre4: decoder 512 / dropout 0.0633,
# encoder dropout 0.0905, weight decay 0.00217, encoder LR 0.1x, LR 3e-4 cosine, 24-NN / 10 m) but 20 epochs
# (A': 60), KL warm-up 4 epochs (A': 10), selection on the macro validation single-sample ADE (mean over 20 draws).
# Resumable; writes <run dir>/DONE when complete.
set -euo pipefail
cd /scratch/09865/mmunje/stars-diversity
run=experiments/stars_diversity/runs/$1; seed=$2; ssl=$3; shift 3
enc=${ENC:-/scratch/09865/mmunje/stars-ablation/experiments/stars_ablation/ssl/E3_s${ssl}_long/checkpoints/best.pt}
[ -f $run/DONE ] && exit 0
# A run killed before its first latest.pt cannot resume and train_stars_ma refuses to overwrite it: move it aside.
[ -d $run ] && [ ! -f $run/checkpoints/latest.pt ] && mv $run $run.stale_$(date +%m%d%H%M%S)
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml \
  --encoder-checkpoint $enc --encoder-mode finetune --decoder-hidden-dim 512 --decoder-dropout 0.0633 --dropout 0.0905 \
  --weight-decay 0.00217 --warmup-epochs 2 --epochs ${EPOCHS:-20} --kl-warmup-epochs 4 --max-nodes 4096 --knn 24 --radius 10 \
  --seed $seed --data-seed 42 --selection macro_mean --cache-workers 16 --eval-every 2 "$@" $resume --run-dir $run \
  2>&1 | grep --line-buffered -v "batch/s" || true
grep -q '"status": "complete"' $run/status.json || exit 1
touch $run/DONE
