#!/usr/bin/env bash
# bash runs/goal_conditioned/pretrain.sh ABL SEED: one-change ablations of STREAM † stage A. Exactly
# runs/paper_runs/pretrain_goal.sh (4 datasets, CVAE KL 0.0799, 60 epochs, 24-NN / 10 m, --goal, selection macro) with
# ONE change: nossl = end-to-end encoder (no SSL init; protocol A's --encoder-mode scratch), nonf = edge-only SSL
# encoder E3nf_s<SEED>_long (no node motion features; stars-diversity), det = deterministic decoder (no CVAE),
# frozen = SSL encoder E3_s<SEED>_long frozen. Output experiments/stars_ma/runs/gc_pre_<ABL>_s<SEED> (+ DONE). Resumable.
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
abl=$1; seed=$2; shift 2
e3=/scratch/09865/mmunje/stars-ablation/experiments/stars_ablation/ssl/E3_s${seed}_long/checkpoints/best.pt
e3nf=/scratch/09865/mmunje/stars-diversity/experiments/stars_ablation/ssl/E3nf_s${seed}_long/checkpoints/best.pt
case $abl in
  nossl)  enc=(--encoder-mode scratch); dec=() ;;
  nonf)   enc=(--encoder-checkpoint $e3nf --encoder-mode finetune); dec=() ;;
  det)    enc=(--encoder-checkpoint $e3 --encoder-mode finetune); dec=(--decoder deterministic) ;;
  frozen) enc=(--encoder-checkpoint $e3 --encoder-mode frozen); dec=() ;;
  *) echo "unknown $abl"; exit 2 ;;
esac
run=${RUN:-experiments/stars_ma/runs/gc_pre_${abl}_s$seed}
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
if [ -d $run ] && [ ! -f $run/checkpoints/latest.pt ] && ! grep -qs '"status": "complete"' $run/status.json; then
  mv $run $run.killed_$(date +%H%M%S); echo "moved aside $run"; fi
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
if ! grep -qs '"status": "complete"' $run/status.json; then
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml \
  "${enc[@]}" --decoder cvae --cvae-latent-dim 64 --decoder-hidden-dim 512 \
  --decoder-dropout 0.0633 --dropout 0.0905 --kl-weight 0.0799 --weight-decay 0.00217 --warmup-epochs 2 --epochs 60 \
  --max-nodes 4096 --knn 24 --radius 10 --seed $seed --data-seed 42 --selection macro --cache-workers 32 --eval-every 3 \
  --goal "${dec[@]}" "$@" $resume --run-dir $run 2>&1 | grep --line-buffered -v "batch/s" || true
fi
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
