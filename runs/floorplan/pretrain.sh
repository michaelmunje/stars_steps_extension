#!/usr/bin/env bash
# bash runs/floorplan/pretrain.sh ARM SEED: STREAM † stage A on STEPS only (results/floorplan_2026-12-04). Exactly
# runs/paper_runs/pretrain_goal.sh (SSL encoder E3_s<SEED>_long fine-tuned, CVAE KL 0.0799, 60 epochs, 24-NN / 10 m,
# --goal, selection macro) with the data set to STEPS (configs/stars_ma/steps.yaml) and, for ARM=map, the aligned
# floor plan as an egocentric occupancy patch (--walk-maps experiments/floorplan/plan_bank.pt --map-kind patch).
# ARM=nomap is the identical run without the map. Output experiments/stars_ma/runs/fp_pre_<ARM>_s<SEED> (+ DONE).
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
arm=$1; seed=$2; shift 2
enc=/scratch/09865/mmunje/stars-ablation/experiments/stars_ablation/ssl/E3_s${seed}_long/checkpoints/best.pt
case $arm in
  nomap) map=() ;;
  map)   map=(--walk-maps experiments/floorplan/plan_bank.pt --map-kind patch) ;;
  *) echo "unknown $arm"; exit 2 ;;
esac
run=experiments/stars_ma/runs/fp_pre_${arm}_s$seed
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
if [ -d $run ] && [ ! -f $run/checkpoints/latest.pt ] && ! grep -qs '"status": "complete"' $run/status.json; then
  mv $run $run.killed_$(date +%H%M%S); echo "moved aside $run"; fi
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
if ! grep -qs '"status": "complete"' $run/status.json; then
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/steps.yaml \
  --encoder-checkpoint $enc --encoder-mode finetune --decoder cvae --cvae-latent-dim 64 --decoder-hidden-dim 512 \
  --decoder-dropout 0.0633 --dropout 0.0905 --kl-weight 0.0799 --weight-decay 0.00217 --warmup-epochs 2 --epochs 60 \
  --max-nodes 4096 --knn 24 --radius 10 --seed $seed --data-seed 42 --selection macro --cache-workers 32 --eval-every 3 \
  --goal "${map[@]}" "$@" $resume --run-dir $run 2>&1 | grep --line-buffered -v "batch/s" || true
fi
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
