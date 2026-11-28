#!/usr/bin/env bash
# bash runs/paper_runs/pretrain_goal.sh SEED [extra args]: STREAM goal-conditioned stage A = the two-stage protocol-A'
# recipe (results/ethucy_protocol_2026-11-18/scripts/pretrain_ts.sh: SSL encoder E3_s<SEED>_long fine-tuned, 4 datasets,
# CVAE KL 0.0799, 60 epochs, 24-NN / 10 m) plus --goal (each agent's track end as decoder input; no
# --goal-beyond-horizon, so the training goal is exactly the simulator's goal). Resumable; an unstarted run dir is moved aside.
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
seed=$1; shift
enc=/scratch/09865/mmunje/stars-ablation/experiments/stars_ablation/ssl/E3_s${seed}_long/checkpoints/best.pt
run=${RUN:-experiments/stars_ma/runs/ep_tsg_pre4_s$seed}
[ -f $run/status.json ] && grep -q '"status": "complete"' $run/status.json && { echo "complete: $run"; exit 0; }
if [ -d $run ] && [ ! -f $run/checkpoints/latest.pt ]; then mv $run $run.killed_$(date +%H%M%S); echo "moved aside $run"; fi
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml \
  --encoder-checkpoint $enc --encoder-mode finetune --decoder cvae --cvae-latent-dim 64 --decoder-hidden-dim 512 \
  --decoder-dropout 0.0633 --dropout 0.0905 --kl-weight 0.0799 --weight-decay 0.00217 --warmup-epochs 2 --epochs 60 \
  --max-nodes 4096 --knn 24 --radius 10 --seed $seed --data-seed 42 --selection macro --cache-workers 32 --eval-every 3 \
  --goal "$@" $resume --run-dir $run
grep -q '"status": "complete"' $run/status.json
