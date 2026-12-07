#!/usr/bin/env bash
# Copy of runs/paper_runs/rft.sh (identical recipe) that runs in the obstacle-maps worktree.
# bash runs/obstacle_maps/rft_base.sh SEED VARIANT (ts = goal-free, tsg = goal-conditioned): zero-shot RFT of stage A
# ep_<VARIANT>_pre4_s<SEED>, exactly the A + RFT recipe (runs/stars_final/rft_zs.sh): the 4 pretraining datasets,
# 12 epochs x 300 batches, LR 5e-5, 12-step rollouts with curriculum 4 -> 12, progress term 1, selection on the
# 12-step closed-loop val ADE, RFT seed 42. Goal-conditioned checkpoints get goals in the rollout (architecture from
# the init checkpoint). Output experiments/stars_ma/runs/ep_rft_<VARIANT>_s<SEED>. Resumable.
set -euo pipefail
cd /scratch/09865/mmunje/stars-obstmaps
seed=$1; v=$2; init=${INIT:-experiments/stars_ma/runs/ep_${v}_pre4_s$seed/checkpoints/best.pt}; run=${RUN:-experiments/stars_ma/runs/ep_rft_${v}_s$seed}
shift 2
if [ -f $run/status.json ] && grep -q '"status": "complete"' $run/status.json; then echo "complete: $run"; exit 0; fi
if [ -d $run ] && [ ! -f $run/checkpoints/latest.pt ]; then mv $run $run.killed_$(date +%H%M%S); echo "moved aside an unstarted $run"; fi
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
graph=$(python -c "import torch,sys; g=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['graph']; \
print(f\"--knn {g['knn']} --radius {g['radius']}\" if g['knn'] is not None else '--fully-connected')" $init)
inherit=$(python -c "import torch,sys; p=torch.load(sys.argv[1],map_location='cpu',weights_only=False); c=p.get('run_config',{}); \
print(f\"--kl-weight {p['recipe']['kl_weight']} --collision-weight {c.get('collision_weight',0.0)} --collision-radius {c.get('collision_radius',0.4)} \
--bom-weight {c.get('bom_weight',0.0)} --bom-samples {c.get('bom_samples',4)}\" + ('' if c.get('collision_fixed_prior',True) else ' --no-collision-fixed-prior'))" $init)
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/rft_no_atc.yaml --encoder-mode scratch \
  --init-checkpoint $init $graph $inherit --kl-warmup-epochs 0 \
  --epochs 12 --max-nodes 2048 --learning-rate 5e-5 --lr-scaling none --warmup-epochs 0.2 --weight-decay 0.00217 \
  --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0 \
  --rft-eval-steps 12 --selection closedloop --samples 20 --train-batches 300 --val-batches 150 \
  --seed 42 --data-seed 42 --cache-workers 32 --eval-every 1 --config configs/stars_ma/four_no_ethucy.yaml "$@" $resume --run-dir $run
grep -q '"status": "complete"' $run/status.json
