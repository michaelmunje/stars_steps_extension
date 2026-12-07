#!/usr/bin/env bash
# bash runs/peroi/ft.sh ARM FRAC SEED (results/peroi_2026-12-07, step 4): closed-loop RFT fine-tuning on PeRoI
# robot-present training fraction FRAC (001 005 010 025 050 100 %; configs/stars_ma/peroi/robot_f<FRAC>.yaml).
#   ARM=ft    STREAM † (ep_rft_tsg_s<SEED>) fine-tuned, robot = a plain pedestrian node (replayed in the rollouts)
#   ARM=ftnt  the same with a robot node type (STARS's unused robot slot, started as a copy of the human embedding)
#   ARM=scr   from scratch: random init, stage A (teacher-forced CVAE, end-to-end encoder, STREAM † architecture,
#             40 epochs x 50 steps, LR 3e-4) on the fraction, then the same RFT step as ft/ftnt; robot node type
# RFT step = runs/paper_runs/rft.sh (LR 5e-5, 12-step rollouts with curriculum 4 -> 12, progress weight 1, KL from the
# init checkpoint, selection on the 12-step closed-loop val ADE incl. epoch 0 = the init) with 20 epochs x 50 steps
# of <= 512 nodes (small splits are repeated, --min-train-batches) and validation on the PeRoI robot val split.
# Output experiments/stars_ma/runs/peroi_<ARM>_f<FRAC>_s<SEED> (+ DONE). Resumable.
set -euo pipefail
cd /scratch/09865/mmunje/stars-peroi
arm=$1; frac=$2; seed=$3
R=experiments/stars_ma/runs
cfg=configs/stars_ma/peroi/robot_f$frac.yaml
run=$R/peroi_${arm}_f${frac}_s$seed
[ -f $run/DONE ] && { echo "complete: $run"; exit 0; }
common="--config $cfg --knn 24 --radius 10 --weight-decay 0.00217 --max-nodes 512 --min-train-batches 50 --train-batches 50 \
  --val-batches 40 --seed $seed --data-seed 42 --cache-workers 0"
nt=""; [ $arm != ft ] && nt=--robot-node-type
init=$R/ep_rft_tsg_s$seed/checkpoints/best.pt
if [ $arm == scr ]; then
  pre=$R/peroi_scrpre_f${frac}_s$seed
  if ! grep -qs '"status": "complete"' $pre/status.json; then
    if [ -d $pre ] && [ ! -f $pre/checkpoints/latest.pt ]; then mv $pre $pre.killed_$(date +%H%M%S); fi
    resume=""; [ -f $pre/checkpoints/latest.pt ] && resume=--resume
    python -m baselines.train_stars_ma --phase forecast $common --encoder-mode scratch --decoder cvae --cvae-latent-dim 64 \
      --decoder-hidden-dim 512 --decoder-dropout 0.0633 --dropout 0.0905 --kl-weight 0.0799 --warmup-epochs 2 --epochs 40 \
      --learning-rate 3e-4 --lr-scaling none --goal --robot-node-type --rft-eval-steps 12 --selection closedloop --samples 20 \
      --eval-every 2 $resume --run-dir $pre 2>&1 | grep --line-buffered -v "batch/s" || true
    grep -q '"status": "complete"' $pre/status.json
  fi
  init=$pre/checkpoints/best.pt
fi
if [ -d $run ] && [ ! -f $run/checkpoints/latest.pt ] && ! grep -qs '"status": "complete"' $run/status.json; then
  mv $run $run.killed_$(date +%H%M%S); echo "moved aside $run"; fi
resume=""; [ -f $run/checkpoints/latest.pt ] && resume=--resume
if ! grep -qs '"status": "complete"' $run/status.json; then
inherit=$(python -c "import torch,sys; p=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(p['recipe']['kl_weight'])" $init)
python -m baselines.train_stars_ma --phase forecast $common --encoder-mode scratch --init-checkpoint $init $nt \
  --kl-weight $inherit --kl-warmup-epochs 0 --epochs 20 --learning-rate 5e-5 --lr-scaling none --warmup-epochs 0.2 \
  --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0 --rft-eval-steps 12 --selection closedloop \
  --samples 20 --eval-every 1 $resume --run-dir $run 2>&1 | grep --line-buffered -v "batch/s" || true
fi
grep -q '"status": "complete"' $run/status.json && touch $run/DONE
