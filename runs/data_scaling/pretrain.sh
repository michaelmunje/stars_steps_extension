#!/usr/bin/env bash
# bash runs/data_scaling/pretrain.sh TAG SEED: stage A of STREAM † on a training subset, exactly
# runs/paper_runs/pretrain_goal.sh (ep_tsg_pre4_s<SEED>: SSL encoder fine-tuned, CVAE latent 64 / decoder 512, KL 0.0799,
# 60 epochs, 24-NN / 10 m, --goal, macro selection on the full 4-dataset val split) with the subset's own SSL encoder
# (ssl.sh) and one epoch = REPEAT passes over the subset.
source runs/data_scaling/common.sh
done_ $PRE && { touch $PRE/DONE; echo "complete: $PRE"; exit 0; }
r=$(prep $PRE)
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml \
  --encoder-checkpoint $SSL/checkpoints/best.pt --encoder-mode finetune --decoder cvae --cvae-latent-dim 64 --decoder-hidden-dim 512 \
  --decoder-dropout 0.0633 --dropout 0.0905 --kl-weight 0.0799 --weight-decay 0.00217 --warmup-epochs 2 --epochs 60 \
  --max-nodes 4096 --knn 24 --radius 10 --seed $seed --data-seed 42 --selection macro --cache-workers 32 --eval-every 3 \
  --goal "${DATA[@]}" $r --run-dir $PRE 2>&1 | grep --line-buffered -v "batch/s" || true
done_ $PRE && touch $PRE/DONE
