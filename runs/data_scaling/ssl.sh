#!/usr/bin/env bash
# bash runs/data_scaling/ssl.sh TAG SEED: stage 1 of STREAM † on a training subset = the STARS SSL encoder recipe of
# E3_s<SEED>_long (stars-ablation: --phase ssl, 4 datasets, 24-NN / 10 m, max 4096 nodes, 15 epochs with beta warm-up 3,
# then 25 more epochs from its best checkpoint without warm-up, ssl-val-beta 0.9) with the training windows restricted
# to the subset and one epoch = REPEAT passes over it. Validation = the full 4-dataset val split.
source runs/data_scaling/common.sh
done_ $SSL && { touch $SSL/DONE; echo "complete: $SSL"; exit 0; }
B=(python -m baselines.train_stars_ma --phase ssl --datasets steps,ptdpes,madras,grand_central --seed $seed
   --cache-dir datasets/.cache/stars_ma --cache-workers 16 --max-nodes 4096 --knn 24 --ssl-val-beta 0.9 "${DATA[@]}")
if ! done_ $SSL1; then
  r=$(prep $SSL1); "${B[@]}" --epochs 15 --beta-warmup-epochs 3 $r --run-dir $SSL1 2>&1 | grep --line-buffered -v "batch/s" || true
  done_ $SSL1 || exit 1
fi
r=$(prep $SSL); "${B[@]}" --epochs 25 --beta-warmup-epochs 0 --init-checkpoint $SSL1/checkpoints/best.pt $r --run-dir $SSL 2>&1 \
  | grep --line-buffered -v "batch/s" || true
done_ $SSL && touch $SSL/DONE
