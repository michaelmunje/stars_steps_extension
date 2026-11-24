#!/usr/bin/env bash
# bash runs/stars_diversity/rft3.sh <model> (one RFT fold per GPU at a time: flock): closed-loop rollout fine-tuning (RFT) of each fold's LOSO checkpoint
# diversity/loso/<model>/<fold> on that fold's 4 training scenes only (B + RFT recipe of ethucy-protocol:
# LR 5e-5, 12 epochs, 12-step rollouts with curriculum 4 -> 12 over 3 epochs, progress-matching weight 1,
# weight decay 0.00217, selection on the 12-step closed-loop ADE of the fold's val split; epoch 0 = the input).
# Output diversity/loso/<name>rft_s<seed> (e.g. det_s1 -> detrft_s1), then K = 20 test predictions.
set -uo pipefail
cd /scratch/09865/mmunje/stars-diversity
M=$1; N=${M%_s*}rft_s${M##*_s}
IN=experiments/forecast_bench/diversity/loso/$M; OUT=experiments/forecast_bench/diversity/loso/$N
mkdir -p $OUT
kl=$(python -c "import torch,sys; print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['recipe']['kl_weight'])" experiments/stars_diversity/runs/$M/checkpoints/best.pt)
for f in eth hotel univ zara1 zara2; do
  flock runs/stars_diversity/locks/$(hostname -s).gpu${CUDA_VISIBLE_DEVICES:-0} python -m forecast_bench.finetune_stars_loo --fold $f --init $IN/$f/best.pt --out $OUT/$f --lr 5e-5 --epochs 12 \
    --warmup-epochs 0.2 --kl-weight $kl --weight-decay 0.00217 --seed ${M##*_s} --rft-steps 12 --rft-start-steps 4 \
    --rft-ramp-epochs 3 --rft-speed-weight 1.0 >> $OUT/$f.log 2>&1   # sequential: 5 parallel RFT folds x 2 workers per GPU ran out of memory
done

for f in eth hotel univ zara1 zara2; do [[ -f $OUT/$f/summary.json ]] || { echo "fold $f incomplete"; exit 1; }; done
python -m forecast_bench.predict --method div_$N --sets ethucy_eth,ethucy_hotel,ethucy_univ,ethucy_zara1,ethucy_zara2 --skip-existing || exit 1
touch $OUT/DONE
