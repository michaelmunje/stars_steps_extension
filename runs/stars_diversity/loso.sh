#!/usr/bin/env bash
# bash runs/stars_diversity/loso.sh <model> <config seed> [finetune_stars_loo flags]: LOSO fine-tuning of stage-A model
# experiments/stars_diversity/runs/<model>/checkpoints/best.pt on each ETH/UCY fold (5 folds in parallel on this GPU),
# with B''s per-fold configuration chosen for loso_ts_s<config seed> (FIXED: LR, encoder-LR multiplier, epochs; warmup 1,
# cosine, patience 8, weight decay 1e-4), selecting the epoch on the fold's val single-sample ADE (mean over 20 draws).
# KL weight = the model's own. Then K = 20 test predictions div_<model> (+ _mode, _os4 for stochastic models).
set -uo pipefail
cd /scratch/09865/mmunje/stars-diversity
M=$1; C=$2; shift 2
INIT=experiments/stars_diversity/runs/$M/checkpoints/best.pt
OUT=experiments/forecast_bench/diversity/loso/$M
mkdir -p $OUT
kl=$(python -c "import torch,sys; print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['recipe']['kl_weight'])" $INIT)
for f in eth hotel univ zara1 zara2; do
  cfg=$(awk -F, -v r=loso_ts_s$C -v f=$f '$1==r && $3==f && $6=="True" {print $2}' experiments/forecast_bench/loso/selection.csv)
  lr=$(sed -E 's/^lr([^_]+)_.*/\1/' <<< $cfg); enc=$(sed -E 's/.*_enc([^_]+)_.*/\1/' <<< $cfg); ep=$(sed -E 's/.*_e([0-9]+)$/\1/' <<< $cfg)
  python -m forecast_bench.finetune_stars_loo --fold $f --init $INIT --out $OUT/$f --lr $lr --encoder-lr-mult $enc \
    --epochs $ep --warmup-epochs 1 --patience 8 --kl-weight $kl --weight-decay 1e-4 --seed ${M##*_s} --select mean_ade "$@" \
    > $OUT/$f.log 2>&1 &
done
wait
for f in eth hotel univ zara1 zara2; do [[ -f $OUT/$f/summary.json ]] || { echo "fold $f incomplete"; exit 1; }; done
SETS=ethucy_eth,ethucy_hotel,ethucy_univ,ethucy_zara1,ethucy_zara2
python -m forecast_bench.predict --method div_$M --sets $SETS --skip-existing || exit 1
if python -c "import torch,sys; r=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['decoder_recipe']; sys.exit(0 if r['latent_dim'] or r.get('modes') else 1)" $INIT; then
  for s in _mode _os4; do python -m forecast_bench.predict --method div_$M$s --sets $SETS --skip-existing || exit 1; done
fi
touch $OUT/DONE
