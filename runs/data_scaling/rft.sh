#!/usr/bin/env bash
# bash runs/data_scaling/rft.sh TAG SEED: closed-loop RFT of ds_<TAG>_pre_s<SEED>, exactly runs/paper_runs/rft.sh SEED tsg
# (ep_rft_tsg_s<SEED>: 12 epochs x 300 batches, LR 5e-5, 12-step rollouts with curriculum 4 -> 12, progress 1,
# closed-loop val selection on the full 4-dataset val split, RFT seed 42) on the subset (REPEAT passes per epoch, so
# every epoch still has 300 batches).
source runs/data_scaling/common.sh
done_ $RFT && { touch $RFT/DONE; echo "complete: $RFT"; exit 0; }
init=$PRE/checkpoints/best.pt
graph=$(python -c "import torch,sys; g=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['graph']; \
print(f\"--knn {g['knn']} --radius {g['radius']}\" if g['knn'] is not None else '--fully-connected')" $init)
inherit=$(python -c "import torch,sys; p=torch.load(sys.argv[1],map_location='cpu',weights_only=False); c=p.get('run_config',{}); \
print(f\"--kl-weight {p['recipe']['kl_weight']} --collision-weight {c.get('collision_weight',0.0)} --collision-radius {c.get('collision_radius',0.4)} \
--bom-weight {c.get('bom_weight',0.0)} --bom-samples {c.get('bom_samples',4)}\" + ('' if c.get('collision_fixed_prior',True) else ' --no-collision-fixed-prior'))" $init)
r=$(prep $RFT)
python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/rft_no_atc.yaml --encoder-mode scratch \
  --init-checkpoint $init $graph $inherit --kl-warmup-epochs 0 \
  --epochs 12 --max-nodes 2048 --learning-rate 5e-5 --lr-scaling none --warmup-epochs 0.2 --weight-decay 0.00217 \
  --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0 \
  --rft-eval-steps 12 --selection closedloop --samples 20 --train-batches 300 --val-batches 150 \
  --seed 42 --data-seed 42 --cache-workers 32 --eval-every 1 --config configs/stars_ma/four_no_ethucy.yaml \
  "${DATA[@]}" $r --run-dir $RFT 2>&1 | grep --line-buffered -v "batch/s" || true
done_ $RFT && touch $RFT/DONE
