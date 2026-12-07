#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --exclusive
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
#SBATCH --job-name=gc_smoke
#SBATCH --output=runs/goal_conditioned/logs/smoke-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
G=runs/goal_conditioned; R=experiments/stars_ma/runs; L=experiments/forecast_bench/loso/smoke_gc
rm -rf $R/gc_smoke_* $L
small="--epochs 1 --max-scenes 300 --eval-every 1"
(CUDA_VISIBLE_DEVICES=0 RUN=$R/gc_smoke_pre_det bash $G/pretrain.sh det 1 $small > $G/logs/smoke_det.log 2>&1; echo "det exit $?") &
(CUDA_VISIBLE_DEVICES=1 RUN=$R/gc_smoke_pre_nonf bash $G/pretrain.sh nonf 1 $small > $G/logs/smoke_nonf.log 2>&1; echo "nonf exit $?") &
(CUDA_VISIBLE_DEVICES=2 RUN=$R/gc_smoke_pre_nossl bash $G/pretrain.sh nossl 1 $small > $G/logs/smoke_nossl.log 2>&1; echo "nossl exit $?") &
(CUDA_VISIBLE_DEVICES=3 RUN=$R/gc_smoke_pre_frozen bash $G/pretrain.sh frozen 1 $small > $G/logs/smoke_frozen.log 2>&1; echo "frozen exit $?"
 CUDA_VISIBLE_DEVICES=3 GC_INIT=$R/gc_smoke_pre_frozen/checkpoints/best.pt GC_RUN=$R/gc_smoke_rft_frozen bash $G/rft.sh frozen 1 --epochs 1 --train-batches 3 --val-batches 3 --max-scenes 300 > $G/logs/smoke_rft_frozen.log 2>&1; echo "rft frozen exit $?") &
(CUDA_VISIBLE_DEVICES=0 GC_RUN=$R/gc_smoke_rft_gbh bash $G/rft.sh gbh 1 --epochs 1 --train-batches 3 --val-batches 3 --max-scenes 300 > $G/logs/smoke_rft_gbh.log 2>&1; echo "rft gbh exit $?") &
(CUDA_VISIBLE_DEVICES=1 GC_RUN=$R/gc_smoke_rft_spd3 bash $G/rft.sh spd3 1 --epochs 1 --train-batches 3 --val-batches 3 --max-scenes 300 > $G/logs/smoke_rft_spd3.log 2>&1; echo "rft spd3 exit $?") &
(export CUDA_VISIBLE_DEVICES=2
 pre=$R/ep_tsg_pre4_s1/checkpoints/best.pt
 python -m forecast_bench.finetune_stars_loo --fold eth --init $pre --out $L/loso/eth --lr 1e-4 --encoder-lr-mult 1 --epochs 2 --warmup-epochs 1 --patience 8 --kl-weight 0.0799 --weight-decay 1e-4 --seed 1 --select mean_ade --max-batches 3 > $G/logs/smoke_loso.log 2>&1; echo "loso exit $?"
 python -m forecast_bench.finetune_stars_loo --fold eth --init $pre --scratch --out $L/scratch/eth --lr 1e-3 --epochs 2 --warmup-epochs 2 --kl-warmup-epochs 10 --patience 30 --kl-weight 0.0799 --weight-decay 0.00217 --seed 1 --select mean_ade --max-batches 3 > $G/logs/smoke_scratch.log 2>&1; echo "scratch exit $?"
 python -m forecast_bench.finetune_stars_loo --fold eth --init $L/loso/eth/best.pt --out $L/rft/eth --lr 5e-5 --epochs 1 --warmup-epochs 0.2 --kl-weight 0.0799 --weight-decay 0.00217 --seed 1 --rft-steps 12 --rft-start-steps 4 --rft-ramp-epochs 3 --rft-speed-weight 1.0 --max-batches 3 > $G/logs/smoke_loso_rft.log 2>&1; echo "loso rft exit $?"
 python - <<'PY' > $G/logs/smoke_sim.log 2>&1; echo "sim exit $?"
import sys, numpy as np, torch
sys.path.insert(0, "simplenavsim/scripts")
import paper_bench as P
from simplenavsim.realism import sim as S
wins = [w for w in P.window_set("ethucy") if w.dataset == "eth"][:8]
m = S.Stars("experiments/forecast_bench/loso/smoke_gc/rft/eth/best.pt", device="cuda").with_oversample(1)
print("goal model:", m.model.decoder_recipe.get("goal"))
t = m(S.pad(wins), 20, seed=0)
print("sim ok", t.shape, np.isfinite(t[0]).all())
from forecast_bench.predict import stars
from forecast_bench.windows import load
w = load(P.REPO / "experiments/forecast_bench/windows/ethucy_eth.npz")
for mode in (False, True):
    p = stars(w, P.REPO / "experiments/forecast_bench/loso/smoke_gc/rft/eth/best.pt", "cuda", 20, 8192, mode=mode)
    print("pred", mode, p.shape)
PY
) &
wait
echo SMOKE DONE
