#!/usr/bin/env bash
# bash runs/model_fixes/ss.sh ARM SEED: short continued training of STREAM † (ep_rft_tsg_s<SEED>) in two stages,
# each 3 epochs x 300 batches with the ft.sh recipe, last epoch kept (mf_last.py):
#   A: teacher-forced only (--rft-steps 0: open-loop CVAE loss + KL), B: RFT (12-step rollouts) from A's last epoch.
# ARM ss: sparse / single-agent and starter windows drawn 5x as often (--sparse-start-oversample 4) in both stages;
# ARM cs: the matched control (identical, no oversampling). Output mf_<ARM>B_last_s<SEED> (+ DONE marker).
set -euo pipefail
cd /scratch/09865/mmunje/stars-fixes
arm=$1; seed=$2; R=experiments/stars_ma/runs
extra=""; [ $arm == ss ] && extra="--sparse-start-oversample 4"
[ -f $R/mf_${arm}B_last_s$seed/checkpoints/best.pt ] && { echo "complete"; exit 0; }
bash runs/model_fixes/ft.sh ${arm}A $seed --rft-steps 0 --epochs 3 $extra
python simplenavsim/scripts/mf_last.py mf_${arm}A:mf_${arm}A_last:$seed
INIT=$R/mf_${arm}A_last_s$seed/checkpoints/best.pt bash runs/model_fixes/ft.sh ${arm}B $seed --epochs 3 $extra
python simplenavsim/scripts/mf_last.py mf_${arm}B:mf_${arm}B_last:$seed
