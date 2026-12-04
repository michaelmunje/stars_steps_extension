#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --job-name=svrft_smoke
#SBATCH --output=runs/socialvae_rft/logs/smoke-%j.out
# Timing smoke test of SocialVAE RFT (1 short epoch per configuration, one per GPU).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=experiments/socialvae_rft/smoke; rm -rf $O
nvidia-smi -L
run() { g=$1; shift; CUDA_VISIBLE_DEVICES=$g python -m forecast_bench.finetune_socialvae_rft "$@" > runs/socialvae_rft/logs/smoke-$SLURM_JOB_ID-$g.log 2>&1 & }
run 0 --init official:univ --stride 4 --epochs 2 --batches 40 --rft-ramp-epochs 1 --out $O/univ_x4
run 1 --init official:univ --stride 1 --epochs 2 --batches 40 --rft-ramp-epochs 1 --out $O/univ_x1
run 2 --init steps --stride 4 --epochs 2 --batches 40 --rft-ramp-epochs 1 --out $O/steps_x4
run 3 --init official:eth --stride 1 --epochs 2 --batches 40 --rft-ramp-epochs 1 --out $O/eth_x1
wait
nvidia-smi --query-gpu=memory.used --format=csv
echo done
