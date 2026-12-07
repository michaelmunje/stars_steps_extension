#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --job-name=paper_rev_rt
#SBATCH --output=runs/paper_revision/logs/runtime-%j.out
# Like-for-like runtime (paper_diag.py runtime) alone on an exclusive node, one GPU.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=0
R=results/paper_revision_2026-11-30/eval_runs/runtime
mkdir -p $R; nvidia-smi > $R/nvidia_smi.txt; lscpu > $R/lscpu.txt
python simplenavsim/scripts/paper_diag.py runtime --out $R
echo "done $(date)"
