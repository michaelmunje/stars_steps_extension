#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --job-name=probe_sim
#SBATCH --output=runs/walkability_probe/logs/sim-%j.out
# Obstacle probe closed-loop runs (simplenavsim/scripts/walkability_probe.py sim); METHODS env = colon-separated list (sbatch --export splits on commas).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "node $(hostname) job $SLURM_JOB_ID $(date) methods=$METHODS"; nvidia-smi -L
python simplenavsim/scripts/walkability_probe.py sim --methods "${METHODS//:/,}" --device cuda
echo "done $(date)"
