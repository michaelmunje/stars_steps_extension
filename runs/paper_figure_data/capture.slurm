#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=CDA26011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --job-name=fig_capture
#SBATCH --output=runs/paper_figure_data/logs/capture-%j.out
# Soft-ORCA filter capture for the figure data (paper_figure_data.py capture): 6 STREAM variants, one GPU each.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "node $(hostname) job $SLURM_JOB_ID $(date)"; nvidia-smi -L
i=0
for m in stream_goal_s1 stream_goal_s2 stream_goal_s3 stream_nogoal_s1 stream_nogoal_s2 stream_nogoal_s3; do
  CUDA_VISIBLE_DEVICES=$((i % 4)) python simplenavsim/scripts/paper_figure_data.py capture --device cuda --methods $m \
    > runs/paper_figure_data/logs/capture-$SLURM_JOB_ID-$m.log 2>&1 &
  i=$((i + 1))
done
wait
echo "done $(date)"; ls -la results/paper_runs_2026-11-27/figures/figure_data_cache
