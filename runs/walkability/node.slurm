#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --job-name=walk_run
#SBATCH --output=runs/walkability/logs/node-%j.out
# Walkability study node: one worker per GPU on runs/walkability/queue (worker.sh of runs/goal_conditioned, but
# workers keep polling until runs/walkability/STOP exists); interactive CPU work via srun --overlap.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=runs/walkability
echo "node $(hostname) job $SLURM_JOB_ID $(date)"; nvidia-smi -L; nproc
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g bash $S/worker.sh $S/queue & sleep 2; done
wait
echo "workers done $(date)"
