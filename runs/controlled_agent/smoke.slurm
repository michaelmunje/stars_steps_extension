#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --job-name=ca_smoke
#SBATCH --output=runs/controlled_agent/logs/smoke-%j.out
cd "$SLURM_SUBMIT_DIR"; source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
python runs/controlled_agent/smoke.py ethucy stream_goal_nofilter_s1 cuda 6 &
CUDA_VISIBLE_DEVICES=3 python runs/controlled_agent/smoke.py ethucy socialvae_rft_s1 cuda 2 &
CUDA_VISIBLE_DEVICES=1 python runs/controlled_agent/smoke.py ethucy socialvae cuda 2 &
CUDA_VISIBLE_DEVICES=2 python runs/controlled_agent/smoke.py steps stream_nogoal_nofilter_s2 cuda 6 &
wait
