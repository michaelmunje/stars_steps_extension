#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:40:00
#SBATCH --job-name=le_smoke
#SBATCH --output=runs/long_episodes/logs/smoke-%j.out
cd /scratch/09865/mmunje/stars-longsim
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH=$PWD/src PYTHONWARNINGS=ignore OMP_NUM_THREADS=16
nvidia-smi -L
export LONG_EP_OUT=runs/long_episodes/smoke LONG_EP_DURATION=${DUR:-60}
python simplenavsim/scripts/long_episodes.py sim --mode recorded --models replay,sfm,orca,stream_s1,stream_map_s1 --seeds 0 --device cuda
python simplenavsim/scripts/long_episodes.py sim --mode synthetic --models stream_s1 --seeds 0 --device cuda
python simplenavsim/scripts/long_episodes.py stats --workers 32
python simplenavsim/scripts/long_episodes.py robot --models sfm,stream_map_s1 --per-window 1 --device cuda
