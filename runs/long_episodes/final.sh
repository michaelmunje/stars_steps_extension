#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --job-name=le_final
#SBATCH --output=runs/long_episodes/logs/final-%j.out
# Statistics, report, figures and robot smoke runs over the finished simulations (re-run after metric changes).
cd /scratch/09865/mmunje/stars-longsim
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH=$PWD/src PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
L="python simplenavsim/scripts/long_episodes.py"
$L stats --workers 64 && $L report && $L figures && $L robot --device cuda --models ${ROBOT_MODELS:-replay,sfm,orca,stream_s1,stream_map_s1}
