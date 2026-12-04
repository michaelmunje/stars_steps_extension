#!/usr/bin/env bash
# bash runs/walkability/run.sh CMD...: run CMD on the walkability node (job id in runs/walkability/JOB) via srun --overlap
J=$(cat /scratch/09865/mmunje/stars-final/runs/walkability/JOB)
exec srun -p gpu -A IRI26025 --jobid=$J --overlap -N 1 -t 07:00:00 --ntasks=1 -c 96 bash -c "cd /scratch/09865/mmunje/stars-final; source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate; export PYTHONPATH=\$PWD/src PYTHONWARNINGS=ignore OMP_NUM_THREADS=8; $*"
