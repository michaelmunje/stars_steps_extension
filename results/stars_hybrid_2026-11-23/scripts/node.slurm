#!/usr/bin/env bash
#SBATCH --partition=debug
#SBATCH --account=CDA26011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@150
#SBATCH --job-name=stars_hyb
#SBATCH --output=runs/stars_hybrid/logs/node-%j.out
# Four GPU workers on the shared queue runs/stars_hybrid/queue. 2.5 min before the limit, unfinished
# requests go back to the queue (every trainer resumes from its latest.pt). Workers exit when no runnable
# request is left, so the node never idles.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
S=runs/stars_hybrid
requeue() {
  echo "requeue at $(date)"
  for f in $S/queue/*.running.$SLURM_JOB_ID; do [ -e "$f" ] && mv "$f" "${f%.running.$SLURM_JOB_ID}.req" && echo "requeued $f"; done
  pkill -TERM -u $USER -f "ethucy_benchmark|forecast_bench" ; sleep 20; pkill -KILL -u $USER -f "ethucy_benchmark|forecast_bench"
  exit 0
}
trap requeue USR1
echo "node $(hostname) job $SLURM_JOB_ID $(date)"; nvidia-smi -L
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g bash $S/worker2.sh $S/queue & done
wait
echo "workers done $(date)"
