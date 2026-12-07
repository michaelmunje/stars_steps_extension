#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@150
#SBATCH --job-name=peroi_run
#SBATCH --output=runs/peroi/logs/node-%j.out
# PeRoI study (results/peroi_2026-12-07); copy of runs/floorplan/node.slurm. Four workers (one per GPU) on the shared
# queue runs/peroi/queue. 2.5 min before the limit, unfinished requests go back to the queue (trainers resume from
# latest.pt; closed-loop runs keep their finished rollout seeds).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/simplenavsim/scripts" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=runs/peroi
requeue() {
  echo "requeue at $(date)"
  pkill -TERM -u $USER -f "$S/worker.sh"
  for f in $S/queue/*.running.$SLURM_JOB_ID; do [ -e "$f" ] && mv "$f" "${f%.running.$SLURM_JOB_ID}.req" && echo "requeued $f"; done
  pkill -TERM -u $USER -f "python" ; sleep 20; pkill -KILL -u $USER -f "python"
  exit 0
}
trap requeue USR1
echo "node $(hostname) job $SLURM_JOB_ID $(date)"; nvidia-smi -L
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g bash $S/worker.sh $S/queue & sleep 2; done
wait
echo "workers done $(date)"
