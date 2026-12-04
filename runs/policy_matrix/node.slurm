#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@150
#SBATCH --job-name=pm_run
#SBATCH --output=runs/policy_matrix/logs/node-%j.out
# Policy matrix: workers (runs/policy_matrix/WORKERS_PER_GPU per GPU, default 1) on the shared queue
# runs/policy_matrix/queue. 2.5 min before the limit, unfinished requests go back to the queue (every command
# resumes: CMA-ES checkpoint.pkl, PPO state.pt, evaluation per-policy files).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=runs/policy_matrix
W=$(cat $S/WORKERS_PER_GPU 2>/dev/null || echo 1)
requeue() {
  echo "requeue at $(date)"
  pkill -TERM -u $USER -f "$S/worker.sh"
  for f in $S/queue/*.running.$SLURM_JOB_ID.*; do [ -e "$f" ] && mv "$f" "${f%.running.$SLURM_JOB_ID.*}.req" && echo "requeued $f"; done
  pkill -TERM -u $USER -f "policy_matrix.py" ; sleep 20; pkill -KILL -u $USER -f "policy_matrix.py"
  exit 0
}
trap requeue USR1
echo "node $(hostname) job $SLURM_JOB_ID $(date) workers/gpu $W"; nvidia-smi -L
for g in 0 1 2 3; do for w in $(seq 1 $W); do CUDA_VISIBLE_DEVICES=$g bash $S/worker.sh $S/queue $g$w & done; done
wait
echo "workers done $(date)"
