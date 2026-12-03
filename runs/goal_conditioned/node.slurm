#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --account=CDA26011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@150
#SBATCH --job-name=gc_run
#SBATCH --output=runs/goal_conditioned/logs/node-%j.out
# Four workers (one per GPU; two per GPU ran out of memory in RFT) on the shared queue runs/goal_conditioned/queue. 2.5 min before the limit, unfinished
# requests go back to the queue (trainers resume from latest.pt; closed-loop runs keep their finished rollout seeds).
# Workers exit when no runnable request is left and none is running (a running one may unblock others).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 CC=gcc CXX=g++ OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=runs/goal_conditioned
requeue() {
  echo "requeue at $(date)"
  pkill -TERM -u $USER -f "$S/worker.sh"   # stop the workers first so none picks a requeued request again
  for f in $S/queue/*.running.$SLURM_JOB_ID; do [ -e "$f" ] && mv "$f" "${f%.running.$SLURM_JOB_ID}.req" && echo "requeued $f"; done
  pkill -TERM -u $USER -f "python" ; sleep 20; pkill -KILL -u $USER -f "python"
  exit 0
}
trap requeue USR1
echo "node $(hostname) job $SLURM_JOB_ID $(date)"; nvidia-smi -L
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g bash $S/worker.sh $S/queue & sleep 2; done
wait
echo "workers done $(date)"
