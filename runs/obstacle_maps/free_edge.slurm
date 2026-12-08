#!/usr/bin/env bash
#SBATCH --partition=gpu-dev
#SBATCH --account=IRI26025
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
#SBATCH --job-name=om_free
#SBATCH --output=runs/obstacle_maps/logs/free-%j.out
# Follow-up (2026-12-08): om_rft_static_s{1,2,3} evaluated with the test-time "outside walked hull = free" map
# (experiments/obstmaps/static_free/bank.pt) on the 600 STEPS windows and the 100-case probe, then metrics.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; unset TMUX TMUX_PANE
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
B="python simplenavsim/scripts/obstmap_bench.py"
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((s-1)) bash -c "$B sim --methods om_staticfree_s$s && $B probe-sim --methods om_staticfree_s$s" &
done
wait
$B metrics > runs/obstacle_maps/logs/free_metrics.txt 2>&1
$B probe-metrics > runs/obstacle_maps/logs/free_probe_metrics.txt 2>&1
echo done $(date)
