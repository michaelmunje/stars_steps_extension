#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --account=CDA26011
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --job-name=stars_hyb_ol
#SBATCH --output=runs/stars_hybrid/logs/openloop-%j.out
# Open-loop hybrids on univ (largest fold), one process per base prediction file (CPU physics; existing outputs are
# skipped, so a rerun resumes), then the open-loop scoring (25_open_loop_score).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
OUT=results/stars_hybrid_2026-11-23
echo "node $(hostname) $(date) cpus $(nproc)"
for b in ep_zs_s1 ep_zs_s2 ep_zs_s3 ep_loso_s1 ep_loso_s2 ep_loso_s3 ep_zs_rft_s1 ep_loso_rft_s1; do
  for m in "" _mode; do
    python -m forecast_bench.hybrid apply --root experiments/hybrid_bench --calibration $OUT/calibration/calibration.json \
      --folds univ --bases $b$m > runs/stars_hybrid/logs/ol_univ_$b$m.log 2>&1 &
  done
done
wait
n=$(ls experiments/hybrid_bench/preds/ethucy_univ/*_h*.npz | wc -l)
echo "univ hybrid files: $n $(date)"
[[ $n -ge 80 ]] || exit 1
touch $OUT/open_loop/APPLIED_univ
python -m forecast_bench.hybrid score --root experiments/hybrid_bench --out $OUT/open_loop && touch $OUT/open_loop/DONE
echo "done $(date)"
