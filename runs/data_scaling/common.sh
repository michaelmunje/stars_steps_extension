# Sourced by ssl.sh / pretrain.sh / rft.sh: TAG SEED -> subset JSON, repeat factor, run names (data-scaling study D4).
set -euo pipefail
cd /scratch/09865/mmunje/stars-scaling
tag=$1; seed=$2; shift 2
SUB=results/data_scaling_2026-12-07/subsets/${tag}_k${seed}.json
[ -f $SUB ] || { echo "missing $SUB"; exit 2; }
K=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['repeat'])" $SUB)
DATA=(--train-subset $SUB --train-repeat $K)
R=experiments/stars_ma/runs
SSL1=$R/ds_${tag}_ssl1_s$seed; SSL=$R/ds_${tag}_ssl_s$seed; PRE=$R/ds_${tag}_pre_s$seed; RFT=$R/ds_${tag}_rft_s$seed
done_() { grep -qs '"status": "complete"' $1/status.json; }
prep() {   # an unstarted (no latest.pt) incomplete run dir is moved aside; prints --resume when resumable
  if [ -d $1 ] && [ ! -f $1/checkpoints/latest.pt ] && ! done_ $1; then mv $1 $1.killed_$(date +%H%M%S); echo "moved aside $1" >&2; fi
  [ -f $1/checkpoints/latest.pt ] && echo --resume || true
}
