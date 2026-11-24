#!/usr/bin/env bash
# bash runs/stars_hybrid/make_requests.sh: queue the closed-loop hybrid study (runs/stars_hybrid/queue/*.req).
#   00_calib       hybrid executor parameters on the calibration recordings (STARS A seed 1)
#   10_sim_*       one closed-loop method x pretraining seed (EP_SEED) per request, 5 rollout seeds, private run dir
#   90_assemble_*  per pretraining seed: collect trajectories, rescore (--reuse) and aggregate (paired CIs)
cd /scratch/09865/mmunje/stars-hybrid
OUT=results/stars_hybrid_2026-11-23
Q=runs/stars_hybrid/queue
B="python simplenavsim/scripts/ethucy_benchmark.py"
mkdir -p $Q $OUT/calibration
[[ -f $OUT/calibration/calibration.json ]] || cp /scratch/09865/mmunje/stars-ethucy-protocol/results/ethucy_2026-11-16_improved/calibration.json $OUT/calibration/
CAL=$OUT/calibration/HYBRID_DONE
cat > $Q/00_calib.req <<EOF
set -e
EP_SEED=1 $B calibrate_hybrid --run $OUT/calibration --device cuda
touch $CAL
EOF

BASE="ground_truth cv sfm orca sfm_cvgoal orca_cvgoal"
HYB="sfm orca sfmf orcaf blend"
methods() {   # pretraining seed -> closed-loop methods
  local m="stars_ep_zs stars_ep_zs_os1 stars_ep_zs_mode stars_ep_loso stars_ep_loso_os1"
  for k in $HYB; do m+=" hyb_${k}_ep_zs hyb_${k}_ep_loso"; done
  m+=" hyb_sfm_ep_zs_mode hyb_orca_ep_zs_mode"
  if [[ $1 == 1 ]]; then   # RFT exists for pretraining seed 1 only
    m+=" stars_ep_zs_rft stars_ep_zs_rft_os1 stars_ep_loso_rft stars_ep_loso_rft_os1"
    for k in $HYB; do m+=" hyb_${k}_ep_zs_rft hyb_${k}_ep_loso_rft"; done
  fi
  echo $m
}
sim() {   # <request name> <EP_SEED> <run dir> <methods...>
  local name=$1 seed=$2 dir=$3; shift 3
  cat > $Q/$name.req <<EOF
# needs: $CAL
set -e
mkdir -p $dir && cp $OUT/calibration/calibration.json $dir/
EP_SEED=$seed $B run --run $dir --device cuda --seeds 5 --methods $*
touch $dir/DONE
EOF
}
sim 10_sim_base 1 $OUT/sim/base $BASE
for S in 1 2 3; do
  needs="# needs: $OUT/sim/base/DONE"
  all="$BASE"
  for M in $(methods $S); do
    sim 10_sim_ep${S}_$M $S $OUT/sim/ep$S/$M $M
    needs+=$'\n'"# needs: $OUT/sim/ep$S/$M/DONE"
    all+=" $M"
  done
  D=$OUT/closed_loop/ep$S
  cat > $Q/90_assemble_ep$S.req <<EOF
$needs
set -e
mkdir -p $D/trajectories && cp $OUT/calibration/calibration.json $D/
cp $OUT/sim/base/trajectories/*.npz $OUT/sim/ep$S/*/trajectories/*.npz $D/trajectories/
EP_SEED=$S $B run --run $D --reuse --device cpu --seeds 5 --methods $all
EP_SEED=$S $B aggregate --run $D
touch $D/DONE
EOF
done
# open loop: hybrids on the saved STARS samples (CPU physics), one request per fold, then the agreed metrics + CIs
for F in eth hotel univ zara1 zara2; do
  cat > $Q/20_open_loop_$F.req <<EOF
# needs: $CAL
set -e
python -m forecast_bench.hybrid apply --root experiments/hybrid_bench --calibration $OUT/calibration/calibration.json --folds $F
mkdir -p $OUT/open_loop && touch $OUT/open_loop/APPLIED_$F
EOF
done
cat > $Q/25_open_loop_score.req <<EOF
$(for F in eth hotel univ zara1 zara2; do echo "# needs: $OUT/open_loop/APPLIED_$F"; done)
set -e
python -m forecast_bench.hybrid score --root experiments/hybrid_bench --out $OUT/open_loop
touch $OUT/open_loop/DONE
EOF
ls $Q | wc -l
