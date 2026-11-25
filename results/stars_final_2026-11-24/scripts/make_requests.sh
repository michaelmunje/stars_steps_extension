#!/usr/bin/env bash
# bash runs/stars_final/make_requests.sh: queue the final-configuration study (runs/stars_final/queue/*.req).
#   00_rft_zs_s{2,3}        A + RFT for pretraining seeds 2, 3 (recipe of seed 1; ~70 min each, resumable)
#   01_rft_loso_s{2,3}_*    B + RFT per fold (fold's 4 training scenes only)
#   02_calib_soft           soft ORCA filter radius x gap on the calibration recordings (STARS A seed 1)
#   10_sim_s<k>_<method>    one closed-loop method x seed per request, 5 rollout seeds, private run dir
#   90_assemble_s<k>        per seed: reused trajectories (stars-hybrid ep<k>, stars-diversity model seed k) + new
#                           ones, rescore, aggregate (paired CIs)
cd /scratch/09865/mmunje/stars-final
OUT=results/stars_final_2026-11-24
Q=runs/stars_final/queue; MK=$OUT/markers
B="python simplenavsim/scripts/ethucy_benchmark.py"
HYB=/scratch/09865/mmunje/stars-hybrid/results/stars_hybrid_2026-11-23/closed_loop
DIV=/scratch/09865/mmunje/stars-diversity/results/stars_diversity_2026-11-23/closed_loop/trajectories
mkdir -p $Q $OUT/calibration $MK
for S in 2 3; do
  cat > $Q/00_rft_zs_s$S.req <<EOF2
set -e
bash runs/stars_final/rft_zs.sh $S
touch $MK/RFT_ZS_s$S
EOF2
  for F in eth hotel univ zara1 zara2; do
    cat > $Q/01_rft_loso_s${S}_$F.req <<EOF2
set -e
bash runs/stars_final/rft_loso.sh $S $F
touch $MK/RFT_LOSO_s${S}_$F
EOF2
  done
done
CAL=$MK/CALIB_SOFT
cat > $Q/02_calib_soft.req <<EOF2
set -e
EP_SEED=1 $B calibrate_soft --run $OUT/calibration --device cuda
touch $CAL
EOF2
needs_rft() {   # seed, base -> "# needs:" lines for the RFT checkpoints a method uses
  local s=$1 m=$2
  [[ $s == 1 ]] && return
  [[ $m == *ep_zs_rft* ]] && echo "# needs: $MK/RFT_ZS_s$s"
  [[ $m == *ep_loso_rft* ]] && for F in eth hotel univ zara1 zara2; do echo "# needs: $MK/RFT_LOSO_s${s}_$F"; done
  true
}
sim() {   # <seed> <method>
  local s=$1 m=$2 dir=$OUT/sim/s$1/$2
  { needs_rft $s $m; echo "# needs: $CAL"
    echo "set -e"
    echo "mkdir -p $dir && cp $OUT/calibration/calibration.json $dir/"
    echo "EP_SEED=$s $B run --run $dir --device cuda --seeds 5 --reuse --methods $m"
    echo "touch $dir/DONE"; } > $Q/10_sim_s${s}_$m.req
  echo "$dir/DONE"
}
for S in 1 2 3; do
  M=""
  [[ $S != 1 ]] && M+="stars_ep_zs_rft_os1 stars_ep_loso_rft_os1 hyb_blend_ep_zs_rft hyb_orcaf_ep_zs_rft hyb_blend_ep_loso_rft hyb_orcaf_ep_loso_rft "
  for b in ep_zs ep_loso ep_zs_rft ep_loso_rft div_ens_m$S; do M+="hyb_orcas_$b hyb_blendos_$b "; done
  M+="stars_div_ens_m${S}_os1 stars_div_cvae03_m${S}_os1 hyb_blend_div_ens_m$S hyb_orcaf_div_ens_m$S"
  needs=""
  for m in $M; do needs+="# needs: $(sim $S $m)"$'\n'; done
  D=$OUT/closed_loop/s$S
  cat > $Q/90_assemble_s$S.req <<EOF2
$needs
set -e
mkdir -p $D/trajectories && cp $OUT/calibration/calibration.json $D/
cp $HYB/ep$S/trajectories/*.npz $D/trajectories/
cp $DIV/stars_div_*_m${S}_s*.npz $D/trajectories/
cp $OUT/sim/s$S/*/trajectories/*.npz $D/trajectories/
ALL=\$(ls $D/trajectories | sed -E 's/_s[0-9]+\.npz$//' | sort -u | grep -v '^ground_truth$' | tr '\n' ' ')
EP_SEED=$S $B run --run $D --reuse --device cpu --seeds 5 --methods ground_truth \$ALL
EP_SEED=$S $B aggregate --run $D
touch $D/DONE
EOF2
done
ls $Q/*.req | wc -l
