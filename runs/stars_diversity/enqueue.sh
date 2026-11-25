#!/usr/bin/env bash
# Write every request of the study into runs/stars_diversity/queue (existing requests are kept). Name order is the
# priority among runnable requests; "# needs:" lines hold a request back until those files exist.
cd /scratch/09865/mmunje/stars-diversity/runs/stars_diversity
Q=queue; R=experiments/stars_diversity/runs; L=experiments/forecast_bench/diversity/loso; G=experiments/forecast_bench/diversity/gates
req() {  # req <name> <command> [needs...]
  local name=$1 cmd=$2; shift 2
  [[ -e $Q/$name.req || -e $Q/$name.done || -n $(ls $Q/$name.running.* 2>/dev/null) ]] && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "$cmd"; } > $Q/$name.req
}
ssl() { echo $(( ($1 - 1) % 3 + 1 )); }
EXPERTS="steps ptdpes madras grand_central"
# ---- stage A (4 datasets, 20 epochs) and LOSO + predictions per model
stage() {  # stage <prio> <model> <seed> <ssl seed> <flags>
  req $1_A_$2 "bash runs/stars_diversity/stagea.sh $2 $3 $4 $5"
  req 05_loso_$2 "bash runs/stars_diversity/loso.sh $2 $4" $R/$2/DONE
}
for s in 1 2 3 4 5; do stage 10 det_s$s $s $(ssl $s) "--decoder deterministic"; done
for s in 1 2 3; do stage 11 mh_s$s $s $s "--decoder multihyp --modes 6"; done
for s in 1 2 3; do stage 12 cvae03_s$s $s $s "--decoder cvae --cvae-latent-dim 64 --kl-weight 0.03"; done
stage 13 cvae08_s1 1 1 "--decoder cvae --cvae-latent-dim 64 --kl-weight 0.0799"
for s in $(seq 6 15); do stage 14 det_s$s $s $(ssl $s) "--decoder deterministic"; done
for s in 1 2 3; do stage 15 lin_s$s $s $s "--decoder linear"; done
for s in 1 2 3 4 5; do stage 16 bag_s$s $s $(ssl $s) "--decoder deterministic --train-fraction 0.65 --subset-seed $s"; done
# ---- no node features (seed 1): SSL encoder E3nf, then stage A + LOSO
req 17_ssl_E3nf_s1 "bash runs/stars_diversity/ssl_nf.sh 1"
req 18_A_nf_s1 "ENC=experiments/stars_ablation/ssl/E3nf_s1_long/checkpoints/best.pt bash runs/stars_diversity/stagea.sh nf_s1 1 1 --decoder deterministic" \
  experiments/stars_ablation/ssl/E3nf_s1_long/DONE
req 05_loso_nf_s1 "bash runs/stars_diversity/loso.sh nf_s1 1" $R/nf_s1/DONE
# ---- mixture of experts: experts from det_s<s>, LOSO per expert, gates, predictions
for s in 1 2 3; do
  needs=(); fneeds=()
  for e in $EXPERTS; do
    m=moe${e//_/}_s$s; ep=$([[ $e == steps || $e == ptdpes ]] && echo 5 || echo 20)
    req 04_expert_$m "bash runs/stars_diversity/expert.sh $e $s $ep" $R/det_s$s/DONE
    req 05_loso_$m "bash runs/stars_diversity/loso.sh $m $s" $R/$m/DONE
    needs+=($R/$m/DONE); fneeds+=($L/$m/DONE)
  done
  req 03_gate_s$s "bash runs/stars_diversity/gate.sh $s pretrain" ${needs[@]}
  req 03_gatefit_s$s "bash runs/stars_diversity/gate.sh $s fold" ${fneeds[@]}
  req 02_pred_moe_s$s "bash runs/stars_diversity/predict.sh mix_moe_s${s}_os4 mix_moe_s$s mix_moe_s${s}_mode mix_moeuni_s${s}_os4 mix_moe_scene_s${s}_os4" ${fneeds[@]} $G/moe_s$s.pt
  req 02_pred_moefit_s$s "bash runs/stars_diversity/predict.sh mix_moefit_s${s}_os4 mix_moefit_s${s}_mode" ${fneeds[@]} $G/moe_s${s}_zara2.pt
done
# ---- ensembles: realisation r = members 5r-4..5r
for r in 1 2 3; do
  needs=(); for i in $(seq $((5*r-4)) $((5*r))); do needs+=($L/det_s$i/DONE); done
  req 02_pred_ens_s$r "bash runs/stars_diversity/predict.sh mix_ens_s${r}_os4 mix_ens_s$r mix_ens_s${r}_mode mix_ens_scene_s${r}_os4 mix_ens3_s${r}_os4" ${needs[@]}
done
needs=(); for i in 1 2 3 4 5; do needs+=($L/bag_s$i/DONE); done
req 02_pred_bag_s1 "bash runs/stars_diversity/predict.sh mix_bag_s1_os4 mix_bag_s1 mix_bag_s1_mode" ${needs[@]}
ls $Q/*.req | wc -l
