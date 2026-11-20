#!/usr/bin/env bash
# bash runs/stars_diversity/ssl_nf.sh <seed>: SSL encoder E3nf = E3 (per-window graphs, 24-NN / 10 m, native rate) without
# node motion features (--edge-only), same schedule as E3_s*_long (15 epochs + 25-epoch warm restart, beta 0.9).
set -uo pipefail
cd /scratch/09865/mmunje/stars-diversity
S=$1; D=experiments/stars_ablation/ssl
[ -f $D/E3nf_s${S}_long/DONE ] && exit 0
if ! grep -q '"status": "complete"' $D/E3nf_s$S/status.json 2>/dev/null; then
  RUN=E3nf_s$S bash runs/stars_ablation/ssl.sh E3 $S --edge-only
  grep -q '"status": "complete"' $D/E3nf_s$S/status.json || exit 1
fi
RUN=E3nf_s${S}_long bash runs/stars_ablation/ssl.sh E3 $S --edge-only --init-checkpoint $D/E3nf_s$S/checkpoints/best.pt \
  --epochs 25 --beta-warmup-epochs 0
grep -q '"status": "complete"' $D/E3nf_s${S}_long/status.json || exit 1
touch $D/E3nf_s${S}_long/DONE
