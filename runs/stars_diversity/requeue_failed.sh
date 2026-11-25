#!/usr/bin/env bash
# Requeue failed (non-zero .done) RFT and LOSO requests; old logs kept as *.log.failed.<time>. Others are only reported.
cd /scratch/09865/mmunje/stars-diversity/runs/stars_diversity/queue
L=experiments/forecast_bench/diversity/loso; R=experiments/stars_diversity/runs
for d in *.done; do [ -e "$d" ] || continue; [ "$(cat $d)" = 0 ] && continue
  n=${d%.done}
  case $n in
    06_rft_*) m=${n#06_rft_}; cmd="# needs: $L/$m/DONE
bash runs/stars_diversity/rft3.sh $m";;
    05_loso_*) m=${n#05_loso_}; s=${m##*_s}; cmd="# needs: $R/$m/DONE
bash runs/stars_diversity/loso.sh $m $(( (s - 1) % 3 + 1 ))";;
    *) echo "FAILED (not requeued) $n"; continue;;
  esac
  mv $n.log $n.log.failed.$(date +%H%M%S); rm $d; echo "$cmd" > $n.req; echo "requeued $n"
done
