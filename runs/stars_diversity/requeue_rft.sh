#!/usr/bin/env bash
# Requeue failed RFT requests with the sequential-fold script (rft3.sh).
cd /scratch/09865/mmunje/stars-diversity/runs/stars_diversity/queue
for d in 06_rft_*.done; do [ -e "$d" ] || continue; [ "$(cat $d)" = 0 ] && continue
  n=${d%.done}; m=${n#06_rft_}; mv $n.log $n.log.failed.$(date +%H%M%S); rm $d
  printf "# needs: experiments/forecast_bench/diversity/loso/$m/DONE\nbash runs/stars_diversity/rft3.sh $m\n" > $n.req; echo "requeued $m"; done
