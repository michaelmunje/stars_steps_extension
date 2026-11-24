#!/usr/bin/env bash
# Queue status: counts, failures, running requests with the last epoch of their run.
cd /scratch/09865/mmunje/stars-diversity/runs/stars_diversity/queue
echo "req $(ls *.req 2>/dev/null | wc -l)  running $(ls *.running.* 2>/dev/null | wc -l)  done $(ls *.done 2>/dev/null | wc -l)"
for d in *.done; do c=$(cat $d); [ "$c" != 0 ] && echo "FAILED $d ($c)"; done
for r in *.running.*; do [ -e "$r" ] || continue; n=${r%%.running*}; m=$(echo $n | sed -E 's/^[0-9]+_A_//'); \
  e=$(tail -n 1 ../../../experiments/stars_diversity/runs/$m/metrics.jsonl 2>/dev/null | grep -o '"epoch": [0-9]*'); echo "  $n $e"; done
squeue -u $USER -h -o "%i %j %T %M"
