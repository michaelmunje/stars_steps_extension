#!/usr/bin/env bash
# Put failed requests (exit code != 0) back in the queue; their log is kept as <name>.log.failed.<time>.
cd /scratch/09865/mmunje/stars-fixes/runs/model_fixes/queue
for d in *.done; do [ -e "$d" ] || continue; n=${d%.done}; [ "$(cat $d)" == 0 ] && continue
  [ -f $n.cmd ] || true; mv $n.log ../queue_failed/$n.log.$(date +%H%M%S) 2>/dev/null; rm $d
  # recreate the request from the enqueue scripts
done
cd ..; bash enqueue.sh >/dev/null
