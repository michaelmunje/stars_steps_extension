#!/usr/bin/env bash
# Requests for runs/long_episodes/queue (run from the worktree root). Each sim request writes one npz per
# (mode, model, seed) and skips finished ones, so a requeued request resumes at the next unfinished run.
cd /scratch/09865/mmunje/stars-longsim
Q=runs/long_episodes/queue; M=runs/long_episodes/markers; mkdir -p $Q $M
L="python simplenavsim/scripts/long_episodes.py"
req() { local name=$1 cmd=$2; shift 2; [ -e $Q/$name.done ] && return
  { echo "# long_episodes request $name"; for n in "$@"; do echo "# needs: $n"; done; echo "$cmd"; } > $Q/$name.req; }
need=()
for mode in recorded synthetic; do
  req ${mode:0:3}_0_base "$L sim --mode $mode --models replay,sfm,orca --seeds 0,1,2 --device cuda && touch $M/${mode}_base"
  need+=($M/${mode}_base)
  for fam in stream stream_map stream_nomap; do for k in 1 2 3; do
    req ${mode:0:3}_1_${fam}_s$k "$L sim --mode $mode --models ${fam}_s$k --seeds 0,1,2 --device cuda && touch $M/${mode}_${fam}_s$k"
    need+=($M/${mode}_${fam}_s$k)
  done; done
done
req z_final "$L stats --workers 64 && $L report && $L figures && $L robot --device cuda && touch $M/final" "${need[@]}"
ls $Q
