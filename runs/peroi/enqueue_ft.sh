#!/usr/bin/env bash
# Step 4 requests (results/peroi_2026-12-07): training (2_*) then the closed-loop evaluation of each run on robot_test
# (3_*, waits for the run's DONE). Breadth-first by seed. Re-running skips requests that exist in any state.
cd /scratch/09865/mmunje/stars-peroi
G=runs/peroi; Q=$G/queue; R=experiments/stars_ma/runs
req() {
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
for s in 1 2 3; do
  for f in 100 001 010 050 005 025; do
    for a in ft ftnt scr; do
      req 2_s${s}_${a}_f$f "bash $G/ft.sh $a $f $s"
      req 3_s${s}_${a}_f$f "python simplenavsim/scripts/peroi_bench.py sim --set robot_test --methods run_peroi_${a}_f${f}_s$s" $R/peroi_${a}_f${f}_s$s/DONE
    done
  done
done
# controls for the full-data fine-tunes: robot-blind and mirrored robot (does fine-tuning teach a robot-specific response?)
for s in 1 2 3; do
  for a in ft ftnt scr; do
    for c in blind mirror; do
      req 3c_s${s}_${a}_f100_$c "python simplenavsim/scripts/peroi_bench.py sim --set robot_test --methods run_peroi_${a}_f100_${c}_s$s" $R/peroi_${a}_f100_s$s/DONE
    done
  done
done
ls $Q/*.req | wc -l
