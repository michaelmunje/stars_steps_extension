# W4 waypoint goals (no retraining): floor-plan models fp_rft_{nomap,map}_s<k> +- WallConstraint, goal = geodesic
# waypoint (floorplan.WaypointGoals) vs the direct goal (existing runs, linked into experiments/model_fixes/fp).
FPB="env FP_OUT=experiments/model_fixes/fp python simplenavsim/scripts/floorplan_bench.py"
need4=()
for s in 1 2 3; do
  ms=fp_nomap_wp_s$s,fp_map_wp_s$s,fp_nomap_wall_wp_s$s,fp_map_wall_wp_s$s
  req 2${s}_w4_sim "$FPB probe-sim --methods $ms && $FPB sim --methods $ms && touch $M/w4_s$s"
  need4+=($M/w4_s$s)
done
req 29_w4_metrics "$FPB metrics && $FPB probe-metrics && touch $M/w4_metrics" "${need4[@]}"
