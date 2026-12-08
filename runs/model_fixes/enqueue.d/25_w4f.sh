# W4 variant: waypoint direction at the remaining geodesic goal distance (WaypointGoals(far=True), methods *_wpf).
FPB="env FP_OUT=experiments/model_fixes/fp python simplenavsim/scripts/floorplan_bench.py"
for s in 1 2 3; do
  req 25${s}_w4f "$FPB probe-sim --methods fp_nomap_wpf_s$s,fp_map_wpf_s$s,fp_nomap_wall_wpf_s$s,fp_map_wall_wpf_s$s && $FPB sim --methods fp_nomap_wpf_s$s,fp_map_wpf_s$s"
done
