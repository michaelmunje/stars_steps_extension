# W1 overlaps: overlap hinge in RFT (r = 0.3 m, groups excluded), weights 1 and 10 (0.1 replaced: the measured hinge is ~4e-4 m per agent-step, ~1e-3 of the rollout loss).
for s in 1 2 3; do
  for v in "ovl1 1.0" "ovl10 10.0"; do set -- $v
    req 1${s}_ft_$1 "bash $G/ft.sh $1 $s --rft-overlap-weight $2"
    req 1${s}_sim_$1 "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_$1 --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_$1" $R/mf_$1_s$s/DONE
  done
done
