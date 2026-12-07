# W1 overlaps: overlap hinge in RFT (r = 0.3 m, groups excluded), weights 1 and 0.1.
for s in 1 2 3; do
  for v in "ovl1 1.0" "ovl01 0.1"; do set -- $v
    req 1${s}_ft_$1 "bash $G/ft.sh $1 $s --rft-overlap-weight $2"
    req 1${s}_sim_$1 "$SC sim --runs mf_$1 --seeds $s && $SC score --only mf_$1" $R/mf_$1_s$s/DONE
  done
done
