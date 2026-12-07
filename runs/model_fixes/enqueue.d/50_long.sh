# Long-episode check (D5 runner, recorded mode, 35 x 4.8-min STEPS windows, rollout seeds 0-2) of the control and
# every candidate, per training seed once its fine-tune is done.
LONG="python simplenavsim/scripts/mf_long.py"
for s in 1 2 3; do
  req 5${s}_long_ctl "$LONG sim --runs wm_ft_nomap --train-seeds $s"
  for n in ovl1 ovl01 spd1 kl02 es es0; do
    req 5${s}_long_$n "$LONG sim --runs mf_$n --train-seeds $s" $R/mf_${n}_s$s/DONE
  done
done
