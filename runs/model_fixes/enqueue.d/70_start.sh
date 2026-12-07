# W2/W3 start-up failure: RFT windows with a "starter" (standing at t0, > 1 m away by the end of its future) drawn 5x
# as often (--rft-start-oversample 4). Lowest priority (queued after the other candidates).
for s in 1 2 3; do
  req 7${s}_ft_st4 "bash $G/ft.sh st4 $s --rft-start-oversample 4"
  req 7${s}_sim_st4 "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_st4 --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_st4" $R/mf_st4_s$s/DONE
  req 7${s}_long_st4 "python simplenavsim/scripts/mf_long.py sim --runs mf_st4 --train-seeds $s" $R/mf_st4_s$s/DONE
  req 7${s}_probe_st4 "python simplenavsim/scripts/mf_controlled.py sim --runs mf_st4 --train-seeds $s" $R/mf_st4_s$s/DONE
done
