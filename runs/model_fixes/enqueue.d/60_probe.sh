# D1 perturbation probe (ETH/UCY, rule most; seen_most + stop / veer / fast, 5 rollouts, deterministic kernels) of the
# control and every candidate, per training seed.
CTL="python simplenavsim/scripts/mf_controlled.py"
for s in 1 2 3; do
  req 6${s}_probe_ctl "$CTL sim --runs wm_ft_nomap --train-seeds $s"
  for n in ovl1 ovl01 spd1 kl02 es es0; do
    req 6${s}_probe_$n "$CTL sim --runs mf_$n --train-seeds $s" $R/mf_${n}_s$s/DONE
  done
done
