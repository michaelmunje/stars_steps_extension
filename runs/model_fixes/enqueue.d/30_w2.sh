# W2 under-speed: (a) lower KL weight in the fine-tune (0.0799 -> 0.02); (b) speed-distribution (W1) term, weight 1.
for s in 1 2 3; do
  for v in "spd1 --rft-speed-dist-weight 1.0" "kl02 --kl-weight 0.02"; do set -- $v; n=$1; shift
    req 3${s}_ft_$n "bash $G/ft.sh $n $s $*"
    req 3${s}_sim_$n "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_$n --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_$n" $R/mf_${n}_s$s/DONE
  done
done
