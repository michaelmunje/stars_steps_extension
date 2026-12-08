# Re-run of the ss / cs evaluation under lower-case aliases mf_{ss,cs}b_last (paper_bench method names are lower case).
for s in 1 2 3; do
  for a in ss cs; do
    req 97${s}_eval_$a "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_${a}b_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_${a}b_last && python simplenavsim/scripts/mf_long.py sim --runs mf_${a}b_last --train-seeds $s && python simplenavsim/scripts/mf_controlled.py sim --runs mf_${a}b_last --train-seeds $s" $R/mf_${a}b_last_s$s/checkpoints/best.pt
  done
done
