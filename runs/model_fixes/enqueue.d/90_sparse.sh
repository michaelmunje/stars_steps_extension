# Next single change (lone-agent slowdown / start-up failure, present before RFT): sparse + starter window oversampling
# in a short continued teacher-forced stage + RFT (ss.sh ss) vs the matched control without oversampling (ss.sh cs).
for s in 1 2 3; do
  for a in ss cs; do
    req 9${s}_train_$a "bash $G/ss.sh $a $s"
    req 9${s}_eval_$a "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_${a}B_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_${a}B_last && python simplenavsim/scripts/mf_long.py sim --runs mf_${a}B_last --train-seeds $s && python simplenavsim/scripts/mf_controlled.py sim --runs mf_${a}B_last --train-seeds $s" $R/mf_${a}B_last_s$s/checkpoints/best.pt
  done
done
