# Matched last-epoch protocol (mf_last.py): every candidate and the control at epoch 6, all checks per (run, seed).
for s in 1 2 3; do
  for n in ctl es es0 spd1 ovl1 ovl10 kl02 st4; do
    req 8${s}_last_$n "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_${n}_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_${n}_last && python simplenavsim/scripts/mf_long.py sim --runs mf_${n}_last --train-seeds $s && python simplenavsim/scripts/mf_controlled.py sim --runs mf_${n}_last --train-seeds $s"
  done
done
