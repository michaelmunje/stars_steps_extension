# Round 8 (test-time only): adapter variants on rf with always_social: fxsp10 (current recommendation), fxsp10m (median
# target), fxsp10s (target x0.9), fxsp10c (no rescaling with a neighbour within 1.5 m). Long episodes, scorecard, lone.
for s in 1 2 3; do
  for r in fxsp10:mf_rf_last fxsp10m:mf_rf_last fxsp10s:mf_rf_last fxsp10c:mf_rf_last; do t=${r/:/_}
    req E0${s}_$t "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs $r --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only $r && python simplenavsim/scripts/mf_long.py sim --runs $r --train-seeds $s"
  done
done
