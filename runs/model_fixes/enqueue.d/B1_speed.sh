# Round 4 B1 (no training): test-time preferred-speed adapter (realism.speed_adapter) on v2, matched against v2 itself
# (stem ep_rft_tsg_v2, re-simulated with the current code), and on rf once trained.
for s in 1 2 3; do
  for r in ep_rft_tsg_v2 sp:ep_rft_tsg_v2; do n=${r/:/_}
    req B1${s}_$n "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs $r --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only $r && python simplenavsim/scripts/mf_controlled.py sim --runs $r --train-seeds $s && python simplenavsim/scripts/mf_long.py sim --runs $r --train-seeds $s"
  done
  req B2${s}_sp_rf "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs sp:mf_rf_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only sp:mf_rf_last && python simplenavsim/scripts/mf_controlled.py sim --runs sp:mf_rf_last --train-seeds $s && python simplenavsim/scripts/mf_long.py sim --runs sp:mf_rf_last --train-seeds $s" $R/mf_rf_last_s$s/checkpoints/best.pt
done
