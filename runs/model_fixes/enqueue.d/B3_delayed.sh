# Round 4 B1b (no training): the preferred-speed adapter firing only after N consecutive slow steps (sp<N>:, N = 5 -> 2 s,
# 10 -> 4 s), so short pauses are left to the model; on v2 (N = 5) and rf (N = 5, 10).
for s in 1 2 3; do
  for r in sp5:ep_rft_tsg_v2 sp5:mf_rf_last sp10:mf_rf_last; do n=${r/:/_}
    req B3${s}_$n "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs $r --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only $r && python simplenavsim/scripts/mf_controlled.py sim --runs $r --train-seeds $s && python simplenavsim/scripts/mf_long.py sim --runs $r --train-seeds $s"
  done
done
