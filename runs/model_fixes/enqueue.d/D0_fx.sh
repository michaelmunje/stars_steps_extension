# Round 7: decoder social layer also for edge-less batches (decoder.always_social, no training), on STREAM †, v2, rf,
# and rf + sp10; all four sets (the lone sets are the target; ETH/UCY / STEPS check that nothing else changes).
for s in 1 2 3; do
  for r in fx:ep_rft_tsg fx:ep_rft_tsg_v2 fx:mf_rf_last fxsp10:mf_rf_last; do t=${r/:/_}
    req D0${s}_$t "$SC sim --set ethucy_lone,steps_lone,ethucy,steps --runs $r --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only $r"
  done
done
