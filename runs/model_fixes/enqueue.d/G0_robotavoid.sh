# Round 10 (test-time, optional safety layer, NOT part of STREAM): ORCA on pedestrian-robot pairs only, trigger 0.55 m
# (soft-filter equivalent for the 0.3 m robot) and 1.0 m, on rf + sp10 + always_social; blind-robot test, and robot-free
# long episodes to confirm no effect without a robot.
for s in 1 2 3; do
  req G0${s}_blind "python simplenavsim/scripts/mf_simrobot.py sim --policy blind --models ckfxsp10_mf_rf_last_s$s,ckfxsp10ra55_mf_rf_last_s$s,ckfxsp10ra100_mf_rf_last_s$s --name blindra_s$s"
  req G1${s}_long "python simplenavsim/scripts/mf_long.py sim --runs fxsp10ra100:mf_rf_last --train-seeds $s"
done
