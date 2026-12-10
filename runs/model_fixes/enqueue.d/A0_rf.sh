# Round 4 A: realism-first variant rf = overlap hinge w10 + speed-distribution w0.3 + energy score 0.5 (two rollouts,
# 1,024 nodes), same 6-epoch recipe from ep_rft_tsg_s<k>, last epoch. Matched control: mf_es0_last (two rollouts at
# 1,024 nodes, plain L2, same recipe); also compared with v2 (mf_ovl10_last).
for s in 1 2 3; do
  req A0${s}_ft_rf "bash $G/ft.sh rf $s --rft-overlap-weight 10 --rft-speed-dist-weight 0.3 --rft-energy 0.5 --max-nodes 1024 && python simplenavsim/scripts/mf_last.py mf_rf:mf_rf_last:$s"
  req A1${s}_eval_rf "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_rf_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_rf_last && python simplenavsim/scripts/mf_long.py sim --runs mf_rf_last --train-seeds $s && python simplenavsim/scripts/mf_controlled.py sim --runs mf_rf_last --train-seeds $s" $R/mf_rf_last_s$s/checkpoints/best.pt
done
