# W2 follow-up: speed-distribution term at weight 0.3 (weight 1 fixed speed / freezing but raised ADE 8 s by +0.054 m),
# same ft recipe, last epoch, vs mf_ctl_last.
for s in 1 2 3; do
  req 95${s}_ft_spd03 "bash $G/ft.sh spd03 $s --rft-speed-dist-weight 0.3 && python simplenavsim/scripts/mf_last.py mf_spd03:mf_spd03_last:$s"
  req 96${s}_eval_spd03 "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_spd03_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_spd03_last && python simplenavsim/scripts/mf_long.py sim --runs mf_spd03_last --train-seeds $s && python simplenavsim/scripts/mf_controlled.py sim --runs mf_spd03_last --train-seeds $s" $R/mf_spd03_last_s$s/checkpoints/best.pt
done
