# Round 9: non-reactive agents in RFT (--rft-nonreactive 0.25: a quarter of the fully recorded agents replay their
# recorded future in every training rollout; the others must avoid them; overlap hinge on). From rf (rf's losses) and
# v2 (hinge 10); matched controls = the round-6 controls mf_rfc / mf_v2c (identical 6-epoch fine-tunes, no change).
# Evaluation with always_social: scorecard + lone (fx:), D1 probe incl. "charge" (fx:), long episodes (fxsp10:),
# blind-robot test (mf_simrobot.py, D9's thor_simrobot).
RF="--rft-overlap-weight 10 --rft-speed-dist-weight 0.3 --rft-energy 0.5 --max-nodes 1024"
V2="--rft-overlap-weight 10"
for s in 1 2 3; do
  for v in "rfnr rf" "v2nr ovl10"; do set -- $v; n=$1; init=$2
    flags=$RF; [ $init == ovl10 ] && flags=$V2
    req F0${s}_ft_$n "INIT=$R/mf_${init}_last_s$s/checkpoints/best.pt bash $G/ft.sh $n $s $flags --rft-nonreactive 0.25 && python simplenavsim/scripts/mf_last.py mf_$n:mf_${n}_last:$s"
  done
  for m in rfnr rfc v2nr v2c; do
    req F1${s}_eval_$m "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs fx:mf_${m}_last --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only fx:mf_${m}_last && python simplenavsim/scripts/mf_controlled.py sim --runs fx:mf_${m}_last --train-seeds $s && python simplenavsim/scripts/mf_simrobot.py sim --policy blind --models ckfx_mf_${m}_last_s$s --name blind_${m}_s$s && python simplenavsim/scripts/mf_long.py sim --runs fxsp10:mf_${m}_last --train-seeds $s" $R/mf_${m}_last_s$s/checkpoints/best.pt
  done
done
