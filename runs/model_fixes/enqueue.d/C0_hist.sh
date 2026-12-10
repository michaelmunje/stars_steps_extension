# Round 6 (B2): longer-history node features (baselines.history; --hist-features, zero-initialised) in a 6-epoch
# fine-tune from rf (mf_rf_last, rf's own losses: hinge 10 + speed 0.3 + energy 0.5, 1,024 nodes) and from v2
# (mf_ovl10_last, hinge 10), each vs the matched control = the same fine-tune without the features. Last epoch.
RF="--rft-overlap-weight 10 --rft-speed-dist-weight 0.3 --rft-energy 0.5 --max-nodes 1024"
V2="--rft-overlap-weight 10"
for s in 1 2 3; do
  for v in "rfh rf --hist-features" "rfc rf" "v2h ovl10 --hist-features" "v2c ovl10"; do set -- $v; n=$1; init=$2; shift 2
    flags=$RF; [ $init == ovl10 ] && flags=$V2
    req C0${s}_ft_$n "INIT=$R/mf_${init}_last_s$s/checkpoints/best.pt bash $G/ft.sh $n $s $flags $* && python simplenavsim/scripts/mf_last.py mf_$n:mf_${n}_last:$s"
    for r in mf_${n}_last sp10:mf_${n}_last; do t=${r/:/_}
      req C1${s}_eval_$t "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs $r --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only $r && python simplenavsim/scripts/mf_controlled.py sim --runs $r --train-seeds $s && python simplenavsim/scripts/mf_long.py sim --runs $r --train-seeds $s" $R/mf_${n}_last_s$s/checkpoints/best.pt
    done
  done
done
