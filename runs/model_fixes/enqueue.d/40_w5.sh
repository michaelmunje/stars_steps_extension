# W5 (and W2) RFT objective: energy score over two rollouts (es, weight 0.5 on the spread = proper score) vs the matched
# two-rollout L2 control (es0). Two rollouts per batch: --max-nodes 1024 for both (memory).
for s in 1 2 3; do
  for v in "es 0.5" "es0 0.0"; do set -- $v
    req 4${s}_ft_$1 "bash $G/ft.sh $1 $s --rft-energy $2 --max-nodes 1024"
    req 4${s}_sim_$1 "$SC sim --set ethucy,steps,ethucy_lone,steps_lone --runs mf_$1 --seeds $s && $SC score --set ethucy,steps,ethucy_lone,steps_lone --only mf_$1" $R/mf_$1_s$s/DONE
  done
done
