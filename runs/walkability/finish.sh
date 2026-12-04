#!/usr/bin/env bash
# CPU post-processing of the walkability study: metrics (baselines copied from goal_conditioned_2026-12-03 via --reuse),
# off-walkable diagnostics of the new rows, summary tables (matched 2 rollout seeds) and figures.
set -euo pipefail
cd /scratch/09865/mmunje/stars-final
O=results/walkability_2026-12-04; G=results/goal_conditioned_2026-12-03
NEW=stream_goal_map_s1,stream_goal_map_s2,stream_goal_map_s3,stream_goal_ftctl_s1,stream_goal_ftctl_s2,stream_goal_ftctl_s3
for set in ethucy steps; do
  python simplenavsim/scripts/paper_bench.py metrics --set $set --out $O/$set --reuse $G/$set/metrics
  python simplenavsim/scripts/walkability.py diag --set $set --traj $O/$set/trajectories --methods $NEW --max-seeds ${ROLLOUTS:-2} --out $O/$set/offwalk
done
python simplenavsim/scripts/walkability.py summary --out $O --rollouts ${ROLLOUTS:-2}
for set in ethucy steps; do   # off-walkable stats incl. the new rows (bar chart input)
  mkdir -p $O/all_offwalk/$set
  python - <<P
import pandas as pd
a = pd.read_csv("$O/baseline/$set/offwalk_per_window.csv.gz"); b = pd.read_csv("$O/$set/offwalk/offwalk_per_window.csv.gz")
f = pd.concat([a, b]); f = f[~f.method.str.startswith("stream_") | (f.seed < ${ROLLOUTS:-2})]
f.to_csv("$O/all_offwalk/$set/offwalk_per_window.csv.gz", index=False)
P
  python simplenavsim/scripts/walkability.py diagstats --out $O/all_offwalk/$set
done
python simplenavsim/scripts/walkability_figs.py offwalk --out $O --stats-dir $O/all_offwalk --name offwalk_rates_all
python simplenavsim/scripts/walkability_figs.py compare --out $O
python simplenavsim/scripts/walkability_figs.py beforeafter --out $O
