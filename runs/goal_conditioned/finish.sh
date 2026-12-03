#!/usr/bin/env bash
# CPU post-processing after the goal-conditioned queue drained (login node): closed-loop metrics (methods already scored
# in the 2026-11-30 eval_runs are copied with --reuse), stats, tables, speed diagnosis, per-scene, open loop.
set -x
cd /scratch/09865/mmunje/stars-final
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate
export PYTHONPATH=src
O=results/goal_conditioned_2026-12-03
stage=${1:-all}
if [[ $stage == all || $stage == closed ]]; then
  for s in ethucy steps; do
    python simplenavsim/scripts/paper_bench.py metrics --set $s --reuse results/paper_revision_2026-11-30/eval_runs/$s/metrics --out $O/$s || echo "FAIL metrics $s"
    python simplenavsim/scripts/paper_bench.py stats --out $O/$s || echo "FAIL stats $s"
  done
  python simplenavsim/scripts/goal_conditioned.py tables --out $O || echo "FAIL tables"
  python simplenavsim/scripts/goal_conditioned.py extra --out $O || echo "FAIL extra"
  python simplenavsim/scripts/goal_conditioned.py speed --out $O || echo "FAIL speed"
fi
if [[ $stage == all || $stage == open ]]; then
  Z="ep_zs_rft_tsg@1,2,3"
  pairs="ep_loso_tsg@1,2,3:$Z;ep_loso_tsg@1,2,3:ep_zs_tsg@1,2,3;ep_scratch_tsg@1,2,3:ep_loso_tsg@1,2,3"
  pairs="$pairs;ep_scratch_rft_tsg@1,2,3:ep_loso_rft_tsg@1,2,3;ep_scratch_rft_tsg@1,2,3:$Z;ep_loso_rft_tsg@1,2,3:$Z;$Z:ep_zs_tsg@1,2,3"
  for n in nossl nonf det frozen prog gbh; do pairs="$pairs;ep_zs_gc_${n}@1,2,3:$Z"; done
  python simplenavsim/scripts/goal_conditioned.py openloop --out ${OPENLOOP_OUT:-$O/openloop} --vs-all 2 \
    --ours "$Z;ep_loso_tsg@1,2,3;ep_zs_tsg@1,2,3;ep_scratch_tsg@1,2,3;ep_scratch_rft_tsg@1,2,3;ep_loso_rft_tsg@1,2,3" \
    --refs "ep_zs_rft_ts@1,2,3;ep_loso@42,1,2,3;ep_zs@42,1,2,3;ep_loso_ts@1,2,3;ep_scratch@0,1,2" --pairs "$pairs" || echo "FAIL openloop"
fi
echo FINISHED
