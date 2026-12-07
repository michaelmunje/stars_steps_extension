#!/usr/bin/env bash
# Follow-up requests (2026-12-07): robot-aware entry check, robot smoke (entry rule off/on), CMA-ES atrium pilot.
cd /scratch/09865/mmunje/stars-longsim
Q=runs/long_episodes/queue; M=runs/long_episodes/markers; mkdir -p $Q $M
L="python simplenavsim/scripts/long_episodes.py"; P="python simplenavsim/scripts/atrium_cmaes.py"
req() { local name=$1 cmd=$2; shift 2; [ -e $Q/$name.done ] && return
  { echo "# long_episodes request $name"; for n in "$@"; do echo "# needs: $n"; done; echo "$cmd"; } > $Q/$name.req; }
PIL="--generations 10 --population 16 --train-per-kind 16 --val-per-kind 16 --validate-every 5 --refresh 5 --duration 60"
req f1_cmaes_stream "$P train --crowd stream_s1 $PIL --device cuda && touch $M/cmaes_stream"
req f1_cmaes_orca "$P train --crowd orca $PIL --device cuda && touch $M/cmaes_orca"
req f2_robot "$L robot --robot-aware both --device cuda && touch $M/robot2"
req f3_identity "LONG_EP_OUT=runs/long_episodes/out_check $L sim --mode recorded --models sfm,orca,stream_s1,stream_map_s1 --seeds 0 --device cuda && python simplenavsim/scripts/long_episodes_identity.py > runs/long_episodes/identity.txt && touch $M/identity"
req f4_test_stream "$P test --crowd stream_s1 --duration 60 --test 24 --device cuda && touch $M/test_stream" $M/cmaes_stream $M/cmaes_orca
req f4_test_orca "$P test --crowd orca --duration 60 --test 24 --device cuda && touch $M/test_orca" $M/cmaes_stream $M/cmaes_orca
req f5_report "$P report && touch $M/followup" $M/test_stream $M/test_orca $M/robot2 $M/identity $M/identity2
ls $Q/*.req
