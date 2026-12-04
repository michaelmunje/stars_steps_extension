#!/usr/bin/env bash
# Request files of the SocialVAE closed-loop RFT study (results/socialvae_rft_2026-12-04), breadth-first by seed
# (every seed-1 request sorts before seed 2's). Requests wait for their "# needs:" files; re-running skips requests
# that exist in any state.
#   0*: the RFT code with 0 epochs (init checkpoints) and its closed-loop sims (must equal the socialvae row)
#   <s>a: RFT runs (x1 = execute 1 per re-plan, x4 = execute 4) per ETH/UCY fold (official LOSO init) and STEPS
#   <s>b: closed-loop sims (paper_bench, 5 rollout seeds); <s>c: open-loop K = 20 predictions on the ETH/UCY folds
cd /scratch/09865/mmunje/stars-final
G=runs/socialvae_rft; Q=$G/queue; E=experiments/socialvae_rft; O=results/socialvae_rft_2026-12-04
T="eth hotel univ zara1 zara2 steps"
req() {   # req NAME "command" [needs...]
  local name=$1 cmd=$2; shift 2
  ls $Q/$name.* >/dev/null 2>&1 && return
  { for n in "$@"; do echo "# needs: $n"; done; echo "set -e"; echo "$cmd"; } > $Q/$name.req
}
init() { [[ $1 == steps ]] && echo steps || echo official:$1; }
sim() { echo "python simplenavsim/scripts/paper_bench.py sim --set $1 --methods $2 --out $O/$1"; }
need0=(); for t in $T; do
  req 0a_e0_$t "python -m forecast_bench.finetune_socialvae_rft --init $(init $t) --epochs 0 --out $E/x4_e0/$t"
  need0+=($E/x4_e0/$t/summary.json)
done
for set in ethucy steps; do req 0b_sim_rft0_$set "$(sim $set socialvae_rft0) --seeds 2" "${need0[@]}"; done
for s in 1 2 3; do
  for v in x1 x4; do
    st=${v#x}; nf=()
    for t in $T; do
      req ${s}a_${v}_$t "python -m forecast_bench.finetune_socialvae_rft --init $(init $t) --stride $st --seed $s --out $E/${v}_s$s/$t"
      [[ $t != steps ]] && nf+=($E/${v}_s$s/$t/summary.json)
    done
    m=socialvae_rft$([[ $v == x1 ]] && echo _x1)_s$s
    req ${s}b_sim_${v}_ethucy "$(sim ethucy $m)" "${nf[@]}"
    req ${s}b_sim_${v}_steps "$(sim steps $m)" $E/${v}_s$s/steps/summary.json
    req ${s}c_ol_${v} "python simplenavsim/scripts/socialvae_rft.py openloop --run ${v}_s$s" "${nf[@]}"
  done
done
req 0c_ol_e0 "python simplenavsim/scripts/socialvae_rft.py openloop --run x4_e0" "${need0[@]}"
ls $Q/*.req | wc -l
