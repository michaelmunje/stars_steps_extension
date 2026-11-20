#!/usr/bin/env bash
# GPU smoke test of every new model type (tiny runs) + throughput benchmark. Outputs under smoke_* names.
set -x
cd /scratch/09865/mmunje/stars-diversity
S=runs/stars_diversity
for d in "det:--decoder deterministic" "mh:--decoder multihyp" "lin:--decoder linear" "cv:--decoder cvae --cvae-latent-dim 64 --kl-weight 0.03"; do
  n=${d%%:*}; fl=${d#*:}
  EPOCHS=2 bash $S/stagea.sh smoke_${n}_s1 1 1 $fl --max-batches 20 || echo "FAIL stagea $n"
done
# throughput (training steps only)
for d in "det:--decoder deterministic" "mh:--decoder multihyp" "cv:--decoder cvae --cvae-latent-dim 64 --kl-weight 0.03"; do
  n=${d%%:*}; fl=${d#*:}
  python -m baselines.train_stars_ma --phase forecast --config configs/stars_ma/four_no_ethucy.yaml \
    --encoder-checkpoint /scratch/09865/mmunje/stars-ablation/experiments/stars_ablation/ssl/E3_s1_long/checkpoints/best.pt \
    --encoder-mode finetune --decoder-hidden-dim 512 --max-nodes 4096 --knn 24 --radius 10 --benchmark 150 $fl \
    --run-dir experiments/stars_diversity/smoke_bench_$n 2>&1 | grep -E "epoch_seconds|nodes_per_second" | tail -n 2
done
BASE=smoke_det PREFIX=smoke_moe EXTRA="--max-batches 10" bash $S/expert.sh madras 1 2 || echo "FAIL expert"
BASE=smoke_det PREFIX=smoke_moe2 EXTRA="--max-batches 10" bash $S/expert.sh madras 1 2 || echo "FAIL expert2"
bash $S/loso.sh smoke_mh_s1 1 --max-batches 5 || echo "FAIL loso mh"
bash $S/loso.sh smoke_det_s1 1 --max-batches 5 || echo "FAIL loso det"
python - <<'PY'
import torch, numpy as np
from pathlib import Path
from forecast_bench.diversity import load_mixture, gate_data, train_gate, Gate
from forecast_bench.predict import stars, to_store
from forecast_bench.windows import ROOT, load
from forecast_bench.finetune_stars_loo import fold_windows
from baselines.stars_ma_batch import build_batch, node_budget_batches
from data import CANONICAL_DT
root = ROOT / "experiments/forecast_bench"
L = root / "diversity/loso"
members = [L / "smoke_det_s1/eth/best.pt", L / "smoke_mh_s1/eth/best.pt"]
w = load(root / "windows/ethucy_eth.npz")
for assign in ("agent", "scene"):
    mix, payload = load_mixture(members, "cuda", None, assign)
    for os_, mode in ((1, False), (4, False), (1, True)):
        p = stars(w, None, "cuda", 20, 8192, mode=mode, oversample=os_, loaded=(mix, payload))
        print(assign, os_, mode, p.shape, float(np.abs(p).mean()))
# gate on a fold's val split with the two LOSO models
from baselines.train_stars_ma import load_forecaster
base = load_forecaster(Path("experiments/stars_diversity/runs/smoke_det_s1/checkpoints/best.pt"), torch.device("cuda"))[0].eval()
ex = [load_forecaster(m, torch.device("cuda"))[0].eval() for m in members]
store = to_store(fold_windows("eth", "val"), "cuda")
build = lambda s, ww: build_batch(s, ww.to(s.device), dt=CANONICAL_DT, knn=24, radius=10)
f, e = gate_data(base, ex, store, node_budget_batches(store.sizes, 8192, shuffle=False), build)
g, st = train_gate(f, e, steps=300)
print("gate", f.shape, e.shape, {k: v for k, v in st.items() if k != "log"})
PY
python -m forecast_bench.diversity gate --base experiments/stars_diversity/runs/smoke_det_s1/checkpoints/best.pt \
  --experts experiments/stars_diversity/runs/smoke_moemadras_s1/checkpoints/best.pt,experiments/stars_diversity/runs/smoke_det_s1/checkpoints/best.pt \
  --data pretrain --out experiments/stars_diversity/smoke_gate.pt || echo "FAIL gate pretrain"
echo SMOKE DONE
