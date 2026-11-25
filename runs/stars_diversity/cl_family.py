"""Closed-loop summary per sampling family (stars_div_<family>_m<model seed>, 3 model seeds x 5 rollout seeds).

Per window, the expected value over rollout seeds and model seeds (as ethucy_benchmark aggregate does over rollout
seeds); micro ratios over all windows; 95% block-bootstrap CIs (20 s blocks of a recording, resampled within each
scene, 2000 reps; the same resample for every family, so differences are paired). Per-model-seed values show seed
consistency. Kinematics (realism W1 at 8 s): mean +- std over model seeds from metrics/kinematics.csv.

    python runs/stars_diversity/cl_family.py results/stars_diversity_2026-11-23/closed_loop > .../closed_loop/family.md
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

run = Path(sys.argv[1])
raw = pd.read_csv(run / "metrics/per_rollout.csv")
RATIO = {"ade": ("ade_sum", "agents"), "fde": ("fde_sum", "agents"), "contact20": ("contact20_agents", "agents"),
         "agent_collision": ("agents_in_collision", "agents")}
cols = sorted({c for p in RATIO.values() for c in p})
raw["family"] = raw.method.map(lambda m: re.sub(r"_m\d+$", "", m))
raw["model_seed"] = raw.method.map(lambda m: int(re.search(r"_m(\d+)$", m)[1]) if re.search(r"_m\d+$", m) else 0)
FAM = {"stars_div_det": "Deterministic GRU + RFT", "stars_div_ens": "Deep ensemble M=5 + RFT",
       "stars_div_mh": "Multi-hypothesis K=6 + RFT", "stars_div_cvae03": "CVAE KL 0.03 + RFT", "cv": "Constant velocity"}
rng = np.random.default_rng(0)
out = []
for h, frame in raw.groupby("horizon_s"):
    if h not in (4.8, 8.0, 12.0):
        continue
    keys = ["family", "dataset", "block", "scene_id"]
    pw = frame.groupby(keys + ["model_seed"])[cols].mean().groupby(keys)[cols].mean().reset_index()
    blocks = pw[["dataset", "block"]].drop_duplicates()
    draws = {d: rng.integers(0, (blocks.dataset == d).sum(), (2000, (blocks.dataset == d).sum())) for d in blocks.dataset.unique()}
    stats = {}
    for fam, f in pw.groupby("family"):
        if fam not in FAM:
            continue
        tot, boot = 0, 0
        for d, idx in draws.items():
            names = blocks[blocks.dataset == d].block.tolist()
            bs = f[f.dataset == d].groupby("block")[cols].sum().reindex(names, fill_value=0)
            tot = tot + bs.sum()
            boot = boot + pd.DataFrame(bs.to_numpy()[idx].sum(1), columns=cols)
        stats[fam] = {m: (tot[a] / tot[b], (boot[a] / boot[b]).to_numpy()) for m, (a, b) in RATIO.items()}
        seeds = frame[frame.family == fam].groupby("model_seed")[cols].sum()
        per_seed = {m: " ".join(f"{v:.3f}" for v in seeds[a] / seeds[b]) for m, (a, b) in RATIO.items()}
        for m in RATIO:
            p, bt = stats[fam][m]
            out.append({"h": h, "family": fam, "metric": m, "value": p, "lo": np.percentile(bt, 2.5),
                        "hi": np.percentile(bt, 97.5), "per_seed": per_seed[m]})
    for a in stats:
        for b in ("stars_div_det", "stars_div_cvae03"):
            if a == b or b not in stats or a == "cv" or (a == "stars_div_det" and b == "stars_div_cvae03"):
                continue
            for m in RATIO:
                d = stats[a][m][1] - stats[b][m][1]
                out.append({"h": h, "family": f"{a} - {b}", "metric": m, "value": stats[a][m][0] - stats[b][m][0],
                            "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "per_seed": ""})
df = pd.DataFrame(out)
df.to_csv(run / "metrics/family.csv", index=False)
cell = lambda r: f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
print("### Closed loop per sampling family (3 model seeds x 5 rollout seeds; 95% block-bootstrap CI)\n")
print("| family | ADE 4.8 s | ADE 8 s | ADE 12 s | FDE 12 s | contact < 0.2 m (8 s) | agents in collision (8 s) | ADE 8 s per model seed |")
print("|---|---|---|---|---|---|---|---|")
g = lambda fam, m, h: df[(df.family == fam) & (df.metric == m) & (df.h == h)].iloc[0]
for fam, label in FAM.items():
    if fam not in df.family.values:
        continue
    print(f"| {label} | {cell(g(fam, 'ade', 4.8))} | {cell(g(fam, 'ade', 8.0))} | {cell(g(fam, 'ade', 12.0))} | "
          f"{g(fam, 'fde', 12.0).value:.2f} | {g(fam, 'contact20', 8.0).value:.1%} | {g(fam, 'agent_collision', 8.0).value:.1%} | "
          f"{g(fam, 'ade', 8.0).per_seed} |")
print("\n### Paired differences (a - b), 95% block-bootstrap CI (* = excludes 0)\n")
print("| a - b | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.2 m (8 s) |")
print("|---|---|---|---|---|")
star = lambda r: cell(r) + ("" if r.lo <= 0 <= r.hi else " *")
for fam in sorted({f for f in df.family if " - " in f}):
    a, b = fam.split(" - ")
    print(f"| {FAM[a]} − {FAM[b]} | {star(g(fam, 'ade', 4.8))} | {star(g(fam, 'ade', 8.0))} | {star(g(fam, 'ade', 12.0))} | "
          f"{star(g(fam, 'contact20', 8.0))} |")
kin = pd.read_csv(run / "metrics/kinematics.csv")
kin["family"] = kin.method.map(lambda m: re.sub(r"_m\d+$", "", m))
print("\n### Realism at 8 s (Wasserstein-1 to the recorded distributions; mean ± std over model seeds)\n")
print("| family | mean speed (GT {:.3f} m/s) | W1 speed | W1 accel | W1 turning (deg/s) | W1 NN distance |".format(
    kin[kin.method == "ground_truth"].speed_mean.iloc[0]))
print("|---|---|---|---|---|---|")
for fam, label in FAM.items():
    k = kin[kin.family == fam]
    if not len(k):
        continue
    f = lambda c: f"{k[c].mean():.3f}" + (f" ± {k[c].std(ddof=1):.3f}" if len(k) > 1 else "")
    print(f"| {label} | {f('speed_mean')} | {f('speed_w1_vs_gt')} | {f('acceleration_w1_vs_gt')} | {f('turning_w1_vs_gt')} | {f('nn_distance_w1_vs_gt')} |")
