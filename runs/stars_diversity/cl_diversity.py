"""Rollout diversity in closed loop: per window and simulated agent, the mean pairwise distance between the positions of
the 5 rollouts (rollout seeds 0-4) at 4.8 / 8 / 12 s (steps 12 / 20 / 30; windows that long only); mean over agents (all simulated agents),
then mean +- std over the model seeds of a family (stars_div_<family>_m<seed>). Markdown table on stdout.

    python runs/stars_diversity/cl_diversity.py results/stars_diversity_2026-11-23/closed_loop
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
steps = {"4.8 s": 12, "8 s": 20, "12 s": 30}
methods = sorted({re.sub(r"_s\d+$", "", p.stem) for p in (run / "trajectories").glob("stars_div_*_s*.npz")})
values = {}
for m in methods:
    files = [np.load(run / "trajectories" / f"{m}_s{s}.npz") for s in range(5)]
    out = {}
    for label, t in steps.items():
        d = []
        for key in files[0].files:
            if files[0][key].shape[1] < t:   # window shorter than this horizon (end of recording)
                continue
            x = np.stack([f[key][:, t - 1] for f in files])                      # [5, N, 2]
            pair = [np.linalg.norm(x[a] - x[b], axis=-1) for a, b in itertools.combinations(range(5), 2)]
            d.append(np.nanmean(pair, 0))
        out[label] = float(np.nanmean(np.concatenate(d)))
    values[m] = out
print("| family | " + " | ".join(f"rollout diversity at {k} (m)" for k in steps) + " |")
print("|---|" + "---|" * len(steps))
for fam in sorted({re.sub(r"_m\d+$", "", m) for m in methods}):
    rows = [values[m] for m in methods if re.sub(r"_m\d+$", "", m) == fam]
    cells = [f"{np.mean([r[k] for r in rows]):.3f} ± {np.std([r[k] for r in rows], ddof=1) if len(rows) > 1 else 0:.3f}" for k in steps]
    print(f"| {fam} ({len(rows)} model seeds) | " + " | ".join(cells) + " |")
