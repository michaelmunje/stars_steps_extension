#!/usr/bin/env python3
"""Compute the CIs/metrics that no existing result file holds, from SAVED prediction files only (CPU, no training,
no simulation), with the repository's unchanged scoring code.

1. Ablation-ladder paired 95% block-bootstrap CIs (``forecast_bench.protocol.paired``: blocks of 50 consecutive
   window starts of one recording, resampled within each fold, 2000 reps, same blocks for both sides; each side =
   per-agent mean over its listed seeds; 5-fold mean). Inputs: the ladder's saved predictions
   ``stars-ablation/experiments/forecast_bench/preds/ethucy_<fold>/abl_*_s<seed>.npz`` and the CV predictions of the
   protocol run; windows are byte-identical across the worktrees (md5 checked below). Pooled (seeds 1,2,3) and
   per-seed (seed s vs seed s; CV has no seed) comparisons. -> ../computed/ladder_paired.csv
2. Ground-truth contact rates under the Table-2 (``protocol.per_agent``/``ci``) definition: share of (scored agent,
   sample) pairs whose closest approach to another scored agent of the same window over the 12 future steps is
   < 0.2 / < 0.4 m, pairs that walk as an observed group excluded, agents alone in their window skipped; 5-fold mean.
   -> ../computed/gt_contacts_protocol_def.csv
3. (stage ``diffusion``) Open-loop paired CIs of the STEPS-only diffusion decoders vs their STEPS-only CVAE base
   (n = 1 checkpoint each; saved predictions of the protocol run). -> ../computed/diffusion_paired.csv

Run (from the stars-final worktree root):
    PYTHONPATH=src /scratch/09865/mmunje/trajectory_forecasting/.venv/bin/python \
        results/paper_export_2026-11-27/scripts/compute_missing.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_bench import protocol as P
from forecast_bench.windows import FOLDS, load

R = Path("/scratch/09865/mmunje")
ABL = R / "stars-ablation/experiments/forecast_bench"
PROT = R / "stars-ethucy-protocol/experiments/forecast_bench"
OUT = Path(__file__).resolve().parents[1] / "computed"

RUNGS = {"L0": "abl_L0long", "L1": "abl_L1long", "L2": "abl_L2long", "L3": "abl_L3long", "L4": "abl_L4",
         "L5": "abl_L5", "L5scratch": "abl_L5scratch", "L6": "abl_L6", "L7": "abl_L7os4"}
PAIRS = [("L0", "CV"), ("L1", "L0"), ("L2", "L1"), ("L3", "L2"), ("L4", "L3"), ("L5", "L4"), ("L5", "L5scratch"),
         ("L6", "L5"), ("L7", "L6"), ("L4", "CV"), ("L5", "CV"), ("L6", "CV")]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def make_root(tmp: Path) -> Path:
    """A forecast_bench root of symlinks: ladder windows + ladder predictions + the protocol run's cv.npz."""
    (tmp / "windows").mkdir(parents=True)
    for fold in FOLDS:
        a, b = ABL / "windows" / f"ethucy_{fold}.npz", PROT / "windows" / f"ethucy_{fold}.npz"
        assert md5(a) == md5(b), f"windows differ for {fold}"
        (tmp / "windows" / a.name).symlink_to(a)
        d = tmp / "preds" / f"ethucy_{fold}"
        d.mkdir(parents=True)
        for stem in RUNGS.values():
            for s in (1, 2, 3):
                for suf in ("", "_mode"):
                    src = ABL / "preds" / f"ethucy_{fold}" / f"{stem}_s{s}{suf}.npz"
                    if src.exists():
                        (d / src.name).symlink_to(src)
        (d / "cv.npz").symlink_to(PROT / "preds" / f"ethucy_{fold}" / "cv.npz")
    return tmp


def spec(name: str, seeds: str) -> str:
    return "cv@" if name == "CV" else f"{RUNGS[name]}@{seeds}"


def ladder(root: Path) -> pd.DataFrame:
    comps = []
    for a, b in PAIRS:
        comps.append((f"{a} vs {b} (seeds 1-3 pooled)", spec(a, "1,2,3"), spec(b, "1,2,3")))
        for s in ("1", "2", "3"):
            comps.append((f"{a} vs {b} (seed {s})", spec(a, s), spec(b, s)))
    return P.paired(comps, root)


def gt_contacts() -> pd.DataFrame:
    rows = []
    for fold in FOLDS:
        w = load(PROT / "windows" / f"ethucy_{fold}.npz")
        from forecast_bench.metrics import scored
        gt = scored(w)["gt"][:, None]
        a = P.per_agent(w, gt)
        rows.append({"fold": fold, "contact20": np.nanmean(a["contact20"]), "contact40": np.nanmean(a["contact40"]),
                     "agents_with_neighbour": int((~np.isnan(a["contact20"])).sum())})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"fold": "5-fold mean", "contact20": df.contact20.mean(), "contact40": df.contact40.mean(),
                       "agents_with_neighbour": int(df.agents_with_neighbour.sum())}
    return df


def diffusion() -> pd.DataFrame:
    comps = [("per-agent diffusion vs CVAE (STEPS-only, n=1)", "stars_steps_diffusion@", "stars_steps@"),
             ("joint diffusion vs CVAE (STEPS-only, n=1)", "stars_steps_joint_diffusion@", "stars_steps@"),
             ("joint vs per-agent diffusion (STEPS-only, n=1)", "stars_steps_joint_diffusion@", "stars_steps_diffusion@")]
    return P.paired(comps, PROT)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:] == ["diffusion"]:
        diffusion().to_csv(OUT / "diffusion_paired.csv", index=False)
        print("wrote diffusion_paired.csv")
        return
    g = gt_contacts()
    g.to_csv(OUT / "gt_contacts_protocol_def.csv", index=False)
    print(g.to_string(index=False), flush=True)
    base = Path(os.environ.get("TMPDIR_EXPORT") or tempfile.mkdtemp(prefix="ladder_root_"))
    root = make_root(base / "root")
    df = ladder(root)
    df.to_csv(OUT / "ladder_paired.csv", index=False)
    print(f"wrote {OUT / 'ladder_paired.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    sys.exit(main())
