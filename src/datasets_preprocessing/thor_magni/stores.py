"""Training stores (``stars_ma_batch.WindowStore``) of THÖR-MAGNI moving-robot windows for fine-tuning
(results/thor_magni_2026-12-09; adapted from ``datasets_preprocessing.peroi.stores``).

    PYTHONPATH=src python -m datasets_preprocessing.thor_magni.stores

Every 20-step window (8 observed + 12 future, stride 1) of a moving-robot (scenario 3) recording of the ``train`` /
``val`` split (by day, ``datasets/thor_magni/splits.json``) with the robot valid at all 20 steps. Nodes: every pedestrian valid at the last
observed step with >= 2 observed positions (as ``stars_ma_batch.extract_window``), sorted by track id (node 0 is the
window's target), then the robot as the last node with ``robot`` = True. The robot's future holds its recorded positions
but ``future_valid`` is False (never supervised); closed-loop rollouts replay it. Positions are world coordinates minus
the target's last observed position (translation only). Goals: pedestrians = their trip's last
position (as in the benchmark); robot = its position at the window's last future step.

Fractions (nested): the training windows are grouped into 50-step blocks of one recording (by window start); the blocks
are permuted with seed 42 and fraction f keeps the first ceil(f * blocks) blocks. Output
``datasets/thor_magni/stores/moving_f<pct>/{train,val}.pt`` (val = the whole moving-robot val day for every
fraction) and ``datasets/thor_magni/stores/summary.json``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from baselines.stars_ma_batch import WindowStore
from simplenavsim.realism import data as D
from simplenavsim.realism import thor as P

OBS, PRED = 8, 12
FRACTIONS = (10, 25, 50, 100)
BLOCK = 50
OUT = P.ROOT / "stores"


def windows(split: str) -> list[dict]:
    out = []
    sp = P.splits()
    for name in sorted(r for r, k in sp["kinds"].items() if k == "moving" and sp["recordings"][r] == split):
        pr = P.load(name)
        rec = pr.rec
        lo, hi = 0, rec.last_step + 1
        at: dict[int, list[int]] = {}
        for tid in sorted(rec.tracks):
            for step in rec.tracks[tid][0]:
                at.setdefault(int(step), []).append(tid)
        for start in range(lo, hi - OBS - PRED + 1):
            span = np.arange(start, start + OBS + PRED)
            if np.isnan(pr.robot[span]).any():
                continue
            t0 = start + OBS - 1
            nodes = []
            for tid in at.get(t0, []):
                s, xy = rec.tracks[tid]
                pos, ok = D._positions(rec, tid, span)
                if not ok[OBS - 1] or ok[:OBS].sum() < 2:
                    continue
                nodes.append((pos, ok, xy[-1], int(s[-1]) - t0))
            if not nodes:
                continue
            center = nodes[0][0][OBS - 1].copy()
            rpos = pr.robot[span]
            xy = np.stack([n[0] for n in nodes] + [rpos]) - center                # [M, 20, 2]
            ok = np.stack([n[1] for n in nodes] + [np.ones(OBS + PRED, bool)])
            fut_ok = ok[:, OBS:].copy()
            fut_ok[-1] = False
            goal = np.array([[*(n[2] - center), 1.0, n[3]] for n in nodes] + [[*(rpos[-1] - center), 1.0, PRED]], np.float32)
            xy = np.where(ok[..., None], np.nan_to_num(xy), 0.0)
            out.append({"recording": name, "start": start, "obs_xy": xy[:, :OBS], "obs_valid": ok[:, :OBS],
                        "future": xy[:, OBS:], "future_valid": fut_ok, "goal": goal,
                        "robot": np.r_[np.zeros(len(nodes), bool), True]})
    return out


def store(ws: list[dict], name: str) -> WindowStore:
    cat = lambda k, dt: torch.from_numpy(np.concatenate([w[k] for w in ws]).astype(dt))
    sizes = torch.tensor([len(w["robot"]) for w in ws])
    ptr = torch.zeros(len(ws) + 1, dtype=torch.long)
    ptr[1:] = sizes.cumsum(0)
    return WindowStore(cat("obs_xy", np.float32), cat("obs_valid", bool), cat("future", np.float32),
                       cat("future_valid", bool), ptr, torch.zeros(len(ws), dtype=torch.long),
                       torch.arange(len(ws)), [name], goal=cat("goal", np.float32), robot=cat("robot", bool))


def main() -> None:
    train, val = windows("train"), windows("val")
    blocks = sorted({(w["recording"], w["start"] // BLOCK) for w in train})
    order = np.random.default_rng(42).permutation(len(blocks))
    summary = {"train_windows": len(train), "val_windows": len(val), "blocks": len(blocks), "fractions": {}}
    val_store = store(val, "thor_moving")
    for f in FRACTIONS:
        keep = {blocks[i] for i in order[:math.ceil(f / 100 * len(blocks))]}
        ws = [w for w in train if (w["recording"], w["start"] // BLOCK) in keep]
        d = OUT / f"moving_f{f:03d}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(store(ws, "thor_moving").state(), d / "train.pt")
        torch.save(val_store.state(), d / "val.pt")
        peds = sum(int((~w["robot"]).sum()) for w in ws)
        summary["fractions"][f] = {"blocks": len(keep), "windows": len(ws), "pedestrian_nodes": peds,
                                   "supervised_ped_steps": int(sum(w["future_valid"].sum() for w in ws)),
                                   "minutes_covered": round(len(keep) * BLOCK * 0.4 / 60, 1),
                                   "recordings": sorted({w["recording"] for w in ws})}
        print(f, summary["fractions"][f], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
