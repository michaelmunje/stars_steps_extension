"""Open-loop hybrid forecasts: the closed-loop hybrid executors (``simplenavsim.realism.hybrid``) applied to saved
STARS samples, so the hybrids are also scored with the agreed open-loop protocol (``forecast_bench.protocol``).

Each of the K joint samples of a window is one 12-step plan for the window's scored agents. At step t the executor
receives the remaining plan translated to start at the agent's current position (``plan[t:] - plan[t-1] + pos``),
i.e. STARS' intended motion from wherever the physics left the agent, as in the closed loop where STARS re-plans
from the executed position. Blend then is exactly ``w * STARS + (1 - w) * CV``. Only scored agents (fully
observed) take part; context agents are not predicted by the saved files and are absent (a limitation for the
physics executors). Executor parameters come from the closed-loop ``calibration.json`` ("hybrid", tuned on the
calibration recordings, not on any test scene).

    python -m forecast_bench.hybrid apply --root experiments/hybrid_bench --calibration <calibration.json>
    python -m forecast_bench.hybrid score --root experiments/hybrid_bench --out <results dir>

Writes ``<root>/preds/ethucy_<fold>/ep_<base kind>_h<kind>_s<seed>[_mode].npz`` (``pred [E, K, 12, 2]``).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from forecast_bench.metrics import scored
from forecast_bench.windows import FOLDS, load
from simplenavsim.realism import hybrid as H
from simplenavsim.realism import sim as S


def apply(executor, windows: dict, pred: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Hybrid version of ``pred [E, K, 12, 2]`` (scored nodes in node order)."""
    s = scored(windows)
    E, K, T, _ = pred.shape
    win = s["window"]
    out = np.empty_like(pred)
    _, starts, sizes = np.unique(win, return_index=True, return_counts=True)
    order = np.argsort(sizes, kind="stable")              # similar sizes together (little padding)
    groups, cur_group, load_ = [], [], 0
    for g in order:
        if cur_group and (load_ + sizes[g]) * K > chunk:
            groups.append(cur_group); cur_group, load_ = [], 0
        cur_group.append(g); load_ += sizes[g]
    groups.append(cur_group)
    for group in map(np.array, groups):
        N = sizes[group].max()
        Bw = len(group)
        obs = np.zeros((Bw, K, N, 8, 2)); plan = np.zeros((Bw, K, N, T, 2)); agents = np.zeros((Bw, K, N), bool)
        for b, g in enumerate(group):
            a, m = starts[g], sizes[g]
            obs[b, :, :m] = s["obs"][a:a + m][None]
            plan[b, :, :m] = pred[a:a + m].transpose(1, 0, 2, 3)
            agents[b, :, :m] = True
        obs[~agents] = 1e4 + np.arange((~agents).sum())[:, None, None] * 10.0   # padding: far away, apart
        plan[~agents] = obs[~agents][:, -1:, :]
        obs, plan, agents = obs.reshape(Bw * K, N, 8, 2), plan.reshape(Bw * K, N, T, 2), agents.reshape(Bw * K, N)
        x = {"obs": obs, "obs_valid": np.ones(obs.shape[:3], bool), "agents": agents}
        state = executor.start(x)
        cur = torch.as_tensor(obs[:, :, -1])
        prev = cur.clone()
        plan_t = torch.as_tensor(plan)
        steps = []
        for t in range(T):
            rest = plan_t[:, :, t:] - (plan_t[:, :, t - 1:t] if t else prev[:, :, None]) + cur[:, :, None]
            cur, state = executor.step(state, cur, rest, torch.as_tensor(agents))
            steps.append(cur)
        res = torch.stack(steps, 2).numpy().reshape(Bw, K, N, T, 2)
        for b, g in enumerate(group):
            a, m = starts[g], sizes[g]
            out[a:a + m] = res[b, :, :m].transpose(1, 0, 2, 3)
    return out.astype(np.float32)


def name(base: str, kind: str) -> str:
    """``ep_zs_s1[_mode]`` + ``sfm`` -> ``ep_zs_hsfm_s1[_mode]``."""
    m = re.fullmatch(r"ep_([a-z_]+?)_s(\d+)(_mode)?", base)
    return f"ep_{m[1]}_h{kind}_s{m[2]}{m[3] or ''}"


BASES = {"zs": "1,2,3", "loso": "1,2,3", "zs_rft": "1", "loso_rft": "1"}   # RFT: pretraining seed 1 only
KINDS = ("sfm", "orca", "sfmf", "orcaf", "blend")


def score(root: Path, out: Path) -> None:
    """Agreed open-loop metrics (``protocol.primary``) of the bases, their hybrids and the baselines, and paired
    block-bootstrap CIs of every hybrid vs its base and vs CV (``protocol.paired``)."""
    from forecast_bench import protocol as P
    kinds = [*BASES, *(f"{b}_h{k}" for b in BASES for k in KINDS)]
    df = P.primary(root, kinds=kinds)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "open_loop_per_fold.csv", index=False)
    table = P.primary_table(df)
    table.to_csv(out / "open_loop.csv")
    comps = [(f"{b} vs CV", f"ep_{b}@{s}", "cv@") for b, s in BASES.items()]
    comps += [(f"{b}+{k} vs {b}", f"ep_{b}_h{k}@{s}", f"ep_{b}@{s}") for b, s in BASES.items() for k in KINDS]
    comps += [(f"{b}+{k} vs CV", f"ep_{b}_h{k}@{s}", "cv@") for b, s in BASES.items() for k in KINDS]
    comps += [(f"{b}+{k} vs {b} (seed {x})", f"ep_{b}_h{k}@{x}", f"ep_{b}@{x}")
              for b, s in BASES.items() if "," in s for k in KINDS for x in s.split(",")]
    P.paired(comps, root).to_csv(out / "open_loop_paired.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["apply", "score"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--bases", default=",".join(f"ep_{b}_s{x}{m}" for b, s in BASES.items() for x in s.split(",")
                                                    for m in ("", "_mode")))
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--folds", default=",".join(FOLDS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stage == "score":
        return score(args.root, args.out)
    cal = json.loads(args.calibration.read_text())
    sfm_p, (orca_p, orca_r) = S.calibrated(cal.get("sfm"), "sfm"), S.calibrated(cal.get("orca"), "orca")
    for fold in args.folds.split(","):
        windows = load(args.root / "windows" / f"ethucy_{fold}.npz")
        d = args.root / "preds" / f"ethucy_{fold}"
        for base in args.bases.split(","):
            pred = np.load(d / f"{base}.npz")["pred"].astype(np.float64)
            for kind in args.kinds.split(","):
                path = d / f"{name(base, kind)}.npz"
                if path.exists():
                    continue
                ex = H.executor(cal["hybrid"][kind], sfm_p, orca_p, orca_r)
                np.savez_compressed(path, pred=apply(ex, windows, pred))
                print(fold, path.stem, flush=True)


if __name__ == "__main__":
    main()
