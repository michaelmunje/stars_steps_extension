"""Goal-conditioned STREAM † evidence (results/goal_conditioned_2026-12-03).

``select``: LOSO model selection for the goal-conditioned kinds (``runs/goal_conditioned/loso.sh``). Per (kind, seed,
fold) the config with the lowest ``best_val_min_ade`` in its ``summary.json`` (with ``--select mean_ade`` that value is
the val single-sample ADE; for the RFT kinds the 12-step closed-loop val ADE) is linked to
``experiments/forecast_bench/loso/ep_<kind>_s<seed>/<fold>`` (what ``forecast_bench.predict`` and ``paper_bench`` load).
Only the fold's val split (the other four scenes) is used. Unlike ``forecast_bench.protocol select`` it touches only
the given kind / seed (existing links and ``selection.csv`` stay as they are).

``openloop``: open-loop ETH/UCY LOSO table on two agent subsets: agents whose goal (track end) lies beyond the 12-step
horizon (leak-free for goal-conditioned rows) and all scored agents (†: goal rows read a goal that may equal a
supervised future position). Metrics as ``forecast_bench.protocol.ci`` (1-sample ADE / FDE, minADE20 / minFDE20, scene
best-of-20, contact < 0.2 / 0.4 m, 4.8 s) plus ADE_ML / FDE_ML (``*_mode`` files) and KDE NLL; 5-fold mean, 95% block
bootstrap (blocks of 50 window starts, 2,000 reps, resampled within fold, the same draws for every method = paired).
Seed-replicated rows use the per-agent mean over seeds (seed sd listed). With subset ``all`` and the protocol's methods,
the numbers equal ``ci.csv`` / ``ci_paired.csv`` (same RNG sequence: one multinomial draw per fold in fold order).

``speed``: closed-loop speed diagnosis from saved trajectories.

    python simplenavsim/scripts/goal_conditioned.py select --kind loso_tsg --seed 1
    python simplenavsim/scripts/goal_conditioned.py openloop --out results/goal_conditioned_2026-12-03/openloop
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "experiments/forecast_bench"


def cmd_select(args) -> None:
    rows = []
    for summary in sorted((BENCH / "loso/sweep" / f"{args.kind}_s{args.seed}").glob("*/*/summary.json")):
        s = json.loads(summary.read_text())
        config, fold = summary.parts[-3:-1]
        rows.append({"run": f"{args.kind}_s{args.seed}", "config": config, "fold": fold, "val_select": s["best_val_min_ade"],
                     "select": s.get("select", "closedloop" if str(s.get("rft_steps", "0")) != "0" else "min_ade"),
                     "best_epoch": s["best_epoch"]})
    df = pd.DataFrame(rows)
    folds = sorted(df.fold.unique())
    assert len(folds) == 5, folds
    chosen = df.loc[df.groupby("fold").val_select.idxmin()]
    for r in chosen.itertuples():
        link = BENCH / "loso" / f"ep_{r.run}" / r.fold
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / "sweep" / r.run / r.config / r.fold)
    df["chosen"] = df.index.isin(chosen.index)
    out = BENCH / "loso" / f"selection_{args.kind}_s{args.seed}.csv"
    df.to_csv(out, index=False)
    print(chosen.to_string(index=False))


# ----------------------------------------------------------------------------- open loop

BLOCK, REPS = 50, 2000
H = 12


def _per_agent(windows, pred, mode):
    """Per scored agent (4.8 s): 1-sample / min ADE, FDE, per-sample ADE / FDE (scene best-of-20), contacts, ML."""
    from forecast_bench.protocol import kde_nll, per_agent
    from forecast_bench.metrics import scored
    a = per_agent(windows, pred)
    err = np.linalg.norm(pred - scored(windows)["gt"][:, None], axis=-1)                    # [E, K, 12]
    for t in (3, 6, 9):   # 1-sample ADE / FDE at 1.2 / 2.4 / 3.6 s
        a[f"mean_ade@{t}"], a[f"mean_fde@{t}"] = err[..., :t].mean((1, 2)), err[..., t - 1].mean(1)
    if mode is not None:
        gt = scored(windows)["gt"]
        e = np.linalg.norm(mode[:, 0] - gt, axis=-1)
        a["ml_ade"], a["ml_fde"] = e.mean(-1), e[:, -1]
    if pred.shape[1] > 1:
        a["nll"] = kde_nll(pred, scored(windows)["gt"]).mean(1)
    return a


SUMMED = ["mean_ade", "mean_fde", "ml_ade", "ml_fde", "min_ade", "min_fde", "nll"] + \
    [f"mean_{m}@{t}" for t in (3, 6, 9) for m in ("ade", "fde")]


def _fold_sums(a: dict, n_windows: int, keep: np.ndarray) -> dict:
    """Per-window (numerator, denominator) sums of every metric over the agents in ``keep``."""
    w = a["window"]
    out = {}
    for m in SUMMED:
        if m in a:
            out[m] = (np.bincount(w[keep], a[m][keep], n_windows), np.bincount(w[keep], None, n_windows))
    for m, k in (("min_joint_ade", "ade_k"), ("min_joint_fde", "fde_k")):
        per = np.zeros((n_windows, a[k].shape[1]))
        np.add.at(per, w[keep], a[k][keep])
        cnt = np.bincount(w[keep], None, n_windows)
        out[m] = (np.where(cnt > 0, (per / np.maximum(cnt, 1)[:, None]).min(1), 0.0), (cnt > 0).astype(float))
    for m in ("contact40", "contact20"):
        ok = keep & ~np.isnan(a[m])
        out[m] = (np.bincount(w[ok], a[m][ok], n_windows), np.bincount(w[ok], None, n_windows))
    return out


def _files(method: str, fold: str):
    """``stem@s1,s2`` (seeds) or a plain stem -> list of (sample file, mode file or None)."""
    d = BENCH / "preds" / f"ethucy_{fold}"
    stem, _, seeds = method.partition("@")
    stems = [f"{stem}_s{s}" for s in seeds.split(",")] if seeds else [stem]
    out = []
    for s in stems:
        p = d / f"{s}.npz"
        if not p.exists():
            return None
        mode = d / f"{s}_mode.npz"
        if stem == "cv":
            mode = p
        out.append((p, mode if mode.exists() else None))
    return out


def openloop(methods: list[str], pairs: list[tuple[str, str]], subsets=("beyond", "all"), seed: int = 0):
    """Tables and paired differences for every subset. Prediction files are scored once (cache); a seeded method
    ``stem@1,2,3`` = per-agent mean over its seeds' files; the bootstrap draws are shared by all methods (paired)."""
    from forecast_bench.protocol import blocks
    from forecast_bench.windows import FOLDS, load
    rng = np.random.default_rng(seed)
    stats, seedstats, weights, nagents = {}, {}, {}, {}
    for fold in FOLDS:
        windows = load(BENCH / "windows" / f"ethucy_{fold}.npz")
        nw = len(windows["ptr"]) - 1
        blk = blocks(windows)
        nb = blk.max() + 1
        counts = rng.multinomial(nb, np.full(nb, 1 / nb), size=REPS).astype(float)
        weights[fold] = counts[:, blk]
        g = windows["goal"][windows["eval_mask"]]
        beyond = ~((g[:, 2] > 0) & (g[:, 3] <= H))
        keeps = {"beyond": beyond, "all": np.ones(len(g), bool)}
        for sub in subsets:
            nagents[sub, fold] = int(keeps[sub].sum())
        cache = {}
        for method in methods:
            files = _files(method, fold)
            if files is None:
                continue
            per = {sub: [] for sub in subsets}
            for p, m in files:
                if p not in cache:
                    pred = np.load(p)["pred"].astype(np.float32)
                    mode = np.load(m)["pred"].astype(np.float32) if m is not None else None
                    a = _per_agent(windows, pred, mode)
                    cache[p] = {sub: _fold_sums(a, nw, keeps[sub]) for sub in subsets}
                for sub in subsets:
                    per[sub].append(cache[p][sub])
            for sub in subsets:
                ks = list(per[sub][0])
                stats[sub, method, fold] = {k: (np.mean([x[k][0] for x in per[sub]], 0), per[sub][0][k][1]) for k in ks}
                seedstats[sub, method, fold] = [{k: x[k][0].sum() / max(x[k][1].sum(), 1) for k in ks} for x in per[sub]]
            print(fold, method, flush=True)

    out = {}
    for sub in subsets:
        def boot(method):
            res = {}
            for k in stats[sub, method, FOLDS[0]]:
                point, reps = [], []
                for fold in FOLDS:
                    num, den = stats[sub, method, fold][k]
                    point.append(num.sum() / den.sum())
                    reps.append((weights[fold] @ num) / np.maximum(weights[fold] @ den, 1e-9))
                res[k] = (np.mean(point), np.mean(reps, 0))
            return res

        full = [m for m in methods if all((sub, m, f) in stats for f in FOLDS)]
        booted = {m: boot(m) for m in full}
        rows, diffs = [], []
        for m in full:
            row = {"subset": sub, "method": m, "seeds": len(seedstats[sub, m, FOLDS[0]]),
                   "agents": sum(nagents[sub, f] for f in FOLDS)}
            for k, (point, reps) in booted[m].items():
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = point, *np.percentile(reps, [2.5, 97.5])
                per_seed = np.mean([[x[k] for x in seedstats[sub, m, f]] for f in FOLDS], 0)
                row[f"{k}_seed_sd"] = per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan
                row[f"{k}_per_seed"] = ";".join(f"{v:.4f}" for v in per_seed)
                for f in FOLDS:
                    num, den = stats[sub, m, f][k]
                    row[f"{k}@{f}"] = num.sum() / den.sum()
            rows.append(row)
        for a, b in pairs:
            if a not in booted or b not in booted:
                continue
            row = {"subset": sub, "a": a, "b": b}
            for k in booted[a]:
                if k not in booted[b]:
                    continue
                d = booted[a][k][1] - booted[b][k][1]
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = booted[a][k][0] - booted[b][k][0], *np.percentile(d, [2.5, 97.5])
            diffs.append(row)
        out[sub] = (pd.DataFrame(rows), pd.DataFrame(diffs))
    return out


def seed_split(a: str, b: str) -> list[tuple[int, str, str]]:
    """Per-seed versions of a pair: a's seeds 1-3 each against b's same seed (or b itself when b has no seeds)."""
    stem_a, _, sa = a.partition("@")
    stem_b, _, sb = b.partition("@")
    out = []
    for s in sa.split(","):
        if not sb:
            out.append((int(s), f"{stem_a}@{s}", b))
        elif s in sb.split(","):
            out.append((int(s), f"{stem_a}@{s}", f"{stem_b}@{s}"))
    return out


BASELINES = ["socialvae_official", "moflow_official", "agentformer_official", "trajectron_official", "sgan_official", "cv"]


def cmd_openloop(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    ours = [m for m in args.ours.split(";") if m]
    refs = [m for m in args.refs.split(";") if m]
    pairs = [(o, b) for o in ours[:args.vs_all] for b in BASELINES + refs] + \
        [tuple(p.split(":")) for p in args.pairs.split(";") if p]
    split = [(k, x, y, a, b) for a, b in pairs if "@" in a for k, x, y in seed_split(a, b)]
    methods = list(dict.fromkeys(BASELINES + refs + ours + [m for a, b in pairs for m in (a, b)] +
                                 [m for _, x, y, _, _ in split for m in (x, y)]))
    res = openloop(methods, pairs + [(x, y) for _, x, y, _, _ in split], tuple(args.subsets.split(",")))
    for sub, (table, diff) in res.items():
        main_ = diff.merge(pd.DataFrame(pairs, columns=["a", "b"]), on=["a", "b"])
        table.to_csv(args.out / f"openloop_{sub}.csv", index=False)
        main_.to_csv(args.out / f"openloop_paired_{sub}.csv", index=False)
        ps = pd.DataFrame(split, columns=["model_seed", "a_seed", "b_seed", "a", "b"])
        per = diff.rename(columns={"a": "a_seed", "b": "b_seed"}).merge(ps, on=["a_seed", "b_seed"])
        per.to_csv(args.out / f"openloop_paired_per_seed_{sub}.csv", index=False)


def main(argv=None):
    sys.path.insert(0, str(REPO / "src"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--kind", required=True)
    s.add_argument("--seed", required=True)
    o = sub.add_parser("openloop")
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--ours", default="ep_zs_rft_tsg@1,2,3", help="';'-separated")
    o.add_argument("--refs", default="ep_zs_rft_ts@1,2,3;ep_loso@42,1,2,3;ep_zs@42,1,2,3", help="';'-separated")
    o.add_argument("--pairs", default="")
    o.add_argument("--subsets", default="beyond,all")
    o.add_argument("--vs-all", type=int, default=99, help="the first N of --ours are paired with every baseline/ref")
    args = p.parse_args(argv)
    {"select": cmd_select, "openloop": cmd_openloop}[args.cmd](args)


if __name__ == "__main__":
    main()
