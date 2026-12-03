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


def openloop(methods: list[str], pairs: list[tuple[str, str]], subset: str, seed: int = 0):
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
        keep = beyond if subset == "beyond" else np.ones(len(g), bool)
        nagents[fold] = int(keep.sum())
        for method in methods:
            files = _files(method, fold)
            if files is None:
                continue
            per = []
            for p, m in files:
                pred = np.load(p)["pred"].astype(np.float32)
                mode = np.load(m)["pred"].astype(np.float32) if m is not None else None
                per.append(_fold_sums(_per_agent(windows, pred, mode), nw, keep))
            ks = list(per[0])
            stats[method, fold] = {k: (np.mean([s[k][0] for s in per], 0), per[0][k][1]) for k in ks}
            seedstats[method, fold] = [{k: s[k][0].sum() / max(s[k][1].sum(), 1) for k in ks} for s in per]
            print(subset, fold, method, flush=True)

    def boot(method):
        out = {}
        for k in stats[method, FOLDS[0]]:
            point, reps = [], []
            for fold in FOLDS:
                num, den = stats[method, fold][k]
                point.append(num.sum() / den.sum())
                reps.append((weights[fold] @ num) / np.maximum(weights[fold] @ den, 1e-9))
            out[k] = (np.mean(point), np.mean(reps, 0))
        return out

    full = [m for m in methods if all((m, f) in stats for f in FOLDS)]
    booted = {m: boot(m) for m in full}
    rows, diffs = [], []
    for m in full:
        row = {"subset": subset, "method": m, "seeds": len(seedstats[m, FOLDS[0]]), "agents": sum(nagents.values())}
        for k, (point, reps) in booted[m].items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = point, *np.percentile(reps, [2.5, 97.5])
            per_seed = np.mean([[s[k] for s in seedstats[m, f]] for f in FOLDS], 0)
            row[f"{k}_seed_sd"] = per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan
            row[f"{k}_per_seed"] = ";".join(f"{v:.4f}" for v in per_seed)
            for f in FOLDS:
                num, den = stats[m, f][k]
                row[f"{k}@{f}"] = num.sum() / den.sum()
        rows.append(row)
    for a, b in pairs:
        if a not in booted or b not in booted:
            continue
        row = {"subset": subset, "a": a, "b": b}
        for k in booted[a]:
            if k not in booted[b]:
                continue
            d = booted[a][k][1] - booted[b][k][1]
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = booted[a][k][0] - booted[b][k][0], *np.percentile(d, [2.5, 97.5])
        diffs.append(row)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def per_seed_paired(a: str, b: str, subset: str, seed: int = 0) -> pd.DataFrame:
    """a - b per training seed of ``a`` (``stem@1,2,3`` -> ``stem@1`` ...; b likewise if seeded): claim rule."""
    stem_a, _, sa = a.partition("@")
    stem_b, _, sb = b.partition("@")
    out = []
    for i, s in enumerate(sa.split(",")):
        bb = f"{stem_b}@{sb.split(',')[i]}" if sb else b
        _, d = openloop([f"{stem_a}@{s}", bb], [(f"{stem_a}@{s}", bb)], subset, seed)
        out.append(d.assign(model_seed=int(s), a=a, b=b))
    return pd.concat(out)


BASELINES = ["socialvae_official", "moflow_official", "agentformer_official", "trajectron_official", "sgan_official", "cv"]


def cmd_openloop(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    ours = [m for m in args.ours.split(";") if m]
    refs = [m for m in args.refs.split(";") if m]
    methods = BASELINES + refs + ours
    pairs = [(o, b) for o in ours for b in BASELINES + refs] + [tuple(p.split(":")) for p in args.pairs.split(";") if p]
    for subset in args.subsets.split(","):
        table, diff = openloop(methods, pairs, subset)
        table.to_csv(args.out / f"openloop_{subset}.csv", index=False)
        diff.to_csv(args.out / f"openloop_paired_{subset}.csv", index=False)
        if args.per_seed:
            ps = [per_seed_paired(a, b, subset) for a, b in pairs if "@" in a and len(a.partition("@")[2].split(",")) == 3]
            if ps:
                pd.concat(ps).to_csv(args.out / f"openloop_paired_per_seed_{subset}.csv", index=False)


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
    o.add_argument("--per-seed", action="store_true")
    args = p.parse_args(argv)
    {"select": cmd_select, "openloop": cmd_openloop}[args.cmd](args)


if __name__ == "__main__":
    main()
