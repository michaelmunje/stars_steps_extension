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
    for name in ("tables", "extra", "speed", "olmd"):
        sub.add_parser(name).add_argument("--out", type=Path, default=REPO / "results/goal_conditioned_2026-12-03")
    args = p.parse_args(argv)
    {"select": cmd_select, "openloop": cmd_openloop, "tables": cmd_tables, "extra": cmd_extra, "speed": cmd_speed, "olmd": cmd_olmd}[args.cmd](args)



# ----------------------------------------------------------------------------- closed-loop tables / diagnostics

def _P():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_bench as P
    import paper_revision as PRV
    return P, PRV


MAIN = ["ground_truth", "cv", "sfm_cvgoal", "orca_cvgoal", "socialvae", "sfm", "orca", "goal_straight",
        "stream_nogoal_nofilter", "stream_goal_nofilter"]
ABL = ["stream_goal_nofilter", "stream_goal_nossl", "stream_goal_nonf", "stream_goal_det", "stream_goal_frozen",
       "stream_goal_norft_nofilter"]
FOLDED = ["stream_goal_loso", "stream_goal_ethucyonly"]
SPEED = ["ground_truth", "stream_goal_nofilter", "stream_goal_prog", "stream_goal_gbh", "stream_nogoal_nofilter"]


def _with_set(P, set_name, fn):
    """Run ``fn`` with paper_revision.Realism reading ``set_name`` windows (it hard-codes ETH/UCY)."""
    orig = P.window_set
    P.window_set = lambda name, max_windows=None: orig(set_name, max_windows)
    try:
        return fn()
    finally:
        P.window_set = orig


def cmd_tables(args) -> None:
    P, PRV = _P()
    ns = argparse.Namespace(out=args.out)
    for set_name in ("ethucy", "steps"):
        run = lambda f: _with_set(P, set_name, f)
        base = [b for b in MAIN if b.startswith(("stream_", "ground"))]
        run(lambda: PRV.set_table(ns, set_name, MAIN,
                                  [("stream_goal_nofilter", b) for b in MAIN[1:] if b != "stream_goal_nofilter"] +
                                  [("stream_nogoal_nofilter", "goal_straight")],
                                  f"Closed loop, {set_name}: STREAM † (no filter) vs baselines incl. straight-to-goal †",
                                  f"closed_loop_main_{set_name}.md", realism=True))
        rows = ABL + (FOLDED if set_name == "ethucy" else [])
        pairs = [(v, "stream_goal_nofilter") for v in rows[1:]] + \
            ([("stream_goal_ethucyonly", "stream_goal_loso")] if set_name == "ethucy" else [])
        run(lambda: PRV.set_table(ns, set_name, rows, pairs, f"Closed loop, {set_name}: one-change ablations of STREAM †",
                                  f"closed_loop_ablations_{set_name}.md", realism=True))
        run(lambda: PRV.set_table(ns, set_name, SPEED, [("stream_goal_prog", "stream_goal_nofilter"),
                                                         ("stream_goal_gbh", "stream_goal_nofilter")],
                                  f"Closed loop, {set_name}: speed variants of STREAM † (RFT only)",
                                  f"closed_loop_speed_{set_name}.md", realism=True))
    PRV.set_table(ns, "ethucy", ["stream_goal_nofilter", "stream_goal_nofilter_repro"],
                  [("stream_goal_nofilter_repro", "stream_goal_nofilter")],
                  "Noise floor: identical re-run of STREAM † seed 1", "closed_loop_repro_ethucy.md")


def cmd_extra(args) -> None:
    """Long horizons, density slices and per-scene ADE (no filter rows) from stats / per_window."""
    P, _ = _P()
    lines = []
    for set_name in ("ethucy", "steps"):
        st = pd.read_csv(args.out / set_name / "metrics/stats.csv")
        rows = ["cv", "orca", "sfm", "goal_straight", "socialvae", "stream_nogoal_nofilter", "stream_goal_nofilter"]
        lines += [f"## {set_name}: long horizons and density slices (95% CI)", "",
                  "| Row | ADE 16 s | ADE 20 s | contact < 0.4 m @ 20 s (%) | ADE 8 s sparse | ADE 8 s medium | ADE 8 s dense |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            def g(metric, h, sl="all", sc=1.0):
                x = st[(st.row == r) & (st.metric == metric) & (st.horizon_s == h) & (st.slice == sl)]
                if x.empty:
                    return "n/a"
                x = x.iloc[0]
                d = 3 if sc == 1 else 1
                return f"{sc * x.value:.{d}f} [{sc * x.ci_low:.{d}f}, {sc * x.ci_high:.{d}f}]"
            lines.append(f"| {P.LABEL.get(r, r)} | {g('ade', 16.0)} | {g('ade', 20.0)} | {g('contact40', 20.0, sc=100)} | "
                         + " | ".join(g("ade", 8.0, sl) for sl in P.DENSITY) + " |")
        lines.append("")
    per = pd.read_csv(args.out / "ethucy/metrics/per_window.csv.gz")
    rows_m = {"CV": ["cv"], "ORCA †": ["orca"], "SFM †": ["sfm"], "Straight to goal †": ["goal_straight"],
              "SocialVAE": ["socialvae"], "STREAM goal-free": [f"stream_nogoal_nofilter_s{k}" for k in P.SEEDS],
              "STREAM †": [f"stream_goal_nofilter_s{k}" for k in P.SEEDS]}
    out = []
    for ds in ["eth", "hotel", "univ", "zara1", "zara2"]:
        f = per[per.dataset == ds]
        boot = P.Boot(f[f.method == "ground_truth"])
        for h in (8.0, 12.0):
            n_agents = f[(f.method == "ground_truth") & (f.horizon_s == h)].agents.sum()
            for lab, ms in rows_m.items():
                e = P.expected(f[f.method.isin(ms) & (f.horizon_s == h)])
                p_, b = P.ratio_stats(e, boot, "ade")
                out.append(dict(scene=ds, horizon=h, agents=n_agents, row=lab, ade=p_, lo=P.ci(b)[0], hi=P.ci(b)[1]))
            for base in ("orca", "sfm", "goal_straight", "socialvae", "stream_nogoal_nofilter"):
                bm = (lambda k: [f"{base}_s{k}"]) if base.startswith("stream") else (lambda k: [base])
                ps = [P.paired(f, [f"stream_goal_nofilter_s{k}"], bm(k), "ade", h) for k in P.SEEDS]
                d, lo, hi = P.paired(f, rows_m["STREAM †"], sum([bm(k) for k in P.SEEDS], []) if base.startswith("stream") else [base], "ade", h)
                same = all(x[1] * x[2] > 0 for x in ps) and len({np.sign(x[1]) for x in ps}) == 1
                out.append(dict(scene=ds, horizon=h, row=f"PAIRED STREAM † - {base}", ade=d, lo=lo, hi=hi,
                                perseed=";".join(f"{x[0]:+.3f}[{x[1]:+.3f},{x[2]:+.3f}]" for x in ps), claim=same))
    df = pd.DataFrame(out)
    df.to_csv(args.out / "per_scene_ethucy.csv", index=False)
    lines += ["## ETH/UCY per-scene closed-loop ADE (no-filter STREAM rows; scene-restricted block bootstrap)", "",
              "| Scene | horizon | " + " | ".join(rows_m) + " |", "|---|---|" + "---|" * len(rows_m)]
    for (ds, h), g in df[~df.row.str.startswith("PAIRED")].groupby(["scene", "horizon"], sort=False):
        lines.append(f"| {ds} ({int(g.agents.iloc[0])} agents) | {h:g} s | " +
                     " | ".join(f"{r.ade:.3f} [{r.lo:.3f}, {r.hi:.3f}]" for r in g.itertuples()) + " |")
    lines += ["", "| Scene | horizon | comparison | pooled diff [CI] | per seed | claim |", "|---|---|---|---|---|---|"]
    for r in df[df.row.str.startswith("PAIRED")].itertuples():
        lines.append(f"| {r.scene} | {r.horizon:g} s | {r.row.removeprefix('PAIRED ')} | {r.ade:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.perseed} | {'yes' if r.claim else 'no'} |")
    (args.out / "closed_loop_extra.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_speed(args) -> None:
    """Speed by agent category (first 8 s, steps where the recorded track exists, agents with full history)."""
    P, _ = _P()
    from simplenavsim.realism import data as D
    out = []
    for st in ("ethucy", "steps"):
        wins = P.window_set(st)
        tdir = args.out / st / "trajectories"
        methods = {"real": ["ground_truth_r0"], "cv": ["cv_r0"], "orca †": ["orca_r0"], "straight to goal †": ["goal_straight_r0"]}
        for v, lab in (("stream_goal_nofilter", "STREAM †"), ("stream_nogoal_nofilter", "STREAM goal-free"),
                       ("stream_goal_prog", "STREAM † prog. 3"), ("stream_goal_gbh", "STREAM † gbh")):
            for k in P.SEEDS:
                methods[f"{lab} s{k}"] = [f"{v}_s{k}_r{r}" for r in range(5)]
        for lab, files in methods.items():
            acc = {}
            for fn in files:
                with np.load(tdir / f"{fn}.npz") as f:
                    for w in wins:
                        t = f[w.scene_id]
                        full = w.obs_valid.all(1)
                        start = w.obs[:, -1]
                        sp = np.linalg.norm(np.diff(np.concatenate([start[:, None], t], 1), axis=1), axis=-1) / D.DT
                        gsp = np.linalg.norm(np.diff(np.concatenate([start[:, None], w.future], 1), axis=1), axis=-1) / D.DT
                        v0 = np.linalg.norm(w.obs[:, -1] - w.obs[:, -2], axis=-1) / D.DT
                        ttg = w.end_step - w.t0
                        T = min(20, w.steps)
                        for i in np.flatnonzero(full):
                            ok = ~np.isnan(gsp[i, :T])
                            if not ok.any():
                                continue
                            cats = ["all", "standing (v0 < 0.2)" if v0[i] < 0.2 else "moving (v0 >= 0.2)"]
                            if v0[i] >= 0.2:
                                cats.append("moving, goal " + ("<= 4.8 s" if ttg[i] <= 12 else "4.8-12 s" if ttg[i] <= 30 else "> 12 s"))
                            for c in cats:
                                a = acc.setdefault(c, [0.0, 0.0, 0, 0.0, 0.0, 0, 0])
                                a[0] += sp[i, :T][ok].sum(); a[1] += gsp[i, :T][ok].sum(); a[2] += ok.sum()
                                if ok[0]:   # first step only where the recorded first future step exists
                                    a[3] += sp[i, 0]; a[4] += gsp[i, 0]; a[6] += 1
                                a[5] += 1
            for c, a in acc.items():
                out.append({"set": st, "row": lab, "category": c, "agents": a[5] / len(files), "sim_speed": a[0] / a[2],
                            "real_speed": a[1] / a[2], "sim_first_step": a[3] / max(a[6], 1), "real_first_step": a[4] / max(a[6], 1)})
            print(st, lab, flush=True)
    df = pd.DataFrame(out)
    df.to_csv(args.out / "speed_by_category.csv", index=False)
    df["model"] = df.row.str.replace(r" s\d$", "", regex=True)
    g = df.groupby(["set", "category", "model"], sort=False).agg(agents=("agents", "mean"), sim=("sim_speed", "mean"),
                                                                 sim_sd=("sim_speed", "std"), real=("real_speed", "mean"),
                                                                 sim1=("sim_first_step", "mean"), real1=("real_first_step", "mean")).reset_index()
    lines = ["## Closed-loop speed by agent category (first 8 s, steps with a recorded position; m/s)", "",
             "Mean over the steps where the recorded track exists, agents with a full 3.2 s history; v0 = recorded speed over "
             "the last observed step; goal = time until the track ends. STREAM rows: mean (sd) over 3 training seeds, each "
             "pooling 5 rollouts. Descriptive (no CI).", "",
             "| Set | Category | Row | agents | simulated | recorded | sim. / rec. | first step sim. | first step rec. |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        sd = f" ({r.sim_sd:.3f})" if np.isfinite(r.sim_sd) else ""
        lines.append(f"| {r.set} | {r.category} | {r.model} | {r.agents:.0f} | {r.sim:.3f}{sd} | {r.real:.3f} | {r.sim / r.real:.2f} | {r.sim1:.3f} | {r.real1:.3f} |")
    (args.out / "speed_by_category.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


OL_LABEL = {"socialvae_official": "SocialVAE", "moflow_official": "MoFlow", "agentformer_official": "AgentFormer",
            "trajectron_official": "Trajectron++", "sgan_official": "Social-GAN", "cv": "Constant velocity",
            "ep_zs_rft_ts@1,2,3": "STREAM goal-free (zero-shot, A' + RFT)", "ep_loso@42,1,2,3": "B (goal-free, LOSO, 4 seeds)",
            "ep_zs@42,1,2,3": "A (goal-free, zero-shot, 4 seeds)", "ep_loso_ts@1,2,3": "B' (goal-free two-stage, LOSO)",
            "ep_scratch@0,1,2": "goal-free LOSO from scratch (ETH/UCY only)",
            "ep_zs_rft_tsg@1,2,3": "**STREAM † zero-shot**", "ep_loso_tsg@1,2,3": "**B'† = STREAM † stage A + LOSO**",
            "ep_zs_tsg@1,2,3": "STREAM † without RFT (stage A)", "ep_scratch_tsg@1,2,3": "STREAM † ETH/UCY only (LOSO from scratch)",
            "ep_scratch_rft_tsg@1,2,3": "STREAM † ETH/UCY only + per-fold RFT", "ep_loso_rft_tsg@1,2,3": "B'† + per-fold RFT",
            **{f"ep_zs_gc_{n}@1,2,3": f"STREAM † {d}" for n, d in (("nossl", "without SSL init"), ("nonf", "without node features"),
               ("det", "deterministic decoder"), ("frozen", "frozen SSL encoder"), ("prog", "RFT progress weight 3"),
               ("gbh", "RFT without within-horizon goals"))}}
OL_COLS = [("mean_ade", "1-sample ADE", 1), ("mean_fde", "1-sample FDE", 1), ("ml_ade", "ADE_ML", 1), ("ml_fde", "FDE_ML", 1),
           ("min_ade", "minADE20", 1), ("min_fde", "minFDE20", 1), ("min_joint_ade", "scene best-of-20 ADE", 1),
           ("contact20", "contact < 0.2 m (%)", 100), ("contact40", "contact < 0.4 m (%)", 100), ("nll", "KDE NLL", 1)]


def cmd_olmd(args) -> None:
    d = args.out / "openloop"
    lines = ["# Open loop, ETH/UCY leave-one-scene-out (standard test files, 4.8 s, K = 20)", "",
             "Subsets: **beyond** = scored agents whose goal (track end) lies beyond the 12-step horizon (leak-free for goal "
             "rows; 32,942 of 34,161 agents); **all †** = every scored agent (goal rows may read a goal equal to a supervised "
             "future position). 5-fold (scene) mean; 95% block bootstrap (blocks of 50 window starts, 2,000 reps; the same "
             "draws for every row, so differences are paired). Seed-replicated rows = per-agent mean over seeds (seed sd in "
             "the CSV). Contacts: per (agent, sample) closest approach to other scored agents' same-sample predictions, "
             "groups excluded. Baselines: official checkpoints (n = 1). STREAM † rows read the oracle goal (†). B and B' "
             "were selected on val minADE20; B'† and the goal-conditioned scratch runs on val single-sample ADE.", ""]
    for sub, title in (("beyond", "goal beyond the horizon (leak-free)"), ("all", "all scored agents †")):
        t = pd.read_csv(d / f"openloop_{sub}.csv")
        t = t[t.method.isin(OL_LABEL)]
        lines += [f"## Rows, {title}", "", "| Row | n | " + " | ".join(c[1] for c in OL_COLS) + " |",
                  "|---|---|" + "---|" * len(OL_COLS)]
        for r in t.itertuples(index=False):
            r = r._asdict() if hasattr(r, "_asdict") else dict(zip(t.columns, r))
            cells = []
            for k, _, sc in OL_COLS:
                v = r.get(k, np.nan)
                cells.append("–" if not np.isfinite(v) else
                             f"{sc * v:.{1 if sc == 100 else 3}f} [{sc * r[k + '_lo']:.{1 if sc == 100 else 3}f}, {sc * r[k + '_hi']:.{1 if sc == 100 else 3}f}]")
            lines.append(f"| {OL_LABEL[r['method']]} | {r['seeds']} | " + " | ".join(cells) + " |")
        pr = pd.read_csv(d / f"openloop_paired_{sub}.csv")
        ps = pd.read_csv(d / f"openloop_paired_per_seed_{sub}.csv")
        lines += ["", f"### Paired differences a − b, {title} (pooled [95% CI]; per-seed differences; claim = CI excludes 0 "
                  "with the same sign in all 3 training seeds)", "",
                  "| a | b | 1-sample ADE | ADE_ML | minADE20 | contact < 0.2 m (pts) | 1-sample FDE | claim (ss ADE / ML / minADE / c0.2 / ss FDE) |",
                  "|---|---|---|---|---|---|---|---|"]
        keys = [("mean_ade", 1), ("ml_ade", 1), ("min_ade", 1), ("contact20", 100), ("mean_fde", 1)]
        for r in pr.itertuples():
            q = ps[(ps.a == r.a) & (ps.b == r.b)]
            cells, claims = [], []
            for k, sc in keys:
                v = getattr(r, k, np.nan) if k in pr.columns else np.nan
                if not np.isfinite(v):
                    cells.append("–"); claims.append("–"); continue
                d_ = 1 if sc == 100 else 3
                per = " ".join(f"{sc * x:+.{d_}f}" for x in q[k]) if k in q else ""
                cells.append(f"{sc * v:+.{d_}f} [{sc * getattr(r, k + '_lo'):+.{d_}f}, {sc * getattr(r, k + '_hi'):+.{d_}f}] ({per})")
                ok = len(q) == 3 and all(lo * hi > 0 for lo, hi in zip(q[k + "_lo"], q[k + "_hi"])) and len(set(np.sign(q[k]))) == 1
                claims.append(("yes" + ("−" if q[k].iloc[0] < 0 else "+")) if ok else ("n/a" if len(q) < 3 else "no"))
            lines.append(f"| {OL_LABEL.get(r.a, r.a)} | {OL_LABEL.get(r.b, r.b)} | " + " | ".join(cells) + " | " + " / ".join(claims) + " |")
        lines.append("")
    # per fold, beyond subset, 1-sample ADE
    t = pd.read_csv(d / "openloop_beyond.csv")
    t = t[t.method.isin(OL_LABEL)]
    folds = ["eth", "hotel", "univ", "zara1", "zara2"]
    lines += ["## Per held-out scene (goal beyond horizon): 1-sample ADE / FDE at 4.8 s", "",
              "| Row | " + " | ".join(folds) + " |", "|---|" + "---|" * 5]
    for _, r in t.iterrows():
        lines.append(f"| {OL_LABEL[r.method]} | " + " | ".join(f"{r[f'mean_ade@{f}']:.3f} / {r[f'mean_fde@{f}']:.3f}" for f in folds) + " |")
    lines += ["", "## Per horizon (goal beyond horizon): 1-sample ADE / FDE", "", "| Row | 1.2 s | 2.4 s | 3.6 s | 4.8 s |", "|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {OL_LABEL[r.method]} | " + " | ".join(f"{r[f'mean_ade@{h}']:.3f} / {r[f'mean_fde@{h}']:.3f}" for h in (3, 6, 9))
                     + f" | {r.mean_ade:.3f} / {r.mean_fde:.3f} |")
    (args.out / "openloop.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
