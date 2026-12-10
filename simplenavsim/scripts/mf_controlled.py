"""D1 perturbation probe in the scorecard (results/model_fixes_2026-12-07), with D1's code (branch controlled-agent,
worktree /scratch/09865/mmunje/stars-controlled, ``simplenavsim/scripts/controlled_agent.py``, imported unchanged;
nothing is written there). ETH/UCY, rule ``most`` (D1's selection file), conditions ``seen_most`` + ``stop`` /
``veer`` / ``fast``, rollout seeds 0-4, deterministic kernels (as D1). Models ``stream_ck_<run>_s<k>`` through this
worktree's ``paper_bench``. D1's STREAM † runs are linked as ``stream_ck_ep_rft_tsg_s<k>``.

    python simplenavsim/scripts/mf_controlled.py sim --runs mf_ovl1 --train-seeds 1
    python simplenavsim/scripts/mf_controlled.py metrics
    python simplenavsim/scripts/mf_controlled.py compare --pairs mf_ovl1:wm_ft_nomap

Exposed agents (no-reaction clearance < 1 m), per perturbation: reaction rate (max |Δposition| > 0.2 m vs
``seen_most``), contact rate (< 0.4 m to the controlled agent), clearance gain (achieved − no-reaction clearance),
lateral deviation. ``compare``: a − b per training seed, block bootstrap (blocks of 50 steps of a recording, resampled
within dataset; the same draws for a and b), claim = same sign in all 3 seeds.
"""
from __future__ import annotations

import argparse
import re
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_bench as PB  # noqa: E402  (this worktree's: knows stream_ck_*)
import scorecard  # noqa: E402,F401  (padded batches carry the longer-history features, round 6)

D1 = Path("/scratch/09865/mmunje/stars-controlled")
_spec = importlib.util.spec_from_file_location("controlled_agent", D1 / "simplenavsim/scripts/controlled_agent.py")
CA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CA)
assert CA.P is PB

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Round 9: a "charge" perturbation - the controlled agent walks straight at its nearest 8 s-scored neighbour's position
# at t0, at CHARGE m/s, and keeps going (a blind robot driving at people).
CHARGE = 0.8
CA.PERT = tuple(CA.PERT) + ("charge",)
_script = CA.script


def _charge_script(w, i, kind, steps=CA.D.MAX_STEPS):
    if kind != "charge":
        return _script(w, i, kind, steps)
    p0 = w.obs[i, -1]
    s = w.scored(CA.H8) & (np.arange(len(w.agent_ids)) != i) & w.obs_valid[:, -1]
    if not s.any():
        return _script(w, i, "replay", steps)
    d = np.where(s, np.linalg.norm(w.obs[:, -1] - p0, axis=-1), np.inf)
    u = w.obs[int(np.argmin(d)), -1] - p0
    u = u / max(np.linalg.norm(u), 1e-9)
    path = p0 + u * CHARGE * CA.D.DT * (np.arange(steps) + 1)[:, None]
    return path, path[-1].copy()


CA.script = _charge_script
OUT = PB.REPO / "experiments/model_fixes/controlled"
CA.OUT = OUT
RESULTS = PB.REPO / "results/model_fixes_2026-12-07/controlled"
D1_RES = D1 / "results/controlled_agent_2026-12-07"
CONDS = "seen_most,stop,veer,fast,charge"
SEEDS = (1, 2, 3)


def method_name(run: str, k) -> str:
    import scorecard as SC
    return SC.method(run, k)


def link_d1():
    t = CA.tdir("ethucy")
    t.mkdir(parents=True, exist_ok=True)
    sel = OUT / "selection_ethucy.csv"
    if not sel.exists():
        sel.symlink_to(D1_RES / "selection_ethucy.csv")
    for k in SEEDS:
        for c in CONDS.split(","):
            for r in range(5):
                dst = t / f"stream_ck_ep_rft_tsg_s{k}__{c}_r{r}.npz"
                src = D1_RES / f"ethucy/trajectories/stream_goal_nofilter_s{k}__{c}_r{r}.npz"
                if not dst.exists() and src.exists():
                    dst.symlink_to(src)


def cmd_sim(args):
    link_d1()
    methods = [method_name(r, k) for r in args.runs.split(",") for k in args.train_seeds.split(",")]
    CA.cmd_sim(argparse.Namespace(set="ethucy", methods=",".join(methods), conds=CONDS, seeds=args.rollouts,
                                  seed_list="", device=args.device))


def cmd_metrics(args):
    link_d1()
    CA.cmd_metrics(argparse.Namespace(set="ethucy"))


def summarise(f: pd.DataFrame, counts) -> dict:
    """Point values and bootstrap replicates (``counts`` [REPS, blocks]) of the exposed-agent probe metrics."""
    out = {}
    for name, col, fn in (("reaction %", "reacted", lambda x: 100 * x.astype(float)),
                          ("contact %", "clearance", lambda x: 100 * (x < CA.CONTACT).astype(float)),
                          ("clearance gain (m)", "gain", lambda x: x),
                          ("lateral dev (m)", "lateral_dev", lambda x: x)):
        v = fn(f[col])
        num = v.groupby(f.bidx).sum().reindex(range(counts.shape[1]), fill_value=0).to_numpy()
        den = f.groupby("bidx").size().reindex(range(counts.shape[1]), fill_value=0).to_numpy().astype(float)
        out[name] = (num.sum() / max(den.sum(), 1), (counts @ num) / np.maximum(counts @ den, 1))
    return out


def cmd_compare(args):
    probe = pd.read_csv(OUT / "ethucy/metrics/probe.csv.gz")
    probe = probe[probe.exposure < 1.0].copy()
    probe["gain"] = probe.clearance - probe.exposure
    probe["run"] = probe.method.map(lambda m: re.sub(r"^stream_ck((?:fx)?(?:sp\d*[msc]*)?)_", r"\1:", m).removeprefix(":"))
    blocks = pd.read_csv(OUT / "ethucy/metrics/blocks.csv")[["dataset", "block"]].drop_duplicates().sort_values(["dataset", "block"])
    blocks["bidx"] = range(len(blocks))
    probe = probe.merge(blocks, on=["dataset", "block"])
    rng = np.random.default_rng(0)
    counts = np.zeros((PB.REPS, len(blocks)))
    for d, g in blocks.groupby("dataset"):
        idx = g.bidx.to_numpy()
        draws = rng.integers(0, len(idx), (PB.REPS, len(idx)))
        for r in range(PB.REPS):
            np.add.at(counts[r], idx[draws[r]], 1)
    rows = []
    for run in sorted(probe.run.unique()):
        for cond in ("stop", "veer", "fast", "charge"):
            f = probe[(probe.run == run) & (probe.cond == cond)]
            for name, (p, b) in summarise(f, counts).items():
                rows.append({"kind": "level", "a": run, "b": "", "seed": "pooled", "cond": cond, "metric": name, "value": p,
                             "ci_low": np.quantile(b, 0.025), "ci_high": np.quantile(b, 0.975), "n": len(f)})
    for pair in [p for p in args.pairs.split(",") if p]:
        a, b = split_pair(pair)
        for k in SEEDS:
            for cond in ("stop", "veer", "fast", "charge"):
                fa = probe[(probe.run == a) & (probe.model_seed == k) & (probe.cond == cond)]
                fb = probe[(probe.run == b) & (probe.model_seed == k) & (probe.cond == cond)]
                if fa.empty or fb.empty:
                    continue
                sa, sb = summarise(fa, counts), summarise(fb, counts)
                for name in sa:
                    d = sa[name][1] - sb[name][1]
                    rows.append({"kind": "paired", "a": a, "b": b, "seed": k, "cond": cond, "metric": name,
                                 "value": sa[name][0] - sb[name][0], "ci_low": np.quantile(d, 0.025),
                                 "ci_high": np.quantile(d, 0.975), "n": len(fa)})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"{args.name}.csv", index=False)
    lines = ["| run | cond | reaction % | contact % | clearance gain (m) | lateral dev (m) | n |", "|---|---|---|---|---|---|---|"]
    for (a, cond), g in df[df.kind == "level"].groupby(["a", "cond"], sort=False):
        g = g.set_index("metric")
        lines.append(f"| {a} | {cond} | " + " | ".join(f"{g.loc[m, 'value']:.3g} [{g.loc[m, 'ci_low']:.3g}, {g.loc[m, 'ci_high']:.3g}]"
                                                    for m in g.index) + f" | {int(g.n.iloc[0])} |")
    lines += ["", "| a - b | cond | metric | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|---|"]
    for (a, b, cond, m), g in df[df.kind == "paired"].groupby(["a", "b", "cond", "metric"], sort=False):
        cells = [f"{r.value:+.3g} [{r.ci_low:+.3g}, {r.ci_high:+.3g}]" for r in g.sort_values("seed").itertuples()]
        claim = "n/a" if len(g) < 3 else "yes (+)" if (g.ci_low > 0).all() else "yes (-)" if (g.ci_high < 0).all() else "no"
        lines.append(f"| {a} - {b} | {cond} | {m} | " + " | ".join(cells + [""] * (3 - len(cells))) + f" | {claim} |")
    (RESULTS / f"{args.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def split_pair(pair: str):
    """``a:b`` where a / b may carry the ``sp:`` prefix (e.g. ``sp:x:x``)."""
    t, out = pair.split(":"), []
    while t:
        x = t.pop(0)
        out.append(f"{x}:{t.pop(0)}" if re.fullmatch(r"(fx)?(sp\d*[msc]*)?", x) and x else x)
    a, b = out
    return a, b


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "metrics", "compare"])
    p.add_argument("--runs", default="")
    p.add_argument("--train-seeds", default="1,2,3")
    p.add_argument("--rollouts", type=int, default=5)
    p.add_argument("--pairs", default="")
    p.add_argument("--name", default="probe")
    p.add_argument("--device", default="cuda" if PB.torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    {"sim": cmd_sim, "metrics": cmd_metrics, "compare": cmd_compare}[args.stage](args)


if __name__ == "__main__":
    main()
