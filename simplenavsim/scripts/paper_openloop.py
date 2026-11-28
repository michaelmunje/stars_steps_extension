"""Open-loop agreed metrics of the two STREAM variants on the ETH/UCY LOSO test files, zero-shot (paper runs).

Agreed protocol (``forecast_bench.diversity_report``): at 1.2 / 2.4 / 3.6 / 4.8 s, single-sample ADE/FDE (mean over
K = 20 draws; primary), most-likely ADE/FDE (CVAE prior-mean latent), KDE NLL, collision rate at 0.2 m; 5-scene mean,
mean ± std over the 3 training seeds; paired 95% block-bootstrap CIs. Rows without oversampling are the simulator's
configuration; ``os4`` = least-colliding 20 of 4 × 20 joint draws (the protocol's published rows). The goal variant
reads each agent's track end (oracle, †); the share of scored agents whose track ends inside the 4.8 s horizon (the goal
then is the last ground-truth position: a leak in open loop) is reported.

    python simplenavsim/scripts/paper_openloop.py --out results/paper_runs_2026-11-27/openloop
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_bench import diversity_report as DR
from forecast_bench.metrics import scored
from forecast_bench.windows import FOLDS, load

DR.ROWS = {
    "STREAM-goal † (no oversampling)": ("ep_zs_rft_tsg_s{s}", "ep_zs_rft_tsg_s{s}_mode", (1, 2, 3)),
    "STREAM goal-free (no oversampling)": ("ep_zs_rft_ts_s{s}", "ep_zs_rft_ts_s{s}_mode", (1, 2, 3)),
    "STREAM-goal † (os4)": ("ep_zs_rft_tsg_s{s}_os4", "ep_zs_rft_tsg_s{s}_mode", (1, 2, 3)),
    "STREAM goal-free (os4)": ("ep_zs_rft_ts_s{s}_os4", "ep_zs_rft_ts_s{s}_mode", (1, 2, 3)),
    "A' two-stage, zero-shot, no RFT (os4; reference)": ("ep_zs_ts_s{s}_os4", "ep_zs_ts_s{s}_mode", (1, 2, 3)),
    "Constant velocity": ("cv", None, (0,)),
}
PAIRS = [("STREAM-goal † (no oversampling)", "STREAM goal-free (no oversampling)"),
         ("STREAM goal-free (no oversampling)", "Constant velocity"), ("STREAM-goal † (no oversampling)", "Constant velocity"),
         ("STREAM goal-free (os4)", "A' two-stage, zero-shot, no RFT (os4; reference)")]


def leak_share():
    out = {}
    for f in FOLDS:
        w = load(DR.BENCH / "windows" / f"ethucy_{f}.npz")
        g = w["goal"][w["eval_mask"]]
        out[f] = float(((g[:, 2] > 0) & (g[:, 3] <= 12)).mean())
    return out


def subsets(root):
    """Single-sample ADE/FDE, most-likely ADE and KDE NLL at 4.8 s on two subsets of the scored agents: goal (track
    end) beyond the 12-step horizon (no leak) and goal within it (leak); 5-scene mean, mean +- std over seeds."""
    from forecast_bench.ablation_report import kde_nll
    rows = []
    for fold in FOLDS:
        w = load(root / "windows" / f"ethucy_{fold}.npz")
        gt = scored(w)["gt"]
        g = w["goal"][w["eval_mask"]]
        leak = (g[:, 2] > 0) & (g[:, 3] <= 12)
        for label, (sample, likely, seeds) in DR.ROWS.items():
            for seed in seeds:
                p = DR.path(sample.format(s=seed), fold, root)
                if not p.exists():
                    continue
                pred = np.load(p)["pred"]
                m = DR.path(likely.format(s=seed), fold, root) if likely else None
                mode = np.load(m)["pred"] if m is not None and m.exists() else None
                for name, sub in (("goal beyond horizon", ~leak), ("goal within horizon (leak)", leak)):
                    if not sub.any():
                        continue
                    err = np.linalg.norm(pred[sub] - gt[sub][:, None], axis=-1)
                    r = {"row": label, "seed": seed, "fold": fold, "subset": name, "agents": int(sub.sum()),
                         "ss_ade": float(err.mean()), "ss_fde": float(err[..., -1].mean())}
                    if mode is not None:
                        r["ml_ade"] = float(np.linalg.norm(mode[sub][:, 0] - gt[sub], axis=-1).mean())
                    if pred.shape[1] > 1:
                        r["nll"] = float(kde_nll(pred[sub], gt[sub]).mean())
                    rows.append(r)
    df = pd.DataFrame(rows)
    per_seed = df.groupby(["row", "subset", "seed"])[["ss_ade", "ss_fde", "ml_ade", "nll"]].mean()
    return df, per_seed.groupby(["row", "subset"]).agg(["mean", "std"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = DR.collect(DR.BENCH)
    df.to_csv(args.out / "per_fold.csv", index=False)
    summ = DR.summarise(df)
    summ.to_csv(args.out / "summary.csv")
    diffs = DR.paired(PAIRS, DR.BENCH)
    diffs.to_csv(args.out / "paired.csv", index=False)
    leak = leak_share()
    hdr = ["Method"] + [f"ss ADE/FDE {DR.SEC[h]} s" for h in (3, 6, 9, 12)] + ["ml ADE/FDE 4.8 s", "KDE NLL 4.8 s", "col. 0.2 m 4.8 s (%)"]
    rows = []
    for r in DR.ROWS:
        if r not in summ.index:
            continue
        f = lambda k, d=3: DR.fmt(summ, r, k, d)
        rows.append([r] + [f"{f(f'ss_ade@{h}')} / {f(f'ss_fde@{h}')}" for h in (3, 6, 9, 12)] +
                    [f"{f('ml_ade@12')} / {f('ml_fde@12')}", f("nll@12", 2),
                     DR.fmt(summ.assign(**{"col@12_mean": 100 * summ["col@12_mean"], "col@12_std": 100 * summ["col@12_std"]}), r, "col@12", 1)])
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(x) + " |" for x in rows]
    keep = diffs if diffs.empty else diffs[diffs.metric.isin(["ss_ade@12", "ss_fde@12", "ml_ade@12", "nll@12", "col@12"])]
    md += ["", "| a − b | metric | diff [95% CI] | per seed | same sign |", "|---|---|---|---|---|"]
    md += [f"| {r.a} − {r.b} | {r.metric} | {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.per_seed} | {r.seeds_same_sign} |"
           for _, r in keep.iterrows()]
    md += ["", "Share of scored agents whose goal (track end) lies within the 4.8 s horizon (open-loop goal leak): " +
           ", ".join(f"{k} {100 * v:.1f}%" for k, v in leak.items())]
    sub_df, sub = subsets(DR.BENCH)
    sub_df.to_csv(args.out / "subsets_per_fold.csv", index=False)
    md += ["", "Goal-leak subsets at 4.8 s (5-scene mean, mean ± std over seeds; † goal rows read the track end):", "",
           "| Method | subset | ss ADE | ss FDE | ml ADE | KDE NLL |", "|---|---|---|---|---|---|"]
    for (row, subset), r in sub.iterrows():
        f = lambda k: "–" if not np.isfinite(r[(k, "mean")]) else f"{r[(k, 'mean')]:.3f} ± {r[(k, 'std')]:.3f}"
        md.append(f"| {row} | {subset} | {f('ss_ade')} | {f('ss_fde')} | {f('ml_ade')} | {f('nll')} |")
    (args.out / "openloop.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
