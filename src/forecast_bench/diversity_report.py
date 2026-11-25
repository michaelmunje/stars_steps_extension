"""Tables, paired CIs and figure of the STARS diversity study (branch ``stars-diversity``), agreed ETH/UCY protocol.

Per row (a sampling approach) and seed / ensemble realisation, from ``preds/ethucy_<fold>/<method>.npz``
(``forecast_bench.predict``), at 1.2 / 2.4 / 3.6 / 4.8 s: single-sample ADE/FDE (mean over the K = 20 draws),
most-likely ADE/FDE, KDE NLL, collision rate at 0.2 m (``forecast_bench.ablation_report.fold_metrics``), minADE20,
and the sample spread: per agent the RMS distance of the K samples to their mean at 4.8 s, median over the agents of
a scene (``spread``; ``spread_mean`` = mean over agents). Tables give the 5-scene mean, mean +- std over seeds.

Paired differences: 95% block-bootstrap CIs (blocks of 50 consecutive window starts of a recording, resampled
within each fold, 2000 reps, the same resample for both rows; ``forecast_bench.protocol.blocks``); each side is the
per-agent mean over its seeds (test-set variability, not seed variability), so the per-seed differences of the
5-scene means are listed too.

    python -m forecast_bench.diversity_report --out results/stars_diversity_<date>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_bench.ablation_report import COLLISION, HORIZONS, closest_by_horizon, fold_metrics, kde_nll
from forecast_bench.metrics import scored
from forecast_bench.protocol import BLOCK, blocks
from forecast_bench.windows import FOLDS, ROOT, load

BENCH = ROOT / "experiments/forecast_bench"
REPS = 2000
SEC = {3: "1.2", 6: "2.4", 9: "3.6", 12: "4.8"}

# label -> (sample method pattern, most-likely method pattern or None, seeds); {s} = seed / realisation
ROWS = {
    "Deterministic GRU (base)": ("div_det_s{s}", None, (1, 2, 3)),
    "CVAE KL 0.08 (B', 60 ep)": ("ep_loso_ts_s{s}_os4", "ep_loso_ts_s{s}_mode", (1, 2, 3)),
    "CVAE KL 0.08 (20 ep)": ("div_cvae08_s{s}_os4", "div_cvae08_s{s}_mode", (1,)),
    "CVAE KL 0.03": ("div_cvae03_s{s}_os4", "div_cvae03_s{s}_mode", (1, 2, 3)),
    "Multi-hypothesis K=6": ("div_mh_s{s}_os4", "div_mh_s{s}_mode", (1, 2, 3)),
    "Deep ensemble M=5": ("mix_ens_s{s}_os4", "mix_ens_s{s}_mode", (1, 2, 3)),
    "Bagged ensemble M=5 (65%)": ("mix_bag_s{s}_os4", "mix_bag_s{s}_mode", (1,)),
    "Mixture of experts (4 datasets)": ("mix_moe_s{s}_os4", "mix_moe_s{s}_mode", (1, 2, 3)),
    "Linear head (STARS probe), fine-tuned encoder": ("div_lin_s{s}", None, (1, 2, 3)),
    "No node features (E3nf)": ("div_nf_s{s}", None, (1, 2, 3)),
    # sensitivity
    "Deep ensemble, no oversampling": ("mix_ens_s{s}", "mix_ens_s{s}_mode", (1, 2, 3)),
    "Deep ensemble, one member per scene": ("mix_ens_scene_s{s}_os4", "mix_ens_s{s}_mode", (1, 2, 3)),
    "Deep ensemble M=3": ("mix_ens3_s{s}_os4", None, (1, 2, 3)),
    "Multi-hypothesis, no oversampling": ("div_mh_s{s}", "div_mh_s{s}_mode", (1, 2, 3)),
    "CVAE KL 0.08 (B'), no oversampling": ("ep_loso_ts_s{s}", "ep_loso_ts_s{s}_mode", (1, 2, 3)),
    "CVAE KL 0.03, no oversampling": ("div_cvae03_s{s}", "div_cvae03_s{s}_mode", (1, 2, 3)),
    "MoE, no oversampling": ("mix_moe_s{s}", "mix_moe_s{s}_mode", (1, 2, 3)),
    "MoE, gate refit on the fold's val split": ("mix_moefit_s{s}_os4", "mix_moefit_s{s}_mode", (1, 2, 3)),
    "MoE, uniform over experts": ("mix_moeuni_s{s}_os4", None, (1, 2, 3)),
    "MoE, one expert per scene": ("mix_moe_scene_s{s}_os4", "mix_moe_s{s}_mode", (1, 2, 3)),
    "Constant velocity": ("cv", None, (0,)),
}
MAIN = ["Deterministic GRU (base)", "CVAE KL 0.08 (B', 60 ep)", "CVAE KL 0.08 (20 ep)", "CVAE KL 0.03",
        "Multi-hypothesis K=6", "Deep ensemble M=5", "Bagged ensemble M=5 (65%)", "Mixture of experts (4 datasets)"]
BASE_ROWS = ["Deterministic GRU (base)", "Linear head (STARS probe), fine-tuned encoder", "No node features (E3nf)"]
BASE, CVAE = "Deterministic GRU (base)", "CVAE KL 0.08 (B', 60 ep)"
OFFSET = {("spread@12", "Deep ensemble M=5"): (-8, 8), ("spread@12", "Bagged ensemble M=5 (65%)"): (-8, -12),
          ("spread@12", "Mixture of experts (4 datasets)"): (8, -6), ("spread@12", CVAE): (-8, 8),
          ("spread@12", "CVAE KL 0.08 (20 ep)"): (8, -12), ("nll@12", CVAE): (7, -13),
          ("nll@12", "Bagged ensemble M=5 (65%)"): (8, 4), ("nll@12", "Deep ensemble M=5"): (8, -10)}
SHORT = {BASE: "deterministic", CVAE: "CVAE 0.08", "CVAE KL 0.08 (20 ep)": "CVAE 0.08, 20 ep (1 seed)", "CVAE KL 0.03": "CVAE 0.03",
         "Multi-hypothesis K=6": "multi-hypothesis", "Deep ensemble M=5": "deep ensemble",
         "Bagged ensemble M=5 (65%)": "bagged (1 realisation)", "Mixture of experts (4 datasets)": "MoE"}


def path(method: str, fold: str, root: Path) -> Path:
    return root / "preds" / f"ethucy_{fold}" / f"{method}.npz"


def spread(pred: np.ndarray) -> np.ndarray:
    """Per agent: RMS distance of the K samples to their mean at the last step ``[E]`` (0 for K = 1)."""
    last = pred[:, :, -1]
    return np.sqrt(((last - last.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for fold in FOLDS:
        windows = load(root / "windows" / f"ethucy_{fold}.npz")
        for label, (sample, likely, seeds) in ROWS.items():
            for seed in seeds:
                p = path(sample.format(s=seed), fold, root)
                if not p.exists():
                    continue
                pred = np.load(p)["pred"]
                m = path(likely.format(s=seed), fold, root) if likely else None
                mode = np.load(m)["pred"] if m is not None and m.exists() else None
                sp = spread(pred)
                rows.append({"row": label, "seed": seed, "fold": fold, **fold_metrics(windows, pred, mode),
                             "spread@12": float(np.median(sp)), "spread_mean@12": float(sp.mean())})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in df.columns if "@" in c]
    full = df.groupby(["row", "seed"]).fold.transform("nunique") == len(FOLDS)
    avg = df[full].groupby(["row", "seed"])[metrics].mean().reset_index()
    out = avg.groupby("row")[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["seeds"] = avg.groupby("row").seed.nunique()
    return out.reindex([r for r in ROWS if r in out.index])


# ----------------------------------------------------------------------------- paired block bootstrap

KEYS = [f"{m}@{h}" for h in HORIZONS for m in ("ss_ade", "ss_fde", "nll", "col")] + ["ml_ade@12", "ml_fde@12",
                                                                                       "min_ade@12", "spread_mean@12"]


def agent_stats(windows: dict, pred: np.ndarray, mode: np.ndarray | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per scored agent value and weight (0 = not counted) for every key in KEYS."""
    s = scored(windows)
    gt = s["gt"]
    err = np.linalg.norm(pred - gt[:, None], axis=-1)                                    # [E, K, T]
    ml = np.linalg.norm(mode - gt[:, None], axis=-1)[:, 0] if mode is not None else (err[:, 0] if pred.shape[1] == 1 else None)
    nll = kde_nll(pred, gt) if pred.shape[1] > 1 else None
    closest, multi = closest_by_horizon(pred, s["window"])
    one = np.ones(len(gt))
    out = {}
    for h in HORIZONS:
        out[f"ss_ade@{h}"] = (err[..., :h].mean((1, 2)), one)
        out[f"ss_fde@{h}"] = (err[..., h - 1].mean(1), one)
        out[f"nll@{h}"] = (nll[:, :h].mean(1), one) if nll is not None else None
        out[f"col@{h}"] = ((closest[:, :, h - 1] < COLLISION).mean(1), multi.astype(float))
    out["ml_ade@12"] = (ml.mean(1), one) if ml is not None else None
    out["ml_fde@12"] = (ml[:, -1], one) if ml is not None else None
    out["min_ade@12"] = (err.mean(2).min(1), one)
    out["spread_mean@12"] = (spread(pred), one)
    return out


def per_window(stats: dict, window: np.ndarray, n: int) -> dict:
    return {k: None if v is None else (np.bincount(window, v[0] * v[1], n), np.bincount(window, v[1], n))
            for k, v in stats.items()}


def paired(pairs: list[tuple[str, str]], root: Path, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = sorted({x for p in pairs for x in p})
    sums, seed_values, weights = {}, {}, {}
    for fold in FOLDS:
        windows = load(root / "windows" / f"ethucy_{fold}.npz")
        n = len(windows["ptr"]) - 1
        blk = blocks(windows)
        nb = blk.max() + 1
        counts = rng.multinomial(nb, np.full(nb, 1 / nb), size=REPS).astype(float)
        weights[fold] = counts[:, blk]                                                    # [R, W]
        window = scored(windows)["window"]
        for label in labels:
            sample, likely, seeds = ROWS[label]
            per_seed = []
            for s in seeds:
                p = path(sample.format(s=s), fold, root)
                if not p.exists():
                    continue
                m = path(likely.format(s=s), fold, root) if likely else None
                mode = np.load(m)["pred"] if m is not None and m.exists() else None
                per_seed.append((s, per_window(agent_stats(windows, np.load(p)["pred"], mode), window, n)))
            if len(per_seed) < len(seeds):
                continue
            sums[label, fold] = {k: None if per_seed[0][1][k] is None else
                                 (np.mean([ps[k][0] for _, ps in per_seed], 0), per_seed[0][1][k][1]) for k in KEYS}
            seed_values[label, fold] = {s: {k: None if ps[k] is None else ps[k][0].sum() / max(ps[k][1].sum(), 1e-9)
                                            for k in KEYS} for s, ps in per_seed}
    rows = []
    for a, b in pairs:
        if not all((x, f) in sums for x in (a, b) for f in FOLDS):
            continue
        for k in KEYS:
            if sums[a, FOLDS[0]][k] is None or sums[b, FOLDS[0]][k] is None:
                continue
            point, reps = [], []
            for f in FOLDS:
                (na, da), (nb_, db) = sums[a, f][k], sums[b, f][k]
                point.append(na.sum() / da.sum() - nb_.sum() / db.sum())
                w = weights[f]
                reps.append((w @ na) / np.maximum(w @ da, 1e-9) - (w @ nb_) / np.maximum(w @ db, 1e-9))
            lo, hi = np.percentile(np.mean(reps, 0), [2.5, 97.5])
            common = sorted(set(seed_values[a, FOLDS[0]]) & set(seed_values[b, FOLDS[0]]))
            per_seed = [np.mean([seed_values[a, f][s][k] - seed_values[b, f][s][k] for f in FOLDS]) for s in common]
            rows.append({"a": a, "b": b, "metric": k, "diff": np.mean(point), "lo": lo, "hi": hi,
                         "per_seed": " ".join(f"{v:+.3f}" for v in per_seed),
                         "seeds_same_sign": (all(v < 0 for v in per_seed) or all(v > 0 for v in per_seed)) if per_seed else None})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables

def fmt(summary: pd.DataFrame, row: str, key: str, digits: int = 3) -> str:
    if row not in summary.index or np.isnan(summary.loc[row, f"{key}_mean"]):
        return "–"
    m, s = summary.loc[row, f"{key}_mean"], summary.loc[row, f"{key}_std"]
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if not np.isnan(s) else "")


def tables(summary: pd.DataFrame, diffs: pd.DataFrame, per_fold: pd.DataFrame) -> str:
    out = []
    rows = [r for r in ROWS if r in summary.index]
    out += ["### Open loop at 4.8 s (5-scene mean, mean ± std over seeds / ensemble realisations)", "",
            "| row | seeds | single-sample ADE | single-sample FDE | most-likely ADE | KDE NLL | collisions @0.2 m | "
            "sample spread (m) | minADE20 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r} | {int(summary.loc[r, 'seeds'])} | {fmt(summary, r, 'ss_ade@12')} | {fmt(summary, r, 'ss_fde@12')} | "
                   f"{fmt(summary, r, 'ml_ade@12')} | {fmt(summary, r, 'nll@12', 2)} | {fmt(summary, r, 'col@12')} | "
                   f"{fmt(summary, r, 'spread@12')} | {fmt(summary, r, 'min_ade@12')} |")
    out += ["", "### Single-sample ADE / FDE per horizon (m)", "", "| row | 1.2 s | 2.4 s | 3.6 s | 4.8 s |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r} | " + " | ".join(f"{fmt(summary, r, f'ss_ade@{h}')} / {fmt(summary, r, f'ss_fde@{h}')}"
                                            for h in HORIZONS) + " |")
    out += ["", "### KDE NLL and collisions @0.2 m per horizon", "", "| row | NLL 1.2 / 2.4 / 3.6 / 4.8 s | collisions 1.2 / 2.4 / 3.6 / 4.8 s |",
            "|---|---|---|"]
    for r in rows:
        out.append(f"| {r} | " + " / ".join(fmt(summary, r, f"nll@{h}", 2).split(" ±")[0] for h in HORIZONS) + " | "
                   + " / ".join(fmt(summary, r, f"col@{h}").split(" ±")[0] for h in HORIZONS) + " |")
    out += ["", "### Per held-out scene at 4.8 s (single-sample ADE; KDE NLL; spread), mean over seeds", "",
            "| row | " + " | ".join(FOLDS) + " |", "|---|" + "---|" * len(FOLDS)]
    pf = per_fold.groupby(["row", "fold"])[["ss_ade@12", "nll@12", "spread@12"]].mean()
    for r in rows:
        cells = []
        for f in FOLDS:
            if (r, f) not in pf.index:
                cells.append("–")
                continue
            v = pf.loc[(r, f)]
            cells.append(f"{v['ss_ade@12']:.3f}; {v['nll@12']:.2f}; {v['spread@12']:.2f}" if not np.isnan(v["nll@12"])
                         else f"{v['ss_ade@12']:.3f}")
        out.append(f"| {r} | " + " | ".join(cells) + " |")
    if len(diffs):
        out += ["", "### Paired differences (a − b), 95% block-bootstrap CI; per-seed differences of the 5-scene means", "",
                "| a | b | metric | a − b | 95% CI | per seed |", "|---|---|---|---|---|---|"]
        for d in diffs.itertuples():
            star = "" if d.lo <= 0 <= d.hi else " *"
            out.append(f"| {d.a} | {d.b} | {d.metric} | {d.diff:+.3f}{star} | [{d.lo:+.3f}, {d.hi:+.3f}] | {d.per_seed} |")
    return "\n".join(out)


def figure(summary: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in MAIN if r in summary.index]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # fixed slot order
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, key, label in ((axes[0], "spread@12", "sample spread at 4.8 s (m)"),
                           (axes[1], "nll@12", "KDE NLL at 4.8 s (nats, lower is better)")):
        for r, c in zip(rows, colors):
            x, xe = summary.loc[r, "ss_ade@12_mean"], summary.loc[r, "ss_ade@12_std"]
            y, ye = summary.loc[r, f"{key}_mean"], summary.loc[r, f"{key}_std"]
            if np.isnan(y):
                continue
            ax.errorbar(x, y, xerr=0 if np.isnan(xe) else xe, yerr=0 if np.isnan(ye) else ye, fmt="o", color=c,
                        ms=9, capsize=3, elinewidth=1.5, mec="white", mew=1, label=r, zorder=3)
            ax.annotate(SHORT.get(r, r), (x, y), xytext=OFFSET.get((key, r), (7, 4)), textcoords="offset points",
                        fontsize=8, color="#3a3a3a", ha="right" if OFFSET.get((key, r), (7, 4))[0] < 0 else "left")
        ax.set_xlabel("single-sample ADE at 4.8 s (m, lower is better)")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.25 * (hi - lo), hi + 0.08 * (hi - lo))   # room for the direct labels
        ax.set_ylabel(label)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Diversity vs accuracy")
    axes[1].set_title("Calibration vs accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(out, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=BENCH)
    parser.add_argument("--no-ci", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = collect(args.root)
    df.to_csv(args.out / "per_fold_seed.csv", index=False)
    summary = summarise(df)
    summary.to_csv(args.out / "summary.csv")
    pairs = [(r, BASE) for r in ROWS if r not in (BASE, "Constant velocity")]
    pairs += [(r, CVAE) for r in MAIN if r not in (BASE, CVAE)]
    pairs += [("Mixture of experts (4 datasets)", "Deep ensemble M=5"), ("Multi-hypothesis K=6", "Deep ensemble M=5"),
              ("CVAE KL 0.03", "Deep ensemble M=5"), ("Multi-hypothesis K=6", "CVAE KL 0.03")]
    diffs = pd.DataFrame() if args.no_ci else paired(pairs, args.root)
    diffs.to_csv(args.out / "paired.csv", index=False)
    (args.out / "tables.md").write_text(tables(summary, diffs, df) + "\n")
    figure(summary, args.out / "ade_vs_diversity.png")
    print((args.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
