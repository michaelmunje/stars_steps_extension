"""Data-scaling study (D4): closed-loop metrics/stats, extra paired contrasts, open loop, scaling tables and figures.

    python scripts/data_scaling/analyze.py all        # metrics + stats + pairs + openloop + report
    python scripts/data_scaling/analyze.py report     # tables / figures only (from existing csvs)

Closed loop: paper_bench (no filter, 5 rollout seeds, single-sample ADE = expectation over rollouts, stratified block
bootstrap). Reference rows (100 % = stream_goal_nofilter = ep_rft_tsg_s{k}, SocialVAE, CV, ...) are reused from
results/goal_conditioned_2026-12-03 (same trajectories, same windows).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/data_scaling_2026-12-07"
REUSE = Path("/scratch/09865/mmunje/stars-final/results/goal_conditioned_2026-12-03")
sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
sys.path.insert(0, str(REPO / "src"))
TAGS = ["p01", "p05", "p10", "h15", "p25", "w44", "p50"]          # all-4 curve (nested)
ALL_TAGS = TAGS + ["steps_only"]
SEEDS = (1, 2, 3)
H = (4.8, 8.0, 12.0)
FULL_HOURS = 218.57
REFS = {"socialvae": "SocialVAE (in-domain LOSO / STEPS-trained)", "cv": "Constant velocity",
        "stream_goal_ethucyonly": "STREAM † ETH/UCY only (LOSO, in-domain)",
        "stream_nogoal_nofilter": "STREAM goal-free (100 %)", "stream_goal_nossl": "STREAM † without SSL (100 %)",
        "orca": "ORCA † (calibrated)", "sfm": "SFM † (calibrated)"}
PY = [sys.executable]


def method(tag):
    return "stream_goal_nofilter" if tag == "full" else f"stream_goal_ds_{tag}"


def hours() -> pd.DataFrame:
    s = pd.read_csv(OUT / "subsets/summary.csv")[["tag", "seed", "hours", "windows", "fraction_windows", "repeat"]]
    full = pd.DataFrame([{"tag": "full", "seed": k, "hours": FULL_HOURS, "windows": 175538, "fraction_windows": 1.0,
                          "repeat": 1} for k in SEEDS])
    return pd.concat([s, full], ignore_index=True)


def done(tag, k, set_):
    return (OUT / set_ / "trajectories" / f"{method(tag)}_s{k}_r4.npz").exists() or tag == "full"


def closed_loop():
    for s in ("ethucy", "steps"):
        subprocess.run(PY + ["simplenavsim/scripts/paper_bench.py", "metrics", "--set", s, "--reuse",
                             str(REUSE / s / "metrics"), "--out", str(OUT / s)], cwd=REPO, check=True)
        subprocess.run(PY + ["simplenavsim/scripts/paper_bench.py", "stats", "--out", str(OUT / s)], cwd=REPO, check=True)


def extra_pairs():
    """Per-seed paired differences: adjacent fractions, every fraction vs 100 %, STEPS-only vs all-4 at matched data."""
    import paper_bench as P
    curve = TAGS + ["full"]
    pairs = [(a, "full") for a in ALL_TAGS] + [(a, b) for a, b in zip(curve[:-1], curve[1:])] + \
            [("steps_only", "w44"), ("steps_only", "h15")]
    pairs = list(dict.fromkeys(pairs))
    for s in ("ethucy", "steps"):
        per = pd.read_csv(OUT / s / "metrics/per_window.csv.gz")
        have = set(per.method)
        out = []
        for a, b in pairs:
            for k in SEEDS:
                am, bm = f"{method(a)}_s{k}", f"{method(b)}_s{k}"
                if am not in have or bm not in have:
                    continue
                for h in H:
                    for metric in ("ade", "fde", "contact20", "contact40"):
                        d, lo, hi = P.paired(per, [am], [bm], metric, h)
                        out.append({"a": a, "b": b, "model_seed": k, "horizon_s": h, "metric": metric,
                                    "a_minus_b": d, "ci_low": lo, "ci_high": hi})
        pd.DataFrame(out).to_csv(OUT / s / "metrics/scaling_paired.csv", index=False)


def openloop():
    have = [t for t in ALL_TAGS if all((REPO / "experiments/forecast_bench/preds/ethucy_eth" / f"ep_zs_ds_{t}_s{k}.npz").exists()
                                       for k in SEEDS)]
    Z = "ep_zs_rft_tsg@1,2,3"
    ours = [Z] + [f"ep_zs_ds_{t}@1,2,3" for t in have]
    pairs = [f"ep_zs_ds_{t}@1,2,3:{Z}" for t in have]
    if "steps_only" in have and "w44" in have:
        pairs.append("ep_zs_ds_steps_only@1,2,3:ep_zs_ds_w44@1,2,3")
    subprocess.run(PY + ["simplenavsim/scripts/goal_conditioned.py", "openloop", "--out", str(OUT / "openloop"),
                         "--vs-all", "1", "--subsets", "beyond", "--ours", ";".join(ours),
                         "--refs", "ep_scratch_rft_tsg@1,2,3;ep_loso_rft_tsg@1,2,3", "--pairs", ";".join(pairs)],
                   cwd=REPO, check=True)


# ----------------------------------------------------------------------------- report


def fmt(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(v) else "–"


def sgn(lo, hi):
    return "+" if lo > 0 else ("−" if hi < 0 else "0")


def report():
    hrs = hours()
    md = []
    rows_all = []
    for s in ("ethucy", "steps"):
        st = pd.read_csv(OUT / s / "metrics/stats.csv")
        st = st[st.slice == "all"]
        f = OUT / s / "metrics/scaling_paired.csv"
        pp = pd.read_csv(f) if f.exists() and f.stat().st_size > 5 else None

        def val(row, metric, h):
            r = st[(st.row == row) & (st.metric == metric) & (st.horizon_s == h)]
            return (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]) if len(r) else (np.nan,) * 3

        for tag in ["full"] + ALL_TAGS:
            for k in SEEDS:
                for h in H:
                    for metric in ("ade", "fde", "contact20", "contact40"):
                        v, lo, hi = val(f"{method(tag)}_s{k}", metric, h)
                        hh = hrs[(hrs.tag == tag) & (hrs.seed == k)]
                        rows_all.append({"set": s, "tag": tag, "seed": k, "hours": hh.hours.iloc[0], "horizon_s": h,
                                         "metric": metric, "value": v, "ci_low": lo, "ci_high": hi})
        # table: pooled (mean over 3 model seeds) rows
        title = {"ethucy": "ETH/UCY closed loop (549 windows, held out)", "steps": "STEPS test closed loop (600 windows)"}[s]
        md.append(f"\n### {title}: single-sample ADE / FDE (m), pooled over 3 model seeds x 5 rollouts\n")
        md.append("| Training data | hours (mean of seeds) | complete seeds | " + " | ".join(f"ADE {h:g} s" for h in H) +
                  f" | FDE 8 s | contact < 0.2 m @ 8 s | contact < 0.4 m @ 8 s |")
        md.append("|---" * (6 + len(H)) + "|")
        order = ["full", "p50", "w44", "p25", "h15", "p10", "p05", "p01", "steps_only"]
        for tag in order:
            row = method(tag)
            seeds_done = sum(f"{row}_s{k}" in set(st.row) for k in SEEDS)
            if not seeds_done:
                continue
            hh = hrs[hrs.tag == tag].hours.mean()
            name = {"full": "**all 4 datasets, 100 % (STREAM †)**", "steps_only": "STEPS only (100 % of STEPS)"}.get(
                tag, f"all 4, {hrs[hrs.tag == tag].fraction_windows.mean() * 100:.1f} % ({tag})")
            cells = [fmt(*val(row, "ade", h)) for h in H] + [fmt(*val(row, "fde", 8.0))] + \
                    [fmt(*[100 * x for x in val(row, m, 8.0)], d=1) for m in ("contact20", "contact40")]
            md.append(f"| {name} | {hh:.1f} | {seeds_done} | " + " | ".join(cells) + " |")
        for ref, lab in REFS.items():
            r = ref if ref in set(st.row) else None
            if r is None:
                continue
            cells = [fmt(*val(r, "ade", h)) for h in H] + [fmt(*val(r, "fde", 8.0))] + \
                    [fmt(*[100 * x for x in val(r, m, 8.0)], d=1) for m in ("contact20", "contact40")]
            md.append(f"| {lab} (reference) | – | – | " + " | ".join(cells) + " |")
        if pp is not None and len(pp):
            md.append(f"\n**Paired differences per model seed, {s}** (a − b, 95 % CI; sign + / − = CI excludes 0; "
                      "claim = same sign in all 3 seeds)\n")
            md.append("| a | b | metric | " + " | ".join(f"{h:g} s: s1 / s2 / s3" for h in H) + " | claim |")
            md.append("|---|---|---|" + "---|" * len(H) + "---|")
            for (a, b), g in pp.groupby(["a", "b"], sort=False):
                for metric in ("ade", "contact40"):
                    cells, claims = [], []
                    for h in H:
                        x = g[(g.metric == metric) & (g.horizon_s == h)].sort_values("model_seed")
                        cells.append(" / ".join(f"{r.a_minus_b:+.3f}{sgn(r.ci_low, r.ci_high)}" for r in x.itertuples()))
                        signs = {sgn(r.ci_low, r.ci_high) for r in x.itertuples()}
                        claims.append(f"{h:g}s:{signs.pop()}" if len(x) == 3 and len(signs) == 1 and "0" not in signs else f"{h:g}s:–")
                    md.append(f"| {a} | {b} | {metric} | " + " | ".join(cells) + " | " + ", ".join(claims) + " |")
    per = pd.DataFrame(rows_all)
    per.to_csv(OUT / "scaling_per_seed.csv", index=False)
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    figure(per)
    ol = OUT / "openloop/openloop_beyond.csv"
    if ol.exists():
        t = pd.read_csv(ol)
        keep = ["method", "seeds", "ml_ade", "ml_ade_lo", "ml_ade_hi", "mean_ade", "mean_ade_lo", "mean_ade_hi",
                "min_ade", "min_ade_lo", "min_ade_hi"]
        lines = ["| Row | seeds | ADE_ML | 1-sample ADE | minADE20 |", "|---|---|---|---|---|"]
        for r in t[keep].itertuples():
            lines.append(f"| {r.method} | {r.seeds} | {fmt(r.ml_ade, r.ml_ade_lo, r.ml_ade_hi)} | "
                         f"{fmt(r.mean_ade, r.mean_ade_lo, r.mean_ade_hi)} | {fmt(r.min_ade, r.min_ade_lo, r.min_ade_hi)} |")
        pp = OUT / "openloop/openloop_paired_per_seed_beyond.csv"
        if pp.exists():
            d = pd.read_csv(pp)
            lines += ["", "Paired ADE_ML differences per model seed (a − b):", "",
                      "| a | b | s1 | s2 | s3 |", "|---|---|---|---|---|"]
            for (a, b), g in d.groupby(["a", "b"], sort=False):
                if not a.startswith("ep_zs_ds"):
                    continue
                g = g.sort_values("model_seed")
                lines.append(f"| {a} | {b} | " + " | ".join(
                    f"{r.ml_ade:+.3f} [{r.ml_ade_lo:+.3f}, {r.ml_ade_hi:+.3f}]" for r in g.itertuples()) + " |")
        (OUT / "openloop.md").write_text("\n".join(lines) + "\n")


def figure(per: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    for s in ("ethucy", "steps"):
        st = pd.read_csv(OUT / s / "metrics/stats.csv")
        st = st[(st.slice == "all") & (st.metric == "ade")]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
        for ax, h in zip(axes, H):
            d = per[(per.set == s) & (per.metric == "ade") & (per.horizon_s == h) & per.value.notna()]
            curve = d[d.tag.isin(TAGS + ["full"])]
            # per-seed points (light) and seed-mean curve with the pooled-row bootstrap CI
            ax.scatter(curve.hours, curve.value, s=14, color=blue, alpha=0.35, linewidths=0, zorder=3)
            g = curve.groupby("tag").agg(hours=("hours", "mean"), n=("seed", "size")).reset_index()
            pts = []
            for r in g.itertuples():
                row = st[(st.row == method(r.tag)) & (st.horizon_s == h)]
                if len(row) and r.n == 3:
                    pts.append((r.hours, row.value.iloc[0], row.ci_low.iloc[0], row.ci_high.iloc[0]))
            if pts:
                x, v, lo, hi = map(np.array, zip(*sorted(pts)))
                ax.fill_between(x, lo, hi, color=blue, alpha=0.15, linewidth=0)
                ax.plot(x, v, color=blue, lw=2, marker="o", ms=6, label="STREAM †, all 4 datasets (nested subsets)", zorder=4)
            so = d[d.tag == "steps_only"]
            row = st[(st.row == method("steps_only")) & (st.horizon_s == h)]
            if len(so) == 3 and len(row):
                ax.errorbar([31.9], [row.value.iloc[0]], yerr=[[row.value.iloc[0] - row.ci_low.iloc[0]], [row.ci_high.iloc[0] - row.value.iloc[0]]],
                            fmt="s", ms=8, color=orange, capsize=3, label="STREAM †, STEPS only", zorder=5)
            for ref, ls in (("socialvae", "--"), ("cv", ":"), ("stream_goal_ethucyonly", "-.")):
                r = st[(st.row == ref) & (st.horizon_s == h)]
                if len(r):
                    ax.axhline(r.value.iloc[0], color=muted, lw=1, ls=ls)
                    ax.text(0.99, r.value.iloc[0], transform=ax.get_yaxis_transform(), ha="right", s= {"socialvae": "SocialVAE", "cv": "CV", "stream_goal_ethucyonly": "STREAM † ETH/UCY-only"}[ref],
                            color=muted, fontsize=8, va="top" if ref == "cv" else "bottom")
            ax.set_xscale("log"); ax.set_xlim(1.5, 400)
            ax.set_title(f"ADE at {h:g} s", color=ink, fontsize=11)
            ax.set_xlabel("pretraining data (hours, log scale)", color=muted)
            ax.grid(True, which="major", color="#e6e5e1", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("single-sample ADE (m)", color=muted)
        axes[0].legend(frameon=False, fontsize=8, loc="lower left")
        name = {"ethucy": "Held-out ETH/UCY closed loop (549 windows)", "steps": "STEPS test closed loop (600 windows)"}[s]
        fig.suptitle(f"{name}: 95 % block-bootstrap CI of the seed-pooled row; light dots = single seeds", fontsize=10, color=ink)
        fig.tight_layout()
        fig.savefig(OUT / f"scaling_{s}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "all":
        closed_loop()
        extra_pairs()
        openloop()
    report()
