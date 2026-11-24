"""Tables and figure of the STARS + physics hybrid study (branch stars-hybrid).

Reads the closed-loop run dirs ``<out>/closed_loop/ep<seed>`` (one per STARS pretraining seed, written by
``ethucy_benchmark.py run/aggregate``) and the open-loop scores ``<out>/open_loop``; writes ``<out>/tables.md``,
``<out>/closed_loop_summary.csv``, ``<out>/diversity.csv`` and ``<out>/figures/ade_vs_contacts.png``.

Diversity: for every agent scored at the horizon, the mean pairwise distance between its positions at the horizon
in the 5 rollouts (rollout seeds 0-4) of the same window; averaged over agents. Deterministic rows are 0.

    python simplenavsim/scripts/hybrid_summary.py --out results/stars_hybrid_2026-11-23
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (1, 2, 3)
BASES = {"ep_zs": "A", "ep_zs_rft": "A+RFT", "ep_loso": "B", "ep_loso_rft": "B+RFT"}
KIND = {"sfm": "intent + SFM", "orca": "intent + ORCA", "sfmf": "SFM filter", "orcaf": "ORCA filter",
        "blend": "CV blend"}
PRIV = {"sfm", "orca", "goal_straight"}            # read the oracle goal (†)


FIGURE_ROWS = ["cv", "sfm", "orca", "sfm_cvgoal", "orca_cvgoal", "stars_ep_zs", "stars_ep_zs_os1", "stars_ep_zs_mode",
               "stars_ep_zs_rft", "stars_ep_loso_rft", "hyb_sfm_ep_zs", "hyb_orca_ep_zs", "hyb_sfmf_ep_zs",
               "hyb_orcaf_ep_zs", "hyb_blend_ep_zs", "hyb_orca_ep_zs_mode"]


def label(m: str) -> str:
    fixed = {"ground_truth": "Ground truth (real)", "cv": "Constant velocity", "sfm": "SFM (calibrated) †",
             "orca": "ORCA (calibrated) †", "sfm_cvgoal": "SFM, CV goal", "orca_cvgoal": "ORCA, CV goal"}
    if m in fixed:
        return fixed[m]
    if m.startswith("hyb_"):
        _, kind, rest = m.split("_", 2)
        mode = rest.endswith("_mode")
        return f"{BASES[rest.removesuffix('_mode')]} + {KIND[kind]}" + (" (mode intent)" if mode else "")
    base = m.removeprefix("stars_")
    for suffix, text in (("_os1", ", no oversampling"), ("_mode", ", mode"), ("", ", 4x oversampling")):
        if base.endswith(suffix) and base.removesuffix(suffix) in BASES:
            return f"STARS {BASES[base.removesuffix(suffix)]}{text}"
    return m


def order(methods) -> list[str]:
    head = ["ground_truth", "cv", "sfm", "orca", "sfm_cvgoal", "orca_cvgoal"]
    stars = [f"stars_{b}{s}" for b in BASES for s in ("", "_os1", "_mode")]
    hyb = [f"hyb_{k}_{b}{m}" for b in BASES for k in KIND for m in ("", "_mode")]
    return [m for m in head + stars + hyb if m in set(methods)]


def diversity(run: Path, methods, horizons=(8.0, 12.0)) -> pd.DataFrame:
    manifest = [json.loads(line) for line in open(run / "scenario_manifest.jsonl")]
    rows = []
    for m in methods:
        files = sorted((run / "trajectories").glob(f"{m}_s[0-9].npz"))
        if len(files) < 2:
            rows.append({"method": m, **{f"div@{h:g}": 0.0 for h in horizons}})
            continue
        trajs = [np.load(f) for f in files]
        out = {"method": m}
        for h in horizons:
            step, vals = round(h / 0.4), []
            for w in manifest:
                ids = w["scored"].get(str(h), [])
                if not ids:
                    continue
                idx = [w["cohort"].index(i) for i in ids]
                end = np.stack([t[w["scene_id"]][idx, step - 1] for t in trajs])       # [R, A, 2]
                d = [np.linalg.norm(end[a] - end[b], axis=-1) for a, b in itertools.combinations(range(len(end)), 2)]
                vals.append(np.mean(d, 0))
            out[f"div@{h:g}"] = float(np.concatenate(vals).mean())
        rows.append(out)
    return pd.DataFrame(rows)


def closed_loop(out: Path) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        run = out / "closed_loop" / f"ep{seed}"
        if not (run / "metrics" / "aggregate.csv").exists():
            continue
        agg = pd.read_csv(run / "metrics" / "aggregate.csv").query("level == 'micro'")
        kin = pd.read_csv(run / "metrics" / "kinematics.csv").set_index("method")
        methods = order(agg.method.unique())
        div = diversity(run, methods).set_index("method")
        for m in methods:
            r = {"seed": seed, "method": m}
            for (h, metric), g in agg[agg.method == m].groupby(["horizon_s", "metric"]):
                v = g.iloc[0]
                r[f"{metric}@{h:g}"], r[f"{metric}@{h:g}_lo"], r[f"{metric}@{h:g}_hi"] = v.value, v.ci_low, v.ci_high
            for q in ("speed", "acceleration", "turning", "nn_distance"):
                r[f"w1_{q}"] = kin.loc[m, f"{q}_w1_vs_gt"] if m in kin.index else np.nan
            r["speed_mean"] = kin.loc[m, "speed_mean"] if m in kin.index else np.nan
            r.update(div.loc[m].to_dict() if m in div.index else {})
            rows.append(r)
    return pd.DataFrame(rows)


def paired(out: Path) -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        p = out / "closed_loop" / f"ep{seed}" / "metrics" / "paired.csv"
        if p.exists():
            frames.append(pd.read_csv(p).query("level == 'micro'").assign(seed=seed))
    return pd.concat(frames) if frames else pd.DataFrame()


def verdict(rows: pd.DataFrame) -> str:
    """'lower' / 'higher' when every seed's CI excludes 0 on the same side, else 'n.s.'."""
    if rows.empty:
        return ""
    if (rows.ci_high < 0).all():
        return "lower"
    if (rows.ci_low > 0).all():
        return "higher"
    return "n.s."


def ci(r, key, digits=3, pct=False):
    if pd.isna(r.get(key, np.nan)):
        return ""
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.{digits}f}")
    return f"{f(r[key])} [{f(r[key + '_lo'])}, {f(r[key + '_hi'])}]"


def tables(out: Path, cl: pd.DataFrame, pr: pd.DataFrame) -> str:
    lines = []
    s1 = cl[cl.seed == 1].set_index("method")
    lines += ["### Closed loop, pretraining seed 1 (all rows; 95% block-bootstrap CI over 5 rollout seeds)", "",
              "| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | FDE 12 s | contact <0.2 m @8 s (%) | contact <0.4 m @8 s (%) | diversity @8 s (m) |",
              "|---|---|---|---|---|---|---|---:|"]
    for m in s1.index:
        r = s1.loc[m]
        if m == "ground_truth":
            lines.append(f"| {label(m)} | | | | | {100 * r['contact20@8']:.1f} | {100 * r['contact40@8']:.1f} | |")
            continue
        lines.append(f"| {label(m)} | {ci(r, 'ade@4.8')} | {ci(r, 'ade@8')} | {ci(r, 'ade@12')} | {r['fde@12']:.2f} | "
                     f"{ci(r, 'contact20@8', pct=True)} | {ci(r, 'contact40@8', pct=True)} | {r.get('div@8', np.nan):.3f} |")
    lines += ["", "### Realism at 8 s, pretraining seed 1 (Wasserstein-1 to the recorded distributions; lower is better)", "",
              "| Method | mean speed (m/s) | W1 speed | W1 accel | W1 turning (deg/s) | W1 NN dist | diversity @12 s (m) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in s1.index:
        r = s1.loc[m]
        cells = "| | | | |" if m == "ground_truth" else \
            f"{r.w1_speed:.3f} | {r.w1_acceleration:.3f} | {r.w1_turning:.2f} | {r.w1_nn_distance:.3f} | {r.get('div@12', np.nan):.3f} |"
        lines.append(f"| {label(m)} | {r.speed_mean:.3f} | {cells}")
    multi = cl.groupby("method").seed.nunique()
    multi = [m for m in order(multi.index) if multi[m] == len(SEEDS)]
    cols = ["ade@4.8", "ade@8", "ade@12", "contact20@8", "w1_speed", "w1_acceleration", "w1_turning", "w1_nn_distance", "div@8"]
    lines += ["", f"### Closed loop, mean ± sd over pretraining seeds {', '.join(map(str, SEEDS))}", "",
              "| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for m in multi:
        g = cl[cl.method == m]
        cells = []
        for c in cols:
            sc = 100 if c.startswith("contact") else 1
            cells.append(f"{sc * g[c].mean():.3f} ± {sc * g[c].std():.3f}" if c in g and g[c].notna().all() else "")
        lines.append(f"| {label(m)} | " + " | ".join(cells) + " |")
    if not pr.empty:
        lines += ["", "### Paired differences (hybrid minus reference), micro, 95% block-bootstrap CI, per pretraining seed",
                  "", "Verdict: 'lower'/'higher' only if the CI excludes 0 on the same side in every available seed.", "",
                  "| Hybrid | vs | metric | " + " | ".join(f"seed {s}" for s in SEEDS) + " | verdict |",
                  "|---|---|---|" + "---|" * len(SEEDS) + "---|"]
        hyb = [m for m in order(set(pr.a)) if m.startswith("hyb_")]
        for h in hyb:
            base = "stars_" + h.split("_", 2)[2].removesuffix("_mode")
            for ref in (f"{base}_os1", base, f"{base}_mode", "cv", "sfm_cvgoal", "orca_cvgoal"):
                for metric, hz in (("ade", 4.8), ("ade", 8.0), ("ade", 12.0), ("contact20", 8.0)):
                    g = pr[(pr.a == h) & (pr.b == ref) & (pr.metric == metric) & (pr.horizon_s == hz)]
                    if g.empty:
                        continue
                    sc = 100 if metric.startswith("contact") else 1
                    cells = []
                    for s in SEEDS:
                        x = g[g.seed == s]
                        cells.append(f"{sc * x.a_minus_b.iloc[0]:+.3f} [{sc * x.ci_low.iloc[0]:+.3f}, {sc * x.ci_high.iloc[0]:+.3f}]"
                                     if len(x) else "")
                    lines.append(f"| {label(h)} | {label(ref)} | {metric}@{hz:g}{' (pts)' if sc == 100 else ''} | "
                                 + " | ".join(cells) + f" | {verdict(g)} |")
    return "\n".join(lines)


def open_loop_tables(out: Path) -> str:
    p = out / "open_loop" / "open_loop.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p, header=[0, 1], index_col=0)
    lines = ["### Open loop (ETH/UCY LOSO test scenes, 5-fold mean; mean ± sd over seeds)", "",
             "| Row | seeds | ADE/FDE 1.2 s | ADE/FDE 2.4 s | ADE/FDE 3.6 s | ADE/FDE 4.8 s | mode ADE/FDE 4.8 s | KDE NLL 4.8 s | collisions <0.2 m 4.8 s |",
             "|---|---:|---|---|---|---|---|---:|---:|"]
    names = {"cv": "Constant velocity", "ground_truth": "Ground truth"}
    for b, lab in (("zs", "A"), ("zs_rft", "A+RFT"), ("loso", "B"), ("loso_rft", "B+RFT")):
        names[f"ep_{b}"] = f"STARS {lab}"
        for k, kl in KIND.items():
            names[f"ep_{b}_h{k}"] = f"{lab} + {kl}"
    for row in [r for r in names if r in t.index]:
        r = t.loc[row]
        g = lambda k, s="mean": r.get((k, s), np.nan)
        sd = lambda k: f"±{g(k, 'std'):.3f}" if pd.notna(g(k, "std")) else ""
        n = int(r[("seeds", "n")]) if pd.notna(r.get(("seeds", "n"), np.nan)) else 1
        if row == "ground_truth":
            lines.append(f"| Ground truth | | | | | | | | {100 * g('col20@4.8'):.1f}% |")
            continue
        hs = [f"{g(f'ade@{h}'):.3f}{sd(f'ade@{h}')} / {g(f'fde@{h}'):.3f}" for h in (1.2, 2.4, 3.6, 4.8)]
        mode = f"{g('mode_ade@4.8'):.3f} / {g('mode_fde@4.8'):.3f}" if pd.notna(g("mode_ade@4.8")) else "–"
        nll = f"{g('nll@4.8'):.2f}" if pd.notna(g("nll@4.8")) else "–"
        lines.append(f"| {names[row]} | {n} | " + " | ".join(hs) + f" | {mode} | {nll} | {100 * g('col20@4.8'):.1f}% |")
    pp = out / "open_loop" / "open_loop_paired.csv"
    if pp.exists():
        d = pd.read_csv(pp)
        lines += ["", "### Open loop paired differences (a - b, 5-fold mean, 95% block-bootstrap CI)", "",
                  "| comparison | ADE 1.2 s | ADE 4.8 s | FDE 4.8 s | mode ADE 4.8 s | NLL 4.8 s | collisions 4.8 s (pts) |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            if "(seed" in r["comparison"]:
                continue
            cell = lambda k, sc=1: (f"{sc * r[k + '_diff']:+.3f} [{sc * r[k + '_lo']:+.3f}, {sc * r[k + '_hi']:+.3f}]"
                                    if pd.notna(r.get(k + "_diff", np.nan)) else "–")
            lines.append(f"| {r['comparison']} | {cell('ade@1.2')} | {cell('ade@4.8')} | {cell('fde@4.8')} | "
                         f"{cell('mode_ade@4.8')} | {cell('nll@4.8')} | {cell('col20@4.8', 100)} |")
    return "\n".join(lines)


FAMILY = {"stars": ("#2a78d6", "STARS (learned)"), "hyb": ("#eb6834", "Hybrid (STARS + physics / CV)"),
          "phys": ("#1baf7a", "Physics (SFM / ORCA)"), "cv": ("#52514e", "Constant velocity")}


OFFSET = {"orca": (8, -12), "hyb_orca_ep_zs_mode": (8, 6), "stars_ep_zs_rft": (8, -12), "stars_ep_zs_mode": (8, 5),
          "hyb_sfmf_ep_zs": (8, -12), "hyb_sfm_ep_zs": (8, 5), "sfm": (8, -4), "orca_cvgoal": (8, -4)}


def figure(out: Path, cl: pd.DataFrame, seed: int = 1, show=None) -> None:
    """Closed-loop ADE at 8 s vs the share of agents with a non-group contact (< 0.2 m and < 0.4 m) within 8 s,
    one pretraining seed; vertical bars are 95% block-bootstrap CIs of the ADE."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = cl[cl.seed == seed].set_index("method")
    rows = [m for m in f.index if m != "ground_truth" and (show is None or m in show)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, key, thr in ((axes[0], "contact20@8", "0.2"), (axes[1], "contact40@8", "0.4")):
        real = f.loc["ground_truth", key] * 100
        ax.axvline(real, color="#8a8984", lw=1.2, ls="--", zorder=1)
        ax.text(real, 1.0, f" real ({real:.1f}%)", transform=ax.get_xaxis_transform(), va="top", ha="left",
                fontsize=8.5, color="#52514e")
        for m in rows:
            r = f.loc[m]
            fam = "hyb" if m.startswith("hyb_") else "stars" if m.startswith("stars_") else "cv" if m == "cv" else "phys"
            color = FAMILY[fam][0]
            x, y = 100 * r[key], r["ade@8"]
            ax.errorbar(x, y, yerr=[[y - r["ade@8_lo"]], [r["ade@8_hi"] - y]], fmt="o", ms=8,
                        mfc="white" if m in PRIV else color, mec=color, mew=2, ecolor=color, elinewidth=0.8,
                        alpha=0.9, capsize=0, zorder=3)
            ax.annotate(label(m), (x, y), xytext=OFFSET.get(m, (8, -4)), textcoords="offset points", fontsize=7.5,
                        color="#0b0b0b")
        ax.set_xlabel(f"agents with a non-group contact < {thr} m within 8 s (%)")
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("closed-loop ADE at 8 s (m), 95% CI")
    for fam, (color, name) in FAMILY.items():
        axes[0].plot([], [], "o", ms=8, color=color, label=name)
    axes[0].plot([], [], "o", ms=8, mfc="white", mec="#1baf7a", mew=2, label="† uses the oracle goal (privileged)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"ETH/UCY closed loop, 549 windows: accuracy vs close contacts (STARS pretraining seed {seed}, 5 rollouts)",
                 fontsize=11)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "ade_vs_contacts.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cl, pr = closed_loop(args.out), paired(args.out)
    cl.to_csv(args.out / "closed_loop_summary.csv", index=False)
    text = tables(args.out, cl, pr) + "\n\n" + open_loop_tables(args.out) + "\n"
    (args.out / "tables.md").write_text(text)
    if (cl.seed == 1).any():
        figure(args.out, cl, show=FIGURE_ROWS)
    print(text)


if __name__ == "__main__":
    main()
