"""Tables and figure of the final STARS configuration study (branch stars-final).

Reads ``<out>/closed_loop/s<k>`` (k = 1, 2, 3; written by ``ethucy_benchmark.py run/aggregate``). Seed k means STARS
pretraining seed k for the A / B / RFT rows and ensemble realisation / model seed k for the diversity rows
(``stars_div_*_m<k>``; names are normalised by dropping ``_m<k>``). Writes ``<out>/tables.md``,
``<out>/closed_loop_summary.csv``, ``<out>/paired_3seed.csv`` and ``<out>/figures/ade_vs_contacts.png``.

A paired claim needs the 95% block-bootstrap CI to exclude 0 with the same sign in all three seeds.
Diversity: per scored agent, the mean pairwise distance between its positions at 8 s in the 5 rollouts.

    python simplenavsim/scripts/final_summary.py --out results/stars_final_2026-11-24
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hybrid_summary import diversity  # noqa: E402

SEEDS = (1, 2, 3)
H = (4.8, 8.0, 12.0)
BASES = {"ep_zs": "A", "ep_zs_rft": "A+RFT", "ep_loso": "B", "ep_loso_rft": "B+RFT", "div_ens": "Ensemble",
         "div_cvae03": "CVAE 0.03", "div_det": "Deterministic"}
KIND = {"sfm": "intent + SFM", "orca": "intent + ORCA", "sfmf": "SFM filter", "orcaf": "ORCA filter",
        "blend": "CV blend", "orcas": "soft ORCA filter", "blendos": "CV blend + soft ORCA"}


def norm(m: str) -> str:
    return re.sub(r"_m[123](?=$|_)", "", m)


def label(m: str) -> str:
    fixed = {"ground_truth": "Real (recorded)", "cv": "Constant velocity", "sfm": "SFM †", "orca": "ORCA †",
             "sfm_cvgoal": "SFM, CV goal", "orca_cvgoal": "ORCA, CV goal"}
    if m in fixed:
        return fixed[m]
    if m.startswith("hyb_"):
        _, kind, rest = m.split("_", 2)
        return f"{BASES.get(rest.removesuffix('_mode'), rest)} + {KIND[kind]}" + (" (mode)" if rest.endswith("_mode") else "")
    base = m.removeprefix("stars_")
    for suffix, text in (("_os1", ""), ("_mode", ", mode"), ("", ", 4x oversampling")):
        if base.endswith(suffix) and base.removesuffix(suffix) in BASES:
            return f"STARS {BASES[base.removesuffix(suffix)]}{text}"
    return m


MAIN = ["ground_truth", "cv", "sfm", "orca", "sfm_cvgoal", "orca_cvgoal",
        "stars_ep_zs_os1", "hyb_blend_ep_zs", "hyb_orcaf_ep_zs", "hyb_orcas_ep_zs", "hyb_blendos_ep_zs",
        "stars_ep_zs_rft_os1", "hyb_blend_ep_zs_rft", "hyb_orcaf_ep_zs_rft", "hyb_orcas_ep_zs_rft", "hyb_blendos_ep_zs_rft",
        "stars_ep_loso_os1", "hyb_blend_ep_loso", "hyb_orcaf_ep_loso", "hyb_orcas_ep_loso", "hyb_blendos_ep_loso",
        "stars_ep_loso_rft_os1", "hyb_blend_ep_loso_rft", "hyb_orcaf_ep_loso_rft", "hyb_orcas_ep_loso_rft",
        "hyb_blendos_ep_loso_rft",
        "stars_div_cvae03", "stars_div_cvae03_os1", "stars_div_ens", "stars_div_ens_os1", "hyb_blend_div_ens",
        "hyb_orcaf_div_ens", "hyb_orcas_div_ens", "hyb_blendos_div_ens"]

PAIRS = []
for b in ("ep_zs", "ep_loso"):   # task 1: RFT vs CV, vs the non-RFT rows
    raw, rft = f"stars_{b}_os1", f"stars_{b}_rft_os1"
    PAIRS += [(rft, "cv"), (rft, raw)]
    for k in ("blend", "orcaf", "orcas", "blendos"):
        PAIRS += [(f"hyb_{k}_{b}_rft", "cv"), (f"hyb_{k}_{b}_rft", f"hyb_{k}_{b}"), (f"hyb_{k}_{b}_rft", rft)]
for b in ("ep_zs", "ep_loso"):   # task 2: soft filter vs base, hard filter, CV
    base = f"stars_{b}_os1"
    PAIRS += [(f"hyb_orcas_{b}", base), (f"hyb_orcas_{b}", f"hyb_orcaf_{b}"), (f"hyb_orcas_{b}", "cv"),
              (f"hyb_blendos_{b}", f"hyb_blend_{b}"), (f"hyb_blendos_{b}", "cv")]
for k in ("blend", "orcaf", "orcas", "blendos"):   # task 3: ensemble planner
    h = f"hyb_{k}_div_ens"
    PAIRS += [(h, "cv"), (h, "stars_div_ens_os1"), (h, "stars_div_ens"), (h, "stars_div_cvae03"), (h, "stars_div_cvae03_os1"),
              (h, "orca_cvgoal"), (h, "sfm_cvgoal"), (h, "orca"), (h, "sfm"), (h, f"hyb_{k}_ep_zs_rft"), (h, f"hyb_{k}_ep_loso_rft")]
PAIRS += [("stars_div_ens_os1", "cv"), ("stars_div_ens_os1", "stars_div_cvae03_os1"), ("stars_div_ens", "stars_div_cvae03"),
          ("stars_div_ens_os1", "stars_div_ens")]
PAIRS = list(dict.fromkeys(PAIRS))


def load(out: Path):
    rows, prs = [], []
    for s in SEEDS:
        run = out / "closed_loop" / f"s{s}"
        agg = pd.read_csv(run / "metrics" / "aggregate.csv").query("level == 'micro'")
        kin = pd.read_csv(run / "metrics" / "kinematics.csv").set_index("method")
        methods = sorted(agg.method.unique())
        div = diversity(run, methods, horizons=(8.0,)).set_index("method")
        for m in methods:
            a = agg[agg.method == m]
            r = {"seed": s, "method": norm(m), "raw_method": m}
            for h in H:
                v = a[(a.metric == "ade") & (a.horizon_s == h)]
                if len(v):
                    r[f"ade{h:g}"], r[f"ade{h:g}_lo"], r[f"ade{h:g}_hi"] = v.iloc[0][["value", "ci_low", "ci_high"]]
            for c in ("contact20", "contact40"):
                v = a[(a.metric == c) & (a.horizon_s == 8.0)]
                r[c] = float(v.iloc[0].value) if len(v) else np.nan
            for q in ("speed", "acceleration", "turning", "nn_distance"):
                r[f"w1_{q}"] = kin.loc[m, f"{q}_w1_vs_gt"] if m in kin.index else np.nan
            r["speed_mean"] = kin.loc[m, "speed_mean"] if m in kin.index else np.nan
            r["div8"] = div.loc[m, "div@8"]
            rows.append(r)
        p = pd.read_csv(run / "metrics" / "paired.csv").query("level == 'micro'")
        p = p.assign(seed=s, a=p.a.map(norm), b=p.b.map(norm))
        prs.append(p)
    return pd.DataFrame(rows), pd.concat(prs)


def three_seed(pr: pd.DataFrame) -> pd.DataFrame:
    out = []
    for a, b in PAIRS:
        for metric, h in [("ade", 4.8), ("ade", 8.0), ("ade", 12.0), ("contact20", 8.0), ("contact40", 8.0)]:
            f = pr[(pr.a == a) & (pr.b == b) & (pr.metric == metric) & (pr.horizon_s == h)]
            flip = False
            if f.empty:
                f = pr[(pr.a == b) & (pr.b == a) & (pr.metric == metric) & (pr.horizon_s == h)]
                flip = True
            if f.seed.nunique() < len(SEEDS):
                continue
            f = f.sort_values("seed")
            d, lo, hi = f.a_minus_b.to_numpy(), f.ci_low.to_numpy(), f.ci_high.to_numpy()
            if flip:
                d, lo, hi = -d, -hi, -lo
            sig = bool((lo > 0).all() or (hi < 0).all())
            out.append({"a": a, "b": b, "metric": metric, "horizon_s": h, "mean_diff": d.mean(),
                        "seed_diffs": " ".join(f"{x:+.3f}" for x in d),
                        "seed_cis": " ".join(f"[{l:+.3f},{u:+.3f}]" for l, u in zip(lo, hi)), "all_seeds": sig})
    return pd.DataFrame(out)


def cell(d: pd.DataFrame, a, b, metric, h, pct=False) -> str:
    f = d[(d.a == a) & (d.b == b) & (d.metric == metric) & (d.horizon_s == h)]
    if f.empty:
        return ""
    r = f.iloc[0]
    v = r.mean_diff * (100 if pct else 1)
    txt = f"{v:+.1f}" if pct else f"{v:+.3f}"
    return f"**{txt}**" if r.all_seeds else f"n.s. ({txt})"


def tables(cl: pd.DataFrame, d: pd.DataFrame) -> str:
    g = cl.groupby("method")
    lines = ["# Final STARS configuration: full tables", "",
             "Closed loop, 549 windows, 5 rollout seeds; mean ± sd over seeds 1-3 (ADE in m, contacts at 8 s in %, "
             "W1 at 8 s, diversity at 8 s in m).", "",
             "| Method | n | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m | contact <0.4 m | mean speed | W1 speed | W1 accel | "
             "W1 turn | W1 NN dist | diversity |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ms = [m for m in MAIN if m in g.groups] + sorted(set(g.groups) - set(MAIN))
    for m in ms:
        f = g.get_group(m)
        def ms_(c, k=3, scale=1):
            v = f[c].dropna() * scale
            if v.empty:
                return ""
            return f"{v.mean():.{k}f}" + (f"±{v.std():.{k}f}" if len(v) > 1 else "")
        lines.append(f"| {label(m)} | {len(f)} | {ms_('ade4.8')} | {ms_('ade8')} | {ms_('ade12')} | {ms_('contact20', 1, 100)} | "
                     f"{ms_('contact40', 1, 100)} | {ms_('speed_mean')} | {ms_('w1_speed')} | {ms_('w1_acceleration')} | "
                     f"{ms_('w1_turning', 1)} | {ms_('w1_nn_distance')} | {ms_('div8', 2)} |")
    lines += ["", "## Paired differences (a − b), all three seeds", "",
              "Bold: the 95% CI excludes 0 with the same sign in all three seeds (value = mean of the three per-seed "
              "differences). Contacts in percentage points.", "",
              "| a | b | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m | contact <0.4 m |", "|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        if d[(d.a == a) & (d.b == b)].empty:
            continue
        lines.append(f"| {label(a)} | {label(b)} | {cell(d, a, b, 'ade', 4.8)} | {cell(d, a, b, 'ade', 8.0)} | "
                     f"{cell(d, a, b, 'ade', 12.0)} | {cell(d, a, b, 'contact20', 8.0, True)} | "
                     f"{cell(d, a, b, 'contact40', 8.0, True)} |")
    lines += ["", "Per-seed differences and CIs: `paired_3seed.csv`."]
    return "\n".join(lines) + "\n"


FIG = {  # method -> (planner family, executor)
    "cv": ("Physics / CV", "raw"), "sfm": ("Physics / CV", "sfm†"), "orca": ("Physics / CV", "orca†"),
    "sfm_cvgoal": ("Physics / CV", "sfm"), "orca_cvgoal": ("Physics / CV", "orca"),
    "stars_div_cvae03_os1": ("CVAE 0.03 + RFT", "raw"),
}
for b, fam in (("ep_zs", "A"), ("ep_zs_rft", "A+RFT"), ("ep_loso_rft", "B+RFT"), ("div_ens", "Ensemble + RFT")):
    FIG[f"stars_{b}_os1"] = (fam, "raw")
    for k in ("blend", "orcaf", "orcas", "blendos"):
        FIG[f"hyb_{k}_{b}"] = (fam, k)


def figure(out: Path, cl: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"Physics / CV": "#52514e", "A": "#2a78d6", "A+RFT": "#eb6834", "B+RFT": "#1baf7a",
              "Ensemble + RFT": "#6250d6", "CVAE 0.03 + RFT": "#e87ba4"}
    markers = {"raw": "o", "blend": "s", "orcaf": "^", "orcas": "D", "blendos": "P", "sfm†": "v", "orca†": "<",
               "sfm": "v", "orca": "<"}
    exe_label = {"raw": "raw (no executor)", "blend": "CV blend", "orcaf": "ORCA filter", "orcas": "soft ORCA filter",
                 "blendos": "CV blend + soft ORCA", "sfm": "SFM / ORCA (marker v / <)"}
    g = cl.groupby("method")
    real = g.get_group("ground_truth")[["contact20", "contact40"]].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, c, title in ((axes[0], "contact20", "contact < 0.2 m"), (axes[1], "contact40", "contact < 0.4 m")):
        ax.axvline(real[c], color="#9a9893", ls="--", lw=1.2, zorder=0)
        ax.text(real[c], 0.01, " real rate", transform=ax.get_xaxis_transform(), va="bottom", fontsize=9, color="#52514e")
        for m, (fam, exe) in FIG.items():
            if m not in g.groups:
                continue
            f = g.get_group(m)
            x, y, dv = f[c].mean() * 100, f["ade8"].mean(), f["div8"].mean()
            ax.errorbar(x, y, xerr=f[c].std() * 100, yerr=f["ade8"].std(), fmt="none", ecolor=colors[fam], lw=1, alpha=0.7)
            filled = exe not in ("sfm", "orca")
            ax.scatter(x, y, s=45 + 260 * dv, marker=markers[exe], facecolor=colors[fam] if filled else "none",
                       edgecolor="white" if filled else colors[fam], linewidth=1.5 if not filled else 0.8, zorder=3)
            if m in ("cv", "sfm", "orca", "sfm_cvgoal", "orca_cvgoal"):
                ax.annotate(label(m), (x, y), xytext=(6, -10 if m == "sfm_cvgoal" else 4), textcoords="offset points", fontsize=8, color="#52514e")
        ax.set_xlabel(f"agents with a non-group {title} within 8 s (%)")
        ax.grid(color="#e7e6e2", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("closed-loop ADE at 8 s (m)")
    fam_h = [Line2D([], [], marker="o", ls="", color=v, label=k, markersize=8) for k, v in colors.items()]
    exe_h = [Line2D([], [], marker=markers[k], ls="", color="#52514e", label=v, markersize=8) for k, v in exe_label.items()]
    size_h = [plt.scatter([], [], s=45 + 260 * v, color="#c3c2b7", label=f"diversity {v:g} m") for v in (0, 0.5, 1.0)]
    fig.legend(handles=fam_h + exe_h + size_h, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Closed-loop accuracy vs contacts (ETH/UCY, mean ± sd over 3 seeds; marker area = rollout diversity at 8 s)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "ade_vs_contacts.png", dpi=170)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="smoke test: fewer seeds")
    args = p.parse_args()
    globals()["SEEDS"] = tuple(args.seeds)
    cl, pr = load(args.out)
    cl.to_csv(args.out / "closed_loop_summary.csv", index=False)
    d = three_seed(pr)
    d.to_csv(args.out / "paired_3seed.csv", index=False)
    (args.out / "tables.md").write_text(tables(cl, d))
    figure(args.out, cl)
    print((args.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
