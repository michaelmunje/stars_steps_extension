"""Table 3 (joint closed-loop fidelity) of the paper runs, Markdown + booktabs LaTeX, from ``paper_bench.py stats``.

    python simplenavsim/scripts/paper_tables.py --out results/paper_runs_2026-11-27
writes <out>/tables/table3_<set>_{main,realism,density,extended,paired}.{md,tex} and table3.md (all of them).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = [("ground_truth", "Real data"), ("cv", "Constant velocity"), ("sfm_cvgoal", "SFM (CV goal)"),
        ("orca_cvgoal", "ORCA (CV goal)"), ("sfm", "SFM (true goal) †"), ("orca", "ORCA (true goal) †"),
        ("socialvae", "SocialVAE (iterative closed loop)"), ("stream_nogoal", "STREAM (goal-free)"),
        ("stream_goal", "STREAM (goal-conditioned) †"),
        # reviewer rows: separate the learned dynamics from the soft ORCA filter
        ("socialvae_orcas", "SocialVAE (iterative) + soft ORCA"), ("stream_goal_nofilter", "STREAM (goal-conditioned) † without soft ORCA")]
ABL = [("stream_goal_norft", "STREAM-goal † without RFT (ablation)")]
SETS = {"ethucy": "(A) zero-shot ETH/UCY", "steps": "(B) held-out STEPS (test split)"}
DENS = ["sparse (2-5)", "medium (6-15)", "dense (16+)"]


def cell(st, row, metric, h, sl="all", scale=1.0, d=3):
    f = st[(st.row == row) & (st.metric == metric) & (st.horizon_s == h) & (st.slice == sl)]
    if f.empty or not np.isfinite(f.value.iloc[0]):
        return "–"
    r = f.iloc[0]
    return f"{r.value * scale:.{d}f} [{r.ci_low * scale:.{d}f}, {r.ci_high * scale:.{d}f}]"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def tex_table(header, rows, caption):
    esc = lambda s: (s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("†", r"$^\dagger$")
                     .replace("–", "--").replace("±", r"$\pm$").replace("−", "$-$").replace("**", ""))
    lines = [f"% {esc(caption)}", r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
             " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def kin_cells(kin, model):
    f = kin[kin.model == model]
    out = []
    for q in ("speed", "acceleration", "turning", "nn_distance"):
        g = f[f.quantity == q].w1
        if g.empty:
            out.append("–")
        elif len(g) > 1:
            out.append(f"{g.mean():.3f} ± {g.std(ddof=1):.3f}")
        else:
            out.append(f"{g.iloc[0]:.3f}")
    return out


def div_cell(div, model):
    f = div[div.model.str.replace(r"_s\d$", "", regex=True) == model]
    if f.empty:
        return "–"
    v = f["div_8s"]
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")


def verdict(f):
    """Mean of the per-seed differences; ** when every seed's CI excludes 0 with the same sign."""
    if f.empty:
        return "–"
    sig = ((f.ci_low > 0).all() or (f.ci_high < 0).all()) and len(f) == 3
    s = f"{f.a_minus_b.mean():+.3f}" if f.metric.iloc[0] in ("ade", "fde") else f"{100 * f.a_minus_b.mean():+.1f}"
    return f"**{s}**" if sig else f"n.s. ({s})"


def build(out: Path, set_name: str):
    m = out / set_name / "metrics"
    def rd(name, cols):
        try:
            return pd.read_csv(m / name)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=cols)
    st = pd.read_csv(m / "stats.csv")
    paired = rd("paired.csv", ["a", "b", "model_seed", "horizon_s", "metric", "slice", "a_minus_b", "ci_low", "ci_high"])
    kin, counts = pd.read_csv(m / "kinematics_8s.csv"), pd.read_csv(m / "counts.csv")
    div = rd("diversity.csv", ["model", "div_8s"])
    kin20 = pd.read_csv(m / "kinematics_20s.csv")
    rows_all = ROWS + [r for r in ABL if r[0] in set(st.row)]
    have = [(k, lab) for k, lab in rows_all if k in set(st.row)]
    title = SETS[set_name]
    c = counts.iloc[0]
    src = f"`results/paper_runs_2026-11-27/{set_name}/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv)"
    tabs = {}
    # main: ADE / FDE
    hdr = ["#", "Method"] + [f"{k} {h:g} s" for h in (4.8, 8.0, 12.0) for k in ("ADE", "FDE")]
    rows = [[str(i + 1) if i < 11 else "abl.", lab] + [cell(st, k, mt, h) for h in (4.8, 8.0, 12.0) for mt in ("ade", "fde")]
            for i, (k, lab) in enumerate(have)]
    tabs["main"] = (f"Table 3{set_name[0].upper()} {title}: single-sample ADE / FDE (m), 95% block-bootstrap CIs; "
                    f"{int(c.windows)} windows, scored agents {int(c['scored_4.8s'])} / {int(c['scored_8s'])} / {int(c['scored_12s'])}", hdr, rows)
    # realism
    hdr = ["#", "Method", "contact < 0.2 m (%)", "contact < 0.4 m (%)", "W1 speed", "W1 accel.", "W1 turning",
           "W1 NN dist.", "goal reached (%)", "freezing (%)", "rollout div. 8 s (m)"]
    rows = []
    for i, (k, lab) in enumerate(have):
        rows.append([str(i + 1) if i < 11 else "abl.", lab, cell(st, k, "contact20", 8.0, scale=100, d=1),
                     cell(st, k, "contact40", 8.0, scale=100, d=1), *(["0 (ref.)"] * 4 if k == "ground_truth" else kin_cells(kin, k)),
                     cell(st, k, "goal_reached", -1.0, scale=100, d=1), cell(st, k, "frozen", -1.0, scale=100, d=1),
                     div_cell(div, k)])
    tabs["realism"] = (f"Table 3{set_name[0].upper()} {title}: contacts within 8 s (excluding observed groups), "
                       "W1 to the real distributions at 8 s (speed m/s, acceleration m/s², turning deg/s, NN distance m; "
                       "STREAM: mean ± sd over 3 training seeds), goal reaching and freezing over the whole window", hdr, rows)
    # density
    hdr = ["#", "Method"] + [f"ADE 8 s {d}" for d in DENS] + [f"contact < 0.4 m {d} (%)" for d in DENS]
    rows = [[str(i + 1) if i < 11 else "abl.", lab] + [cell(st, k, "ade", 8.0, d) for d in DENS] +
            [cell(st, k, "contact40", 8.0, d, 100, 1) for d in DENS] for i, (k, lab) in enumerate(have)]
    nd = ", ".join(f"{d}: {int(c['windows_' + d])}" for d in DENS)
    tabs["density"] = (f"Table 3{set_name[0].upper()} {title}: density slices (agents in the window; windows {nd})", hdr, rows)
    # extended
    hdr = ["#", "Method"] + [f"{k} {h:g} s" for h in (16.0, 20.0) for k in ("ADE", "FDE")] + ["contact < 0.4 m 20 s (%)"]
    rows = [[str(i + 1) if i < 11 else "abl.", lab] + [cell(st, k, mt, h) for h in (16.0, 20.0) for mt in ("ade", "fde")] +
            [cell(st, k, "contact40", 20.0, scale=100, d=1)] for i, (k, lab) in enumerate(have)]
    tabs["extended"] = (f"Table 3{set_name[0].upper()} (appendix) {title}: 16 and 20 s; scored agents "
                        f"{int(c['scored_16s'])} / {int(c['scored_20s'])}", hdr, rows)
    # paired
    hdr = ["STREAM-goal − b", "ADE 4.8", "ADE 8", "ADE 12", "FDE 8", "ADE 8 dense", "c<0.2 m 8 s", "c<0.4 m 8 s",
           "goal reached", "freezing"]
    rows = []
    for b, lab in [r for r in ROWS if r[0] not in ("ground_truth", "stream_goal")] + [r for r in ABL]:
        f = paired[(paired.a == "stream_goal") & (paired.b == b)]
        if f.empty:
            continue
        g = lambda mt, h, sl="all": verdict(f[(f.metric == mt) & (f.horizon_s == h) & (f.slice == sl)])
        rows.append([lab, g("ade", 4.8), g("ade", 8.0), g("ade", 12.0), g("fde", 8.0), g("ade", 8.0, "dense (16+)"),
                     g("contact20", 8.0), g("contact40", 8.0), g("goal_reached", -1.0), g("frozen", -1.0)])
    tabs["paired"] = (f"Table 3{set_name[0].upper()} {title}: paired differences STREAM-goal − baseline (ADE/FDE in m, "
                      "rates in points), mean of the 3 per-training-seed differences; bold = the paired 95% block-bootstrap "
                      "CI excludes 0 with the same sign in all 3 seeds", hdr, rows)
    # goal-free paired (vs CV and CV-goal baselines)
    rows = []
    for b in ("cv", "sfm_cvgoal", "orca_cvgoal", "socialvae"):
        f = paired[(paired.a == "stream_nogoal") & (paired.b == b)]
        if f.empty:
            continue
        g = lambda mt, h, sl="all": verdict(f[(f.metric == mt) & (f.horizon_s == h) & (f.slice == sl)])
        rows.append([dict(ROWS)[b], g("ade", 4.8), g("ade", 8.0), g("ade", 12.0), g("fde", 8.0), g("ade", 8.0, "dense (16+)"),
                     g("contact20", 8.0), g("contact40", 8.0), g("goal_reached", -1.0), g("frozen", -1.0)])
    tabs["paired_nogoal"] = (f"Table 3{set_name[0].upper()} {title}: paired differences STREAM goal-free − baseline (as above)",
                             ["STREAM goal-free − b"] + hdr[1:], rows)
    tdir = out / "tables"
    tdir.mkdir(exist_ok=True)
    text = []
    for name, (cap, h, r) in tabs.items():
        md = f"**{cap}.** Source: {src}.\n\n" + md_table(h, r) + "\n"
        (tdir / f"table3_{set_name}_{name}.md").write_text(md)
        (tdir / f"table3_{set_name}_{name}.tex").write_text(tex_table(h, r, cap))
        text.append(md)
    return "\n".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    parts = [build(args.out, s) for s in SETS if (args.out / s / "metrics" / "stats.csv").exists()]
    (args.out / "tables" / "table3.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
