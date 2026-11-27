#!/usr/bin/env python3
"""Build the RSS preliminary-results tables from EXISTING result files only.

Every value is copied from a source file (a markdown table cell copied verbatim, or a CSV cell
formatted to fixed decimals). No metric is re-derived: no averaging, no differencing.
Every value used is logged with its source path and line number in ../provenance.csv.

Run:  python3 scripts/build_tables.py      (from results/paper_prelim_2026-11-27)
"""
import csv
import os
import re
import sys

R = "/scratch/09865/mmunje"
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(OUT, "tables")

SRC = {
    # closed loop, 3 seeds (main P1 source)
    "FINAL_T": f"{R}/stars-final/results/stars_final_2026-11-24/tables.md",
    "FINAL_R": f"{R}/stars-final/results/stars_final_2026-11-24/README.md",
    # closed loop, goal-conditioned STARS (same realism simulator)
    "IMPR_AGG": f"{R}/stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv",
    "IMPR_REP": f"{R}/stars-improve/results/ethucy_2026-11-16_improved/report.md",
    "NOETH_R": f"{R}/stars-forecasting/results/ethucy_2026-11-05_noethucy/README.md",
    # open-loop benchmark vs official baselines + its secondary 20 s closed loop
    "BENCH_CL": f"{R}/stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/closed_loop_metrics.csv",
    "BENCH_M": f"{R}/stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/metrics.csv",
    "BENCH_R": f"{R}/stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/report.md",
    # ETH/UCY protocol A/B
    "PROT_P": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/primary.csv",
    "PROT_CI": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci.csv",
    "PROT_CIP": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci_paired.csv",
    "PROT_TS": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage_paired.csv",
    "PROT_TSMD": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage.md",
    "PROT_R": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/README.md",
    # design-space studies
    "ABL_R": f"{R}/stars-ablation/results/stars_ablation_2026-11-18/README.md",
    "DIV_R": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/README.md",
    "DIV_P": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/paired.csv",
    "HYB_R": f"{R}/stars-hybrid/results/stars_hybrid_2026-11-23/README.md",
    "RFT_R": f"{R}/stars-rollout-ft/results/stars_rollout_ft_2026-11-18/README.md",
    "IMP15_R": f"{R}/stars-improve/results/stars_improve_2026-11-15/README.md",
}

PROV = []  # (table, row, column, value, source_key, line)


def rel(key):
    return SRC[key].replace(R + "/", "")


def log(table, row, col, val, key, line):
    PROV.append((table, row, col, val, rel(key), line))


_cache = {}


def lines_of(key):
    if key not in _cache:
        with open(SRC[key]) as f:
            _cache[key] = f.read().split("\n")
    return _cache[key]


def md_row(key, first_cells, start=1):
    """Find a markdown table row whose leading cells equal first_cells; return (line, cells)."""
    if isinstance(first_cells, str):
        first_cells = [first_cells]
    for i, l in enumerate(lines_of(key), start=1):
        if i < start or not l.startswith("|"):
            continue
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if cells[: len(first_cells)] == first_cells:
            return i, cells
    raise KeyError(f"{key}: row {first_cells!r} not found")


def find_line(key, substr, start=1):
    for i, l in enumerate(lines_of(key), start=1):
        if i >= start and substr in l:
            return i
    raise KeyError(f"{key}: {substr!r} not found")


def csv_rows(key, skip=0):
    with open(SRC[key]) as f:
        rows = list(csv.reader(f))
    return rows


def csv_find(key, match, header_line=1):
    """Return (line, dict) of the first CSV row whose fields match all of `match`."""
    rows = csv_rows(key)
    hdr = rows[header_line - 1]
    for i, r in enumerate(rows[header_line:], start=header_line + 1):
        d = dict(zip(hdr, r))
        if all(d.get(k) == v for k, v in match.items()):
            return i, d
    raise KeyError(f"{key}: {match} not found")


def f3(x, nd=3):
    return "–" if x in ("", None) else f"{float(x):.{nd}f}"


def pct(x, nd=1):
    return "–" if x in ("", None) else f"{100 * float(x):.{nd}f}"


def verdict_cell(cell):
    """Paired-difference cell -> symbol: n.s. -> '=', otherwise sign of the value."""
    if "n.s." in cell:
        return "="
    m = re.search(r"([+\-−])\s*\d", cell)
    if not m:
        return "?"
    return "−" if m.group(1) in "-−" else "+"


# ----------------------------------------------------------------------------- output helpers

def tex_escape(s):
    s = str(s)
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    s = s.replace("±", r"$\pm$").replace("†", r"$^\dagger$").replace("−", "$-$")
    s = s.replace("≈", r"$\approx$").replace("→", r"$\to$").replace("×", r"$\times$")
    s = s.replace("<", r"$<$").replace(">", r"$>$").replace("Δ", r"$\Delta$")
    s = s.replace("‡", r"$^\ddagger$").replace("§", r"\S{}").replace("≫", r"$\gg$").replace("–", "--")
    s = s.replace("->", r"$\to$").replace("~", r"$\sim$")
    if s.startswith("["):  # a cell starting with '[' right after '\\' would be read as \\[len]
        s = "{" + s + "}"
    return s


def write_md(name, title, header, rows, notes):
    p = os.path.join(TAB, name + ".md")
    with open(p, "w") as f:
        f.write(f"# {title}\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "|".join("---" for _ in header) + "|\n")
        for r in rows:
            if r and r[0] == "__group__":
                f.write("| **" + r[1] + "** |" + " |" * (len(header) - 1) + "\n")
            else:
                f.write("| " + " | ".join(str(c) for c in r) + " |\n")
        f.write("\n" + notes.strip() + "\n")
    return p


def write_tex(name, caption, label, header, rows, colspec, star=True, size=r"\footnotesize",
              tabcolsep="3pt", notes=""):
    env = "table*" if star else "table"
    p = os.path.join(TAB, name + ".tex")
    n = len(header)
    with open(p, "w") as f:
        f.write(f"% generated by scripts/build_tables.py -- do not edit by hand; sources in ../provenance.csv\n")
        f.write(f"\\begin{{{env}}}[t]\n\\centering\n{size}\n\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n")
        f.write(f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n")
        f.write(" & ".join(tex_escape(h) for h in header) + r" \\" + "\n\\midrule\n")
        first = True
        for r in rows:
            if r and r[0] == "__group__":
                if not first:
                    f.write("\\midrule\n")
                f.write(f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{tex_escape(r[1])}}}}} \\\\\n")
            else:
                f.write(" & ".join(tex_escape(c) for c in r) + r" \\" + "\n")
            first = False
        f.write("\\bottomrule\n\\end{tabular}\n")
        if notes:
            f.write(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\scriptsize {tex_escape(notes)}}}\n")
        f.write(f"\\end{{{env}}}\n")
    return p


# ============================================================================ Table 1 (P1)

def table1():
    T = "T1"
    hdr_md = ["Method", "n", "ADE 4.8 s", "ADE 8 s", "ADE 12 s", "contact <0.2 m (%)",
              "contact <0.4 m (%)", "W1 speed", "W1 NN dist", "rollout div. (m)", "vs CV 4.8/8/12 s", "source"]
    rows_md, rows_tex = [], []
    # (group, display, FINAL_T label, paired label for vs-CV or None)
    spec = [
        ("Reference", [
            ("Real (recorded)", "Real (recorded)", None),
            ("Constant velocity (CV)", "Constant velocity", None),
        ]),
        ("Physics crowd models (calibrated)", [
            ("SFM †", "SFM †", None),
            ("ORCA †", "ORCA †", None),
            ("SFM, CV goal", "SFM, CV goal", None),
            ("ORCA, CV goal", "ORCA, CV goal", ("HYB_R", ["ORCA, CV goal", "Constant velocity"])),
        ]),
        ("STARS, no closed-loop fine-tuning", [
            ("STARS A (zero-shot, no ETH/UCY)", "STARS A", None),
            ("STARS B (LOSO fine-tuned)", "STARS B", None),
        ]),
        ("STARS + RFT (final recipe)", [
            ("A + RFT", "STARS A+RFT", ("FINAL_T", ["STARS A+RFT", "Constant velocity"])),
            ("A + RFT + soft ORCA", "A+RFT + soft ORCA filter", ("FINAL_T", ["A+RFT + soft ORCA filter", "Constant velocity"])),
            ("A + RFT + CV blend", "A+RFT + CV blend", ("FINAL_T", ["A+RFT + CV blend", "Constant velocity"])),
            ("A + RFT + CV blend + soft ORCA", "A+RFT + CV blend + soft ORCA", ("FINAL_T", ["A+RFT + CV blend + soft ORCA", "Constant velocity"])),
            ("B + RFT", "STARS B+RFT", ("FINAL_T", ["STARS B+RFT", "Constant velocity"])),
            ("B + RFT + soft ORCA", "B+RFT + soft ORCA filter", ("FINAL_T", ["B+RFT + soft ORCA filter", "Constant velocity"])),
            ("B + RFT + CV blend", "B+RFT + CV blend", ("FINAL_T", ["B+RFT + CV blend", "Constant velocity"])),
            ("B + RFT + CV blend + soft ORCA", "B+RFT + CV blend + soft ORCA", ("FINAL_T", ["B+RFT + CV blend + soft ORCA", "Constant velocity"])),
            ("Ensemble M=5 (LOSO) + RFT", "STARS Ensemble", ("FINAL_T", ["STARS Ensemble", "Constant velocity"])),
            ("Ensemble M=5 + RFT + soft ORCA", "Ensemble + soft ORCA filter", ("FINAL_T", ["Ensemble + soft ORCA filter", "Constant velocity"])),
        ]),
    ]
    for group, items in spec:
        rows_md.append(["__group__", group])
        rows_tex.append(["__group__", group])
        for disp, lab, pair in items:
            ln, c = md_row("FINAL_T", lab)
            # cells: Method n ade4.8 ade8 ade12 c20 c40 speed w1speed w1acc w1turn w1nn div
            n, a48, a8, a12, c20, c40 = c[1], c[2], c[3], c[4], c[5], c[6]
            w1s, w1nn, div = c[8], c[11], c[12]
            if lab == "Real (recorded)":
                a48 = a8 = a12 = w1s = w1nn = div = "–"
                c20, c40 = c20.split("±")[0], c40.split("±")[0]
                n = "–"
            # physics/CV are deterministic: identical in every seed -> drop the ±0
            if lab in ("Constant velocity", "SFM †", "ORCA †", "SFM, CV goal", "ORCA, CV goal"):
                a48, a8, a12, c20, c40, w1s, w1nn, div = [x.split("±")[0] for x in (a48, a8, a12, c20, c40, w1s, w1nn, div)]
                n = "det."
            # W1 / div: keep mean only in TeX for width; md keeps the ±
            vs = "–"
            src = f"FINAL_T:{ln}"
            if pair:
                pk, pl = pair
                pln, pc = md_row(pk, pl)
                vs = "/".join(verdict_cell(x) for x in pc[2:5])
                src += f"; {pk}:{pln}"
                log(T, disp, "vs CV", vs, pk, pln)
            for col, v in zip(hdr_md[1:10], [n, a48, a8, a12, c20, c40, w1s, w1nn, div]):
                log(T, disp, col, v, "FINAL_T", ln)
            rows_md.append([disp, n, a48, a8, a12, c20, c40, w1s, w1nn, div, vs, src])
            strip = lambda x: x.split("±")[0]
            rows_tex.append([disp, n, a48, a8, a12, c20, c40, strip(w1s), strip(w1nn), strip(div), vs])
        if group == "Physics crowd models (calibrated)":
            # goal-conditioned STARS (oracle goal), same simulator (improved run, n = 1 model)
            disp = "STARS goal-cond. † (5 datasets incl. ATC, n=1)"
            vals, glns = [], []
            for h in ("4.8", "8.0", "12.0"):
                ln, d = csv_find("IMPR_AGG", {"method": "stars_noethucy_goal", "horizon_s": h, "level": "micro", "metric": "ade"})
                vals.append(f3(d["value"]))
                glns.append(ln)
                log(T, disp, f"ADE {h}", f3(d["value"]), "IMPR_AGG", ln)
            ln20, d20 = csv_find("IMPR_AGG", {"method": "stars_noethucy_goal", "horizon_s": "8.0", "level": "micro", "metric": "contact20"})
            ln40, d40 = csv_find("IMPR_AGG", {"method": "stars_noethucy_goal", "horizon_s": "8.0", "level": "micro", "metric": "contact40"})
            log(T, disp, "contact <0.2", pct(d20["value"]), "IMPR_AGG", ln20)
            log(T, disp, "contact <0.4", pct(d40["value"]), "IMPR_AGG", ln40)
            lnr, cr = md_row("IMPR_REP", "STARS goal-conditioned (no ETH/UCY, zero-shot) †")
            w1s, w1nn = cr[6], cr[9]
            log(T, disp, "W1 speed", w1s, "IMPR_REP", lnr)
            log(T, disp, "W1 NN", w1nn, "IMPR_REP", lnr)
            lncv = find_line("NOETH_R", "**Against `cv`:** lower at 8 and 12 s.")
            log(T, disp, "vs CV", "=/−/−", "NOETH_R", lncv)
            src = f"IMPR_AGG:{','.join(map(str, glns + [ln20, ln40]))}; IMPR_REP:{lnr}; NOETH_R:{lncv}"
            row = [disp, "1", *vals, pct(d20["value"]), pct(d40["value"]), w1s, w1nn, "n/a", "=/−/−‡", src]
            rows_md.append(row)
            rows_tex.append(row[:-1])
    notes = """
**Setting.** ETH/UCY realism simulator: 549 windows over the 5 scenes, every pedestrian of a cohort simulated jointly
(closed loop, STARS re-forecasts every 0.4 s and executes the first step), micro-averaged ADE over scored agents,
contacts and W1 at 8 s, rollout diversity = mean pairwise distance between the 5 rollouts at 8 s. n = model
(pretraining) seeds, 5 rollout seeds each; values are mean ± sd over seeds as printed in the source. "det." =
deterministic baseline (identical in every seed).

**Rows.** A = STARS pretrained on STEPS, PTDPES, Madras, Grand Central only (zero-shot on every ETH/UCY scene).
B = A fine-tuned leave-one-scene-out (each window uses the checkpoint that never saw its scene). RFT = closed-loop
rollout fine-tuning. CV blend = 0.75·STARS step + 0.25·CV step. Soft ORCA = ORCA radius 0.15 m applied only when
two proposed steps come within 0.4 m. Executor parameters (blend weight, soft-ORCA radius/gap) and the SFM/ORCA
physics parameters were tuned on the ETH/UCY *calibration* recordings (crowds_zara03, arxiepiskopi1, uni_examples),
never on a test scene. Ensemble rows come from the diversity pipeline (two-stage SSL encoder, 20-epoch stage A,
LOSO, per-member RFT). No row in this table is trained on its test scene (no leakage).

**†** reads the oracle goal (the track's last recorded position): privileged. The goal-conditioned STARS† row is
a different, older model (5 training datasets *including ATC*, older pooled recipe, n = 1 model × 5 rollouts) from
`ethucy_2026-11-16_improved`; same simulator and windows (its CV / ORCA† / SFM† rows are identical), but not part of
the 3-seed study. Its 12 s ADE is 1.2815 in `aggregate.csv` (printed 1.281 here; 1.282 in the paper draft and in
`ethucy_2026-11-05_noethucy/README.md`).

**vs CV** = paired 95% block-bootstrap CI of the ADE difference at 4.8/8/12 s: "−" lower than CV and "+" higher,
with the CI excluding 0 **in each of the 3 seeds** (source: `stars_final_2026-11-24/tables.md` paired section);
"=" no significant difference; "–" not computed in the sources. ‡ n = 1 model: CI over windows only, no seed check.
Contacts exclude pairs that walk as a group in the observation.
"""
    write_md("table1_closed_loop_ethucy", "Table 1 (P1). Joint closed-loop crowd simulation on ETH/UCY", hdr_md, rows_md, notes)
    hdr_tex = ["Method", "n", "ADE 4.8s", "ADE 8s", "ADE 12s", "C<0.2 (%)", "C<0.4 (%)", "W1 v", "W1 NN", "Div.", "vs CV"]
    cap = (r"Joint closed-loop simulation of all pedestrians on ETH/UCY (549 windows, 5 rollouts per seed). "
           r"ADE in m; contacts (C, share of agents within 0.2/0.4\,m of another, groups excluded) and W1 to the "
           r"recorded speed (v) and nearest-neighbour (NN) distance distributions at 8\,s; Div.\ = rollout diversity (m). "
           r"Mean $\pm$ sd over n model seeds. vs CV: paired 95\% CI of the ADE difference excludes 0 in every seed "
           r"($-$ better, $+$ worse, $=$ n.s.) at 4.8/8/12\,s. $^\dagger$ oracle goal (privileged).")
    write_tex("table1_closed_loop_ethucy", cap, "tab:closedloop", hdr_tex, rows_tex,
              "l c c c c c c c c c c", notes=("A: zero-shot (no ETH/UCY data); B: leave-one-scene-out; RFT: closed-loop "
              "rollout fine-tuning; soft ORCA: correction only when proposed steps come within 0.4 m. "
              "Goal-cond. row: older model trained with ATC, n=1 (‡ CI over windows only). Real: 1.2% / 15.6% contacts."))


# ============================================================================ Table 1b

def table1b():
    T = "T1b"
    spec = [
        ("Ground truth", "ground_truth"),
        ("Constant velocity", "cv"),
        ("SocialVAE (official ckpt) @1.6 s", "socialvae_official@4"),
        ("Trajectron++ (official, observed-only) @1.6 s", "trajectron_official@4"),
        ("AgentFormer (official ckpt) @1.6 s", "agentformer_official@4"),
        ("MoFlow (official ckpt) @1.6 s", "moflow_official@4"),
        ("Social-GAN (official ckpt) @1.6 s", "sgan_official@4"),
        ("STARS no-ETH/UCY (5 ds incl. ATC) @1.6 s", "stars_noethucy@4"),
        ("STARS no-ETH/UCY, native 0.4 s loop", "stars_noethucy_native"),
        ("STARS LOO (open-loop FT only) @1.6 s", "stars_loo@4"),
        ("STARS LOO, native 0.4 s loop", "stars_loo_native"),
        ("STARS no-ETH/UCY + goal †, native", "stars_noethucy_goal_native"),
    ]
    hdr = ["Method", "ADE 4.8 s", "ADE 8 s", "ADE 12 s", "ADE 20 s", "agents in collision <0.4 m @8 s", "mean speed @8 s (m/s)", "source lines"]
    rows = []
    for disp, m in spec:
        vals, lns = [], []
        for h in ("4.8", "8.0", "12.0", "20.0"):
            ln, d = csv_find("BENCH_CL", {"method": m, "horizon_s": h})
            vals.append("–" if m == "ground_truth" else f"{float(d['ade']):.2f}")
            lns.append(ln)
            log(T, disp, f"ADE {h}", vals[-1], "BENCH_CL", ln)
        ln8, d8 = csv_find("BENCH_CL", {"method": m, "horizon_s": "8.0"})
        col, spd = f"{float(d8['collision_agent']):.3f}", f"{float(d8['speed']):.3f}"
        log(T, disp, "coll<0.4@8", col, "BENCH_CL", ln8)
        log(T, disp, "speed@8", spd, "BENCH_CL", ln8)
        rows.append([disp, *vals, col, spd, f"BENCH_CL:{lns[0]}-{lns[-1]}"])
    notes = """
**Different harness from Table 1** (`forecast_bench/closed_loop.py`, `forecasting_2026-11-19_ethucy_protocol`): windows every
10 s, 2 rollout seeds × 1 sample, n = 1 checkpoint per method, no CIs; "@1.6 s" = receding horizon (predict 12 steps,
execute 4 = 1.6 s, repeat), "native" = STARS' own 0.4 s loop. Its CV row (0.50/0.94/1.47) differs from Table 1's
(0.497/0.907/1.428), so values are **not comparable across the two tables**; compare within a column only (the scored
population changes with horizon). The STARS rows here are the *older* models (`cvae_noethucy_*`, 5 training datasets
including ATC; `stars_loo` = that model fine-tuned 30 epochs per fold with the open-loop loss only), not A/B/RFT.
The report text of this run says MoFlow's closed loop was "still running (pending row)", but the CSV contains
MoFlow rows (stale sentence). Collision = agent within 0.4 m of another scored agent (groups *not* excluded; a
different definition from Table 1's contacts). All official baselines are leak-free LOSO checkpoints.
Point estimates only: no paired CI, no seed check -> no significance claims from this table.
"""
    write_md("table1b_learned_baselines_rollout", "Table 1b (P1, secondary). Learned forecasters rolled out in closed loop to 20 s (separate harness, n = 1)", hdr, rows, notes)
    cap = (r"Learned forecasters rolled out jointly in closed loop to 20\,s on ETH/UCY (secondary harness: "
           r"2 rollout seeds, one checkpoint each, point estimates; not comparable with Table~\ref{tab:closedloop}). "
           r"@1.6\,s: receding horizon, re-forecast every 1.6\,s. Collision: share of agents within 0.4\,m of another at 8\,s.")
    write_tex("table1b_learned_baselines_rollout", cap, "tab:closedloop_learned", hdr[:-1], [r[:-1] for r in rows],
              "l c c c c c c", star=False, size=r"\scriptsize", tabcolsep="2pt")


# ============================================================================ Table 3 (vs published)

def primary_get(row, metric):
    rows = csv_rows("PROT_P")
    hdr = rows[0]
    idx = [j for j, h in enumerate(hdr) if h == metric]
    for i, r in enumerate(rows[3:], start=4):
        if r[0] == row:
            m, s = r[idx[0]], r[idx[1]]
            return i, m, s, r[-1]
    raise KeyError(row)


def ms(m, s, nd=3, scale=1.0):
    if m == "":
        return "–"
    v = f"{float(m) * scale:.{nd}f}"
    if s not in ("", None):
        v += f"±{float(s) * scale:.{nd}f}"
    return v


def table3():
    T = "T3"
    spec = [
        ("Constant velocity", "cv", "–", "–"),
        ("Social-GAN (official ckpt)", "sgan_official", "sgan_official", "LOSO (official)"),
        ("Trajectron++ (official ckpt, observed-only inputs)", "trajectron_official", "trajectron_official", "LOSO (official)"),
        ("AgentFormer (official ckpt)", "agentformer_official", "agentformer_official", "LOSO (official)"),
        ("MoFlow (official ckpt)", "moflow_official", "moflow_official", "LOSO (official)"),
        ("SocialVAE (official ckpt)", "socialvae_official", "socialvae_official", "LOSO (official)"),
        ("STARS LOSO from scratch", "ep_scratch", "ep_scratch", "LOSO only"),
        ("STARS A, zero-shot", "ep_zs", "ep_zs", "4 non-ETH/UCY datasets"),
        ("STARS B, A + LOSO fine-tune", "ep_loso", "ep_loso", "4 datasets + LOSO"),
        ("STARS B', two-stage (SSL enc.) + LOSO", "ep_loso_ts", "ep_loso_ts", "4 datasets + LOSO"),
        ("STARS A + RFT", "ep_zs_rft", "ep_zs_rft", "4 datasets"),
        ("STARS B + RFT", "ep_loso_rft", "ep_loso_rft", "4 datasets + LOSO"),
    ]
    hdr = ["Method", "training data (held-out scene never seen)", "n", "single-sample ADE/FDE 4.8 s", "most-likely ADE/FDE 4.8 s",
           "KDE NLL 4.8 s", "collisions <0.2 m (%)", "minADE20/minFDE20", "source"]
    rows = []
    for disp, prow, cirow, data in spec:
        l1, a, sa, n = primary_get(prow, "ade@4.8")
        _, fd, sf, _ = primary_get(prow, "fde@4.8")
        _, ma, sma, _ = primary_get(prow, "mode_ade@4.8")
        _, mf, smf, _ = primary_get(prow, "mode_fde@4.8")
        _, nll, snll, _ = primary_get(prow, "nll@4.8")
        _, col, scol, _ = primary_get(prow, "col20@4.8")
        ss = f"{ms(a, sa)} / {ms(fd, sf)}"
        ml = "–" if ma == "" else f"{ms(ma, sma)} / {ms(mf, smf)}"
        if prow == "cv":
            ml = f"{ms(ma, '')} / {ms(mf, '')}"
        nl = ms(nll, snll, 2)
        cl = ms(col, scol, 1, 100.0)
        lci, dci = csv_find("PROT_CI", {"method": cirow if cirow != "–" else "cv"})
        mn = f"{float(dci['min_ade']):.3f} / {float(dci['min_fde']):.3f}"
        for col_, v in [("ss", ss), ("ml", ml), ("nll", nl), ("col", cl)]:
            log(T, disp, col_, v, "PROT_P", l1)
        log(T, disp, "minADE/FDE", mn, "PROT_CI", lci)
        rows.append([disp, data, n, ss, ml, nl, cl, mn, f"PROT_P:{l1}; PROT_CI:{lci}"])
    # privileged + leaked rows (2-decimal values, benchmark report table)
    ln, c = md_row("BENCH_R", "STARS pooled w/o ETH/UCY + oracle goal †")
    log(T, "goal†", "row", "|".join(c), "BENCH_R", ln)
    rows.append(["STARS goal-cond. † (oracle goal)", "5 non-ETH/UCY datasets incl. ATC", "1", c[3], "–", "–", "–", c[1], f"BENCH_R:{ln}"])
    ln2, d2 = csv_find("PROT_CI", {"method": "stars_improved"})
    log(T, "[LEAK] stars_improved", "min/mean", d2["min_ade"], "PROT_CI", ln2)
    rows.append(["[LEAK] STARS improved (7 datasets)", "**includes hotel, univ, zara1**", "1",
                 f"{float(d2['mean_ade']):.3f} / {float(d2['mean_fde']):.3f}", "–", "–", "–",
                 f"{float(d2['min_ade']):.3f} / {float(d2['min_fde']):.3f}", f"PROT_CI:{ln2}"])
    lg, cg = md_row("PROT_R", ["Ground truth", "", "", "", "0.5%", ""]) if False else (None, None)
    notes = """
**Setting.** Standard ETH/UCY leave-one-scene-out (Social-GAN / SocialVAE `test` files; 364 / 1197 / 24334 / 2356 / 5910
scored agents), 8 observed / 12 predicted steps at 0.4 s, K = 20, 5-fold mean; mean ± sd over n training seeds
(A, B: seeds 42, 1, 2, 3; B': 1-3; scratch: 0-2). Official baselines are one released checkpoint per fold (n = 1).
Single-sample ADE/FDE = error of one random sample averaged over the 20 draws (primary); most-likely = CVAE prior mean.
KDE NLL: Gaussian KDE (Scott), clip −20, jitter 1e-8 (`ethucy_protocol` setting). Collisions: share of
(agent, sample) pairs within 0.2 m of another scored agent's same-sample prediction (ground truth 0.5%).
**minADE20/minFDE20 (best of 20 per agent) is the published-methods metric only.** Trajectron++ uses observed-only
inputs: its published numbers rely on future-leaking features (see `forecasting_2026-11-19_ethucy_protocol/report.md`).
† oracle goal (privileged); values from the benchmark report (2 decimals; single-sample = mean over the 20 samples).
[LEAK] trained on hotel/univ/zara1 (and students003 for selection): not a valid held-out result, shown only to mark it.
RFT rows are seed 1 only (open loop of RFT seeds 2-3 was never run).

**Paired CIs (B vs others, 4.8 s, `two_stage_paired.csv`, seeds 1-3 pooled):** B − SocialVAE single-sample ADE −0.079
[−0.107, −0.048]; B − CV +0.043 [+0.026, +0.064] (CV is better); B − scratch −0.072 [−0.094, −0.043]. Best-of-20
(`ci_paired.csv`): B − SocialVAE −0.009 [−0.021, +0.009], − AgentFormer +0.008 [−0.015, +0.041], − MoFlow +0.024
[−0.002, +0.059] (all n.s.).
"""
    write_md("table3_open_loop_vs_published", "Table 3. Open-loop ETH/UCY LOSO forecasting vs published methods", hdr, rows, notes)
    hdr_t = ["Method", "n", "ADE/FDE (1 sample)", "ML ADE/FDE", "NLL", "Col. (%)", "minADE/FDE$_{20}$"]
    rows_t = [[r[0], r[2], r[3], r[4], r[5], r[6], r[7]] for r in rows]
    cap = (r"Open-loop forecasting on ETH/UCY (leave-one-scene-out, 4.8\,s horizon, 5-fold mean, mean $\pm$ sd over n seeds). "
           r"Primary metric: single-sample ADE/FDE (one random sample, averaged over 20 draws); ML = most likely (prior mean); "
           r"NLL = KDE NLL; Col.\ = predicted pairs within 0.2\,m (ground truth 0.5\%). Best-of-20 minADE/FDE shown only for "
           r"comparison with published methods. A: zero-shot (no ETH/UCY); B: A + LOSO fine-tuning. $^\dagger$ oracle goal. "
           r"[LEAK]: trained on test scenes.")
    p = write_tex("table3_open_loop_vs_published", cap, "tab:openloop", hdr_t, rows_t, "l c c c c c c")
    # the header contains a math subscript; undo escaping of $ in that one cell
    s = open(p).read().replace(r"minADE/FDE\$\_\{20\}\$", r"minADE/FDE$_{20}$").replace(r"minADE/FDE$\_{20}$", r"minADE/FDE$_{20}$")
    open(p, "w").write(s)


# ============================================================================ Table 4 (indoor, open loop, in-domain)

def table4():
    T = "T4"
    spec = [
        ("Ground truth (contacts only)", "ground_truth"),
        ("Constant velocity", "cv"),
        ("SocialVAE (STEPS-trained)", "socialvae_steps"),
        ("MoFlow (STEPS-trained)", "moflow_steps"),
        ("STARS STEPS-only", "stars_steps"),
        ("STARS pooled w/o ETH/UCY (5 ds incl. ATC)", "stars_noethucy"),
        ("  same, most-likely (prior mean)", "stars_noethucy_mode"),
        ("STARS pooled w/o ETH/UCY + goal †", "stars_noethucy_goal"),
    ]
    sets = [("STEPS", "pooled_steps"), ("PTDPES", "pooled_ptdpes"), ("Grand Central", "pooled_grand_central")]
    hdr = ["Method"] + [f"{s} ss ADE/FDE" for s, _ in sets] + ["STEPS pred. pairs <0.2 / <0.4 m (%)", "source lines"]
    rows = []
    for disp, m in spec:
        cells, lns = [], []
        for sname, sk in sets:
            ln, d = csv_find("BENCH_M", {"set": sk, "method": m})
            lns.append(ln)
            v = "–" if m == "ground_truth" else f"{float(d['mean_ade']):.3f} / {float(d['mean_fde']):.3f}"
            cells.append(v)
            log(T, disp, sname, v, "BENCH_M", ln)
        ln, d = csv_find("BENCH_M", {"set": "pooled_steps", "method": m})
        c = f"{pct(d['col20_agent'])} / {pct(d['col40_agent'])}"
        log(T, disp, "STEPS col", c, "BENCH_M", ln)
        rows.append([disp, *cells, c, "BENCH_M:" + ",".join(map(str, lns))])
    notes = """
**Open loop, in-domain test splits** of the training datasets (`forecasting_2026-11-19_ethucy_protocol/metrics.csv`,
`pooled_*` sets; scored agents / windows: STEPS 22989 / 1500, PTDPES 13866 / 500, Grand Central 21195 / 300), 8 obs /
12 pred at 0.4 s, n = 1 checkpoint each, no CIs. ss = single-sample ADE/FDE (mean over the 20 samples).
These are **not** held-out-environment results: every STARS row here was trained on the train split of the same
dataset (STEPS-trained baselines are in-domain on STEPS, zero-shot on PTDPES / Grand Central). The STARS rows are the
older pooled models (5 datasets including ATC) - the current A/B/RFT models were never evaluated on these sets.
Madras is train-only (4 test windows) and ATC is dropped, so neither is shown. Pairs = share of (agent, sample)
within 0.2 / 0.4 m of another prediction, groups not excluded. † oracle goal.
**There is no closed-loop simulation on STEPS (or any indoor dataset) in the sources; P1-indoor is a gap.**
"""
    write_md("table4_indoor_open_loop", "Table 4 (P1-indoor stand-in). Open-loop in-domain accuracy on our indoor/other datasets", hdr, rows, notes)
    cap = (r"Open-loop single-sample ADE/FDE (m, 4.8\,s) on the in-domain test splits of STEPS, PTDPES and Grand Central "
           r"(one checkpoint each; not held out; no closed-loop result exists for these datasets). $^\dagger$ oracle goal.")
    write_tex("table4_indoor_open_loop", cap, "tab:indoor", hdr[:-1], [r[:-1] for r in rows], "l c c c c", star=True, size=r"\scriptsize")


# ============================================================================ Table 2 (P2 design space)

# Each entry: (main, decision, comparison a − b, setting, n, metric, value, ci, seeds, verdict, source key, locator)
# 'value', 'ci', 'seeds' are copied verbatim from the cited line (the script asserts they occur on that line,
# after normalising unicode minus to '-').
D = [
    # --- encoder
    (1, "Encoder: fine-tuned vs frozen", "L5 fine-tuned − L4 frozen (GRU head, ETH/UCY-only decoder)", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "0.518 ± 0.002 vs 0.568 ± 0.005", "no paired CI", "seed-std separation", "better (seed-std criterion only)",
     "ABL_R", "| L5 + fine-tuned encoder | 3 | 0.518 ± 0.002"),
    (0, "Encoder: fine-tuned vs frozen", "A' frozen SSL encoder − A", "open loop, zero-shot", "1",
     "ss ADE 4.8 s", "+0.050", "[+0.043, +0.056]", "1 seed", "worse (n=1)", "PROT_TSMD", "+0.050 [+0.043, +0.056]"),
    # --- SSL
    (1, "SSL pretraining (two-stage) vs end-to-end", "A' (SSL init) − A", "open loop, zero-shot", "3",
     "ss ADE 4.8 s", "-0.009", "[-0.014, -0.004]", "-0.011, -0.021, +0.004", "n.s. (seeds disagree)", "PROT_TSMD",
     "4.8 s:** single-sample ADE is -0.009 [-0.014, -0.004]"),
    (0, "SSL pretraining (two-stage) vs end-to-end", "A' − A", "open loop, zero-shot", "3",
     "ss ADE 1.2 s", "-0.004 m", "[-0.005, -0.003]", "-0.005, -0.005, -0.002", "better (small, 1.2 s only)", "PROT_TSMD",
     "Single-sample ADE@1.2 s is"),
    (0, "SSL pretraining (two-stage) vs end-to-end", "A' − A", "open loop, zero-shot", "3",
     "KDE NLL 4.8 s", "-0.67 nats", "[-0.88, -0.46]", "3/3 seeds lower", "better (still ≫ baselines)", "PROT_TSMD",
     "(4.8 s: -0.67 nats [-0.88, -0.46]"),
    (1, "SSL pretraining (two-stage) vs end-to-end", "B' − B (after LOSO)", "open loop, LOSO", "3",
     "most-likely ADE 4.8 s", "+0.007", "[+0.000, +0.014]", "3/3 seeds worse", "n.s. on ss ADE; slightly worse ML", "PROT_TSMD",
     "(4.8 s: +0.007 [+0.000, +0.014]; 3/3 seeds worse"),
    (0, "SSL pretraining vs scratch (ETH/UCY-only decoder)", "L5 − L5 from scratch", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "0.518 ± 0.002 vs 0.515 ± 0.013", "no paired CI", "–", "n.s. (seed-std)", "ABL_R",
     "| L5 control: same model from scratch (no pretraining) | 3 | 0.515 ± 0.013"),
    # --- supervised pretraining
    (1, "Supervised multi-dataset pretraining vs scratch", "B − LOSO from scratch", "open loop, LOSO", "3 vs 3",
     "ss ADE 4.8 s", "-0.072", "[-0.094, -0.043]", "seeds not matched", "better (pooled CI; per-seed sign not in source)",
     "PROT_TSMD", "single-sample ADE@4.8 -0.072"),
    # --- LOSO
    (1, "LOSO fine-tuning on ETH/UCY (no RFT)", "B − A", "open loop", "3",
     "ss ADE 4.8 s / ML ADE", "n.s. / -0.011", "ML: [-0.020, -0.004]", "ML: 3/3 seeds", "n.s. (ss); better ML", "PROT_TSMD",
     "LOSO fine-tuning lowers mode ADE (4.8 s: -0.011 [-0.020, -0.004]; 3/3 seeds)"),
    (1, "LOSO fine-tuning on ETH/UCY (no RFT)", "B vs A", "closed loop", "3",
     "ADE 4.8 s (unpaired means)", "0.685±0.048 vs 0.553±0.006", "not paired", "–", "worse (closed-loop speed-up)", "FINAL_T",
     "| STARS B | 3 | 0.685±0.048"),
    # --- head
    (1, "Head: STARS linear vs GRU", "linear − GRU (fine-tuned encoder)", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.006", "[-0.000, +0.011]", "-0.003, +0.014, +0.007", "n.s. -> keep original linear head", "DIV_R",
     "ADE@4.8 +0.006 [-0.000, +0.011]"),
    (0, "Head: STARS linear vs GRU", "L4 GRU − L3 linear (frozen encoder)", "open loop, LOSO", "3",
     "ss ADE 4.8 / 1.2 s", "0.568 vs 0.589 / 0.142 vs 0.129", "no paired CI", "–", "better at 4.8 s, worse at 1.2 s (seed-std)", "ABL_R",
     "better at long horizons (4.8 s: 0.568 ± 0.005"),
    # --- node features
    (1, "Node motion features", "none − with", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.018", "[+0.011, +0.024]", "+0.014, +0.021, +0.017", "kept (removing them is worse)", "DIV_R",
     "single-sample ADE@4.8 +0.018 [+0.011, +0.024]"),
    (0, "Graph: native rate, kNN-24 graph; multi-agent head (L2, L3)", "L2/L3 vs L1", "open loop, LOSO, frozen", "3",
     "ss ADE 4.8 s", "0.591 ± 0.003 / 0.589 ± 0.004", "no paired CI", "–", "n.s. (kept for cost)", "ABL_R",
     "| L3 + multi-agent linear head (one graph per window) | 3 | 0.589 ± 0.004"),
    # --- decoder
    (1, "Decoder: CVAE (KL 0.5) vs deterministic", "L6 − L5", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "0.523 ± 0.010 vs 0.518 ± 0.002", "no paired CI", "–", "n.s.; NLL 10.6 (poorly calibrated)", "ABL_R",
     "| L6 + CVAE decoder (K=20, KL 0.5) | 3 | 0.523 ± 0.010"),
    (1, "Decoder: CVAE KL 0.03 vs deterministic", "CVAE 0.03 − det.", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.158", "[+0.151, +0.164]", "+0.152 +0.161 +0.160", "worse open loop; best NLL (1.83)", "DIV_R",
     "| CVAE KL 0.03 | +0.158 [+0.151, +0.164]"),
    (1, "Decoder: CVAE KL 0.03 vs deterministic", "CVAE 0.03 + RFT − det. + RFT", "closed loop", "3",
     "ADE 4.8 / 8 s", "-0.042 / -0.075", "[-0.051, -0.034] / [-0.092, -0.057]", "3/3 seeds", "better in closed loop", "DIV_R",
     "CVAE KL 0.03: -0.042 [-0.051, -0.034] at 4.8 s; -0.075 [-0.092, -0.057] at 8 s"),
    (0, "Decoder: CVAE KL 0.08 vs deterministic", "CVAE 0.08 (B') − det.", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.114", "[+0.106, +0.121]", "+0.116 +0.113 +0.111", "worse", "DIV_R", "| CVAE KL 0.08 (B') | +0.114"),
    (1, "Decoder: multi-hypothesis K=6", "MH − det.", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.054", "[+0.044, +0.067]", "+0.049 +0.060 +0.054", "worse open loop; closed loop n.s. vs det.", "DIV_R",
     "| Multi-hypothesis K=6 | +0.054 [+0.044, +0.067]"),
    (1, "Decoder: deep ensemble M=5", "ensemble − det.", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "-0.001", "[-0.007, +0.003]", "-0.006 +0.005 -0.002", "n.s. (diversity at no accuracy cost)", "DIV_R",
     "| Deep ensemble M=5 | −0.001 [−0.007, +0.003]"),
    (0, "Decoder: deep ensemble M=5", "ensemble + RFT − det. + RFT", "closed loop", "3",
     "ADE 4.8 / 8 s", "-0.029 / -0.061", "[-0.036, -0.022] / [-0.078, -0.044]", "3/3 seeds", "better; most rollout diversity (0.72 m)", "DIV_R",
     "deep ensemble: -0.029 [-0.036, -0.022] at 4.8 s; -0.061 [-0.078, -0.044] at 8 s"),
    (0, "Decoder: deep ensemble M=5", "ensemble + RFT − CVAE 0.03 + RFT", "closed loop", "3",
     "ADE 4.8 s / contact <0.2", "+0.013 / -2.3 pts", "[+0.006, +0.021] / [-3.0, -1.5]", "3/3 seeds", "slightly worse ADE, fewer contacts", "DIV_R",
     "ADE at 4.8 s: the ensemble is behind, +0.013 [+0.006, +0.021], in 3/3 seeds"),
    (1, "Decoder: mixture of experts (per dataset)", "MoE − det.", "open loop, LOSO", "3",
     "ss ADE 4.8 s", "+0.005", "[+0.001, +0.007]", "+0.002 +0.008 +0.004", "worse (gate ~uniform); not kept", "DIV_R",
     "| Mixture of experts | +0.005 [+0.001, +0.007]"),
    (0, "Decoder: bagged ensemble", "bagging − det.", "open loop, LOSO", "1",
     "ss ADE 4.8 s", "-0.002", "[-0.007, +0.002]", "1 realisation", "n.s. (n=1)", "DIV_R", "single-sample ADE vs base: −0.002 [−0.007, +0.002]"),
    (1, "Decoder: diffusion (per-agent / joint), STEPS-only base", "diffusion vs CVAE, both STEPS-only", "closed loop", "1",
     "ADE 4.8 s [CI]", "1.380 [1.289, 1.475] / 1.263 [1.189, 1.338] vs 0.659 [0.617, 0.706]", "non-overlapping", "n=1",
     "worse (n=1, different base)", "IMPR_REP", "| STARS diffusion (STEPS-only, zero-shot) | 0.462 [0.438, 0.489] | 1.103 [1.036, 1.175] | 1.380 [1.289, 1.475]"),
    (0, "Decoder: diffusion (per-agent / joint), STEPS-only base", "open loop, ETH/UCY", "open loop", "1",
     "ss ADE/FDE 4.8 s", "0.88/1.83 / 0.82/1.67 vs 0.61/1.27", "no CI", "n=1", "worse (n=1)", "BENCH_R",
     "| STARS STEPS-only, per-agent diffusion | 0.31/0.52 | 0.47/0.87 | 0.88/1.83"),
    (0, "Inference: least-colliding selection (4x)", "L7 − L6", "open loop, LOSO", "3",
     "collisions 4.8 s", "0.057 ± 0.004 vs 0.059 ± 0.003", "no paired CI", "–", "n.s.", "ABL_R",
     "| L7 + least-colliding selection (4x oversampling) | 3 | 0.523 ± 0.010"),
    (0, "Inference: least-colliding selection (4x)", "A (no oversampling) − A 4x", "closed loop", "3",
     "ADE / contacts <0.2, <0.4", "n.s. / +2.0, +4.1 pts", "per-seed CIs", "3/3 seeds", "fewer contacts, same ADE", "HYB_R",
     "| STARS A (no oversampling) | STARS A, 4x | n.s. | n.s. | n.s. | +2.0 | +4.1 |"),
    # --- RFT
    (1, "Closed-loop stabilisation: RFT", "A+RFT − A", "closed loop", "3",
     "ADE 4.8 / 8 / 12 s", "-0.056 / -0.106 / -0.132", "CI excl. 0 per seed", "3/3 seeds", "kept", "FINAL_T",
     "| STARS A+RFT | STARS A | **-0.056** | **-0.106** | **-0.132**"),
    (1, "Closed-loop stabilisation: RFT", "B+RFT − B", "closed loop", "3",
     "ADE 4.8 / 8 / 12 s", "-0.192 / -0.493 / -0.944", "CI excl. 0 per seed", "3/3 seeds", "kept (removes B's speed-up)", "FINAL_T",
     "| STARS B+RFT | STARS B | **-0.192** | **-0.493** | **-0.944**"),
    (0, "Closed-loop stabilisation: RFT", "B+RFT vs B", "open loop", "1",
     "ss ADE 4.8 s", "0.552 vs 0.574±0.006", "no CI", "seed 1 only", "untested (n=1)", "PROT_R", "| B + RFT | 1 |"),
    # --- executors / hybrids
    (1, "Executor: CV blend (w=0.75)", "A+RFT+blend − A+RFT", "closed loop", "3",
     "ADE 4.8/8/12 s; contacts <0.2/<0.4", "-0.016 / -0.015 / n.s.; +3.7 / +5.2 pts", "CI excl. 0 per seed", "3/3 seeds",
     "better ADE at 4.8-8 s, more contacts", "FINAL_T", "| A+RFT + CV blend | STARS A+RFT | **-0.016** | **-0.015** |"),
    (1, "Executor: hard ORCA filter", "A+RFT+ORCA − A+RFT", "closed loop", "3",
     "ADE 4.8/8/12 s; contacts <0.2/<0.4", "+0.015 / +0.020 / n.s.; -7.1 / -17.7 pts", "CI excl. 0 per seed", "3/3 seeds",
     "worse ADE; over-avoids (0.3% <0.4 m vs 15.6% real)", "FINAL_T", "| A+RFT + ORCA filter | STARS A+RFT | **+0.015** | **+0.020**"),
    (1, "Executor: soft ORCA filter (r 0.15 m, gap 0.4 m)", "A+RFT+soft − A+RFT", "closed loop", "3",
     "ADE 4.8/8/12 s; contacts <0.2/<0.4", "n.s. / n.s. / n.s.; -7.1 / n.s.", "CI per seed", "3/3 seeds",
     "kept: same ADE, 16.9% <0.4 m vs 15.6% real", "FINAL_T", "| A+RFT + soft ORCA filter | STARS A+RFT | n.s. (+0.003) | n.s. (+0.005) | n.s. (+0.006) | **-7.1**"),
    (1, "Executor: learned intent + SFM / SFM filter", "A+intent+SFM − A", "closed loop", "3",
     "ADE 4.8/8/12 s", "+0.061 / +0.101 / +0.108", "CI excl. 0 per seed", "3/3 seeds", "worse ADE; real-like <0.2 m contacts", "HYB_R",
     "| A + intent + SFM | STARS A | +0.061 | +0.101 | +0.108 |"),
    (0, "Executor: learned intent + ORCA", "A+intent+ORCA − A", "closed loop", "3",
     "ADE 4.8/8/12 s", "+0.047 / +0.044 / n.s.", "CI excl. 0 per seed", "3/3 seeds", "worse ADE", "HYB_R",
     "| A + intent + ORCA | STARS A | +0.047 | +0.044 | n.s. |"),
    # --- goal
    (1, "Input: oracle goal † (privileged)", "goal-cond. − same model w/o goal", "closed loop", "1",
     "ADE 4.8/8/12 s", "-0.07 / -0.16 / -0.35", "CIs exclude 0", "n=1", "better, but needs the track end", "NOETH_R",
     "ADE is lower by 0.07, 0.16 and 0.35 m at 4.8, 8 and 12 s"),
]

NORM = lambda s: s.replace("−", "-").replace("–", "-")


def table2():
    T = "T2"
    hdr = ["Decision", "Comparison (a − b)", "Setting", "n", "Metric", "Value (a − b, or a vs b)", "95% CI", "Per-seed", "Verdict", "Source"]
    rows_md, rows_tex = [], []
    for e in D:
        main, dec, comp, sett, n, met, val, ci, seeds, verdict, key, loc = e
        ln = find_line(key, loc) if loc in "\n".join(lines_of(key)) else find_line(key, NORM(loc)) if NORM(loc) in "\n".join(lines_of(key)) else None
        if ln is None:
            # try matching with normalised minus signs on both sides
            for i, l in enumerate(lines_of(key), start=1):
                if NORM(loc) in NORM(l):
                    ln = i
                    break
        if ln is None:
            sys.exit(f"T2: locator not found in {key}: {loc!r}")
        line = NORM(lines_of(key)[ln - 1])
        # assert the first number of the value string appears on the cited line (or the next 2 lines)
        # every number of the value / CI / per-seed strings must occur in the source file, and at least one of
        # the value's numbers on the cited line (or the next 2 lines)
        ctx = NORM(" ".join(lines_of(key)[ln - 1: ln + 2]))
        whole = NORM("\n".join(lines_of(key)))
        nums = re.findall(r"\d+\.\d+", NORM(val))
        if nums and not any(x in ctx for x in nums):
            sys.exit(f"T2: value {val!r} not on {key}:{ln}: {line[:120]}")
        for x in nums + re.findall(r"\d+\.\d+", NORM(ci + " " + seeds)):
            if x not in whole:
                sys.exit(f"T2: number {x} of {comp!r} not in {key}")
        log(T, comp, met, val, key, ln)
        rows_md.append([dec, comp, sett, n, met, val, ci, seeds, verdict, f"{key}:{ln}"])
        if main:
            rows_tex.append([dec, comp, sett, n, met, val, ci, verdict])
    notes = """
**Verdict rule.** A difference is claimed only when its paired 95% block-bootstrap CI excludes 0 **and** the per-seed
differences agree in sign (closed-loop rows from `stars_final` / `stars_hybrid`: the CI excludes 0 in each seed).
"n.s." = no significant difference. Rows marked "seed-std criterion" come from the ablation ladder
(`stars_ablation_2026-11-18`), which has **no paired CIs**: it calls a difference real only when it exceeds both rungs'
seed sd. Those verdicts are provisional under the agreed rule. n = 1 rows are marked and carry no claim.

**Bases differ between studies** (see `../inconsistencies.md`): the ladder trains the decoder on ETH/UCY LOSO data only;
the protocol study (A, A', B, B') pretrains on 4 datasets for 60 epochs (CVAE KL 0.0799, LOSO configs selected on
val minADE20); the diversity study uses B' with a 20-epoch stage A, fixed LOSO configs and selection on val
single-sample ADE; diffusion rows use the older STEPS-only base. Compare deltas within a study, not across studies.
KDE NLL in the diversity study uses jitter 1e-6 (protocol: 1e-8; B' reads 3.39 vs 3.74).
"""
    write_md("table2_design_space", "Table 2 (P2). Architecture / training design space (one change at a time)", hdr, rows_md, notes)
    hdr_t = ["Decision", "a − b", "Setting", "n", "Metric", "Δ", "95% CI", "Verdict"]
    cap = (r"Design space (one change at a time). $\Delta$ = a $-$ b (lower is better for ADE; m). A claim requires the paired 95\% "
           r"block-bootstrap CI to exclude 0 with the same sign in every seed; n.s.\ = no significant difference. "
           r"``seed-std'': ablation ladder, no paired CI (provisional). Full table with sources: \texttt{table2\_design\_space.md}.")
    write_tex("table2_design_space", cap, "tab:design", hdr_t, rows_tex,
              r"p{2.6cm} p{2.9cm} p{1.4cm} c p{1.5cm} p{2.4cm} p{2.0cm} p{2.6cm}", size=r"\scriptsize", tabcolsep="2pt")


# ============================================================================ Appendix: everything tried

def appendix():
    T = "TA"
    # (study, what, key result as printed in source, n, status, key, locator)
    A = [
        ("Ladder L0-L7", "original STARS: frozen SSL encoder + linear probe", "0.580 ± 0.008 ss ADE 4.8 s (CV 0.534)", "3", "worse than CV", "ABL_R", "| L0 original STARS: frozen SSL encoder, linear probe, single target | 3 | 0.580 ± 0.008"),
        ("Ladder", "+ node motion features (frozen)", "0.585 ± 0.005", "3", "n.s. (seed-std)", "ABL_R", "| L1 + node motion features | 3 | 0.585 ± 0.005"),
        ("Ladder", "+ native rate / kNN graph", "0.591 ± 0.003", "3", "n.s. (cost)", "ABL_R", "| L2 + native 8-step rate, 24-NN/10 m graph, heading back-fill | 3 | 0.591 ± 0.003"),
        ("Ladder", "+ multi-agent head", "0.589 ± 0.004", "3", "n.s.", "ABL_R", "| L3 + multi-agent linear head (one graph per window) | 3 | 0.589 ± 0.004"),
        ("Ladder", "+ GRU decoder (frozen)", "0.568 ± 0.005", "3", "better at 4.8 s (seed-std)", "ABL_R", "| L4 + GRU decoder (deterministic), frozen encoder | 3 | 0.568 ± 0.005"),
        ("Ladder", "+ fine-tuned encoder", "0.518 ± 0.002", "3", "better (seed-std)", "ABL_R", "| L5 + fine-tuned encoder | 3 | 0.518 ± 0.002"),
        ("Ladder", "L5 from scratch (no SSL)", "0.515 ± 0.013", "3", "= L5 (no SSL gain)", "ABL_R", "| L5 control: same model from scratch (no pretraining) | 3 | 0.515 ± 0.013"),
        ("Ladder", "+ CVAE KL 0.5", "0.523 ± 0.010, NLL 10.632", "3", "n.s. vs L5", "ABL_R", "| L6 + CVAE decoder (K=20, KL 0.5) | 3 | 0.523 ± 0.010"),
        ("Ladder", "+ least-colliding selection", "0.523 ± 0.010, col 0.057", "3", "n.s.", "ABL_R", "| L7 + least-colliding selection (4x oversampling) | 3 | 0.523 ± 0.010"),
        ("Ladder", "SSL 15 vs 40 epochs", "L0 0.587 ± 0.008 vs 0.580 ± 0.008", "3", "n.s.", "ABL_R", "| sensitivity: L0 with 15-epoch SSL | 3 | 0.587 ± 0.008"),
        ("Ladder", "CVAE KL sweep 0.03-1.0 (seed 1)", "ss ADE 0.606 -> 0.517, NLL 2.86 -> 10.20", "1", "trade-off", "ABL_R", "| 0.03 | 0.521 | 0.606 / 1.279"),
        ("Protocol", "A zero-shot (4 datasets)", "0.581±0.008 ss ADE 4.8 s", "4", "base", "PROT_R", "| **A, zero-shot** | 4 |"),
        ("Protocol", "B LOSO", "0.574±0.006", "4", "base", "PROT_R", "| **B, LOSO** | 4 |"),
        ("Protocol", "LOSO from scratch", "0.649±0.009", "3", "worse than B", "PROT_R", "| LOSO from scratch | 3 |"),
        ("Protocol", "two-stage A' / B'", "A' 0.572 ± 0.009, B' 0.580 ± 0.007", "3", "n.s. at 4.8 s", "PROT_TSMD", "| A', two-stage | 1-3 | 0.572 ± 0.009"),
        ("Protocol", "A' frozen SSL encoder", "0.625 / 1.288", "1", "worse (n=1)", "PROT_TSMD", "| A', frozen encoder | 1 | 0.625 / 1.288"),
        ("Protocol", "4x least-colliding sample selection (open loop)", "A col 5.0% -> 3.4%, accuracy within 0.006 m", "4", "fewer collisions (no paired CI quoted)", "PROT_R", "| A | 0.113±0.001 | 0.467±0.002 / 0.979±0.006 | 5.76±0.30 | 5.0±0.2% | 3.4±0.2% |"),
        ("Diversity", "deep ensemble M=5 / M=3", "M=5 0.461 ± 0.001; M=3 0.464 ± 0.002", "3", "n.s. vs det.", "DIV_R", "| Deep ensemble M=3 | 3 | 0.464 ± 0.002"),
        ("Diversity", "MoE gate variants (refit, uniform, per scene)", "0.471 / 0.468 / 0.468", "3", "worse than det.", "DIV_R", "| MoE, gate refit on the fold's val split | 3 | 0.471 ± 0.005"),
        ("Diversity", "bagging 65%", "0.461", "1", "n.s. (n=1)", "DIV_R", "| Bagged ensemble M=5 (65%) | 1 | 0.461"),
        ("Diversity", "multi-hypothesis K=6", "0.517 ± 0.002", "3", "worse open loop", "DIV_R", "| Multi-hypothesis K=6 | 3 | 0.517 ± 0.002"),
        ("Diversity", "CVAE KL 0.03 / 0.08", "0.620 ± 0.004 / 0.576 ± 0.007; NLL 1.83 / 3.44", "3", "calibrated but less accurate", "DIV_R", "| CVAE KL 0.03 | 3 | 0.620 ± 0.004"),
        ("Diversity", "20 vs 60 epoch stage A (schedule control)", "0.586 vs 0.576 ± 0.007", "1", "~0.01 m", "DIV_R", "CVAE KL 0.08 with the 20-epoch schedule (seed 1, marked) scores 0.586"),
        ("Hybrid", "intent + SFM / SFM filter on A", "1.090±0.007 / 1.073±0.004 ADE 8 s", "3", "worse ADE", "HYB_R", "| A + intent + SFM | 0.614±0.006 | 1.090±0.007"),
        ("Hybrid", "intent + ORCA (mode intent) on A", "0.903±0.008 ADE 8 s", "3", "= CV, = STARS mode", "HYB_R", "| A + intent + ORCA (mode intent) | 0.509±0.002 | 0.903±0.008"),
        ("Hybrid", "physics executors on B", "B + ORCA filter 1.182±0.041 vs B 1.452±0.132 at 8 s", "3", "fixes B's speed-up", "HYB_R", "| B + ORCA filter | 0.629±0.024 | 1.182±0.041"),
        ("Hybrid", "blend gate (CV only for straight paths)", "calib. ADE 8 s 1.153 vs 1.128 (no gate)", "1", "not used", "HYB_R", "| gate (CV only for near-straight observed paths) | 1.151 | 1.148 | 1.153 |"),
        ("Final", "soft ORCA grid r x gap (calibration recordings)", "chosen r 0.15, gap 0.4: ADE 8 s 1.216, <0.4 m 7.7% (rec. 5.1%)", "1", "chosen by pre-registered rule", "FINAL_R", "| chosen soft filter | 1.216 | 0% | 7.7% | 0.213 |"),
        ("Final", "ensemble + blend + soft ORCA", "0.479±0.001 / 0.879±0.004 / 1.397±0.013", "3", "= B+RFT+blend+soft; 5x compute", "FINAL_T", "| Ensemble + CV blend + soft ORCA | 3 | 0.479±0.001"),
        ("Final", "RFT + learned intent + SFM/ORCA, SFM filter on RFT", "e.g. A+RFT + intent + ORCA 0.568 / 0.988 / 1.443", "1", "n=1 only", "FINAL_T", "| A+RFT + intent + ORCA | 1 | 0.568 | 0.988 | 1.443"),
        ("Improve (LEAK)", "[LEAK] collision-aware decoder (refine + hinge)", "closed-loop ADE 8 s 1.043 vs 0.989; contacts <0.2 m 0.08% vs 8.17%", "1", "fewer contacts, worse ADE; trained on test scenes", "IMPR_REP", "| STARS improved, collision-aware | 1.043 | 0.832 | 1.587 | 0.08% | 3.46%"),
        ("Improve (LEAK)", "[LEAK] stars_improved (7 datasets) closed loop", "0.989 ADE 8 s", "1", "trained on hotel/univ/zara1", "IMPR_REP", "| STARS improved (7 datasets, 4x oversampling) | 0.989 |"),
        ("Rollout-FT (LEAK)", "[LEAK] stars_improved + RFT (6 epochs)", "0.443 / 0.809 / 1.263 (one rollout) vs CV 0.497 / 0.907 / 1.428", "1", "beats CV but base trained on test scenes + ATC: NOT usable", "RFT_R", "**0.443 / 0.809 / 1.263 m**"),
        ("Improve", "sampling temperature 0.5 (old pooled model, val)", "ss ADE 0.485, minADE 0.307", "1", "trades minADE and speed", "IMP15_R", "| - | sampling temperature 0.5 (old pooled model) | 0.485 |"),
        ("Improve", "collision hinge, refinement rounds, KL/latent/LR screen (val, 15 ep)", "best collision-aware: ss ADE 0.564, pairs <0.4 m 0.11%", "1", "screening only", "IMP15_R", "| 9 | 5 with **KL 0.15** | **0.564**"),
        ("Goal (†)", "goal adapter at inference / goal-conditioned STARS", "goal-cond. 0.486 / 0.870 / 1.282 (README); adapter 0.481 / 0.837 / 1.220", "1", "privileged", "NOETH_R", "| `stars_noethucy_goal_adapter` | 0.481 [0.450, 0.511]"),
        ("Benchmark", "STARS STEPS-only (open loop ETH/UCY)", "ss 0.61/1.27, min 0.27/0.49", "1", "zero-shot, older base", "BENCH_R", "| STARS STEPS-only | 0.27/0.49 | 0.36/0.70 | 0.61/1.27"),
        ("Benchmark", "STARS LOO first attempt (5-dataset pretrain incl. ATC, 15-ep LOO)", "ss 0.55/1.17, min 0.25/0.46", "1", "superseded by B", "BENCH_R", "| STARS LOO, first attempt (5-dataset pretrain incl. ATC + 15-epoch LOO fine-tune) | 0.25/0.46"),
    ]
    hdr = ["Study", "What was tried", "Key result (as printed)", "n", "Status", "Source"]
    rows = []
    for st, what, res, n, status, key, loc in A:
        ln = None
        for i, l in enumerate(lines_of(key), start=1):
            if NORM(loc) in NORM(l):
                ln = i
                break
        if ln is None:
            sys.exit(f"TA: locator not found in {key}: {loc!r}")
        log(T, what, "result", res, key, ln)
        rows.append([st, what, res, n, status, f"{key}:{ln}"])
    notes = """
Values are copied from the cited line (open loop: single-sample ADE at 4.8 s on ETH/UCY LOSO unless stated; closed loop:
ETH/UCY realism simulator). [LEAK] = the model trained on ETH/UCY test scenes; never use as a held-out result.
"""
    write_md("tableA_everything_tried", "Appendix table. Everything tried (one line each)", hdr, rows, notes)
    write_tex("tableA_everything_tried", r"Everything tried (appendix). Sources in \texttt{tableA\_everything\_tried.md}.",
              "tab:everything", hdr[:-1], [r[:-1] for r in rows], r"p{1.6cm} p{4.2cm} p{5.6cm} c p{3.6cm}",
              size=r"\scriptsize", tabcolsep="2pt")


def main():
    os.makedirs(TAB, exist_ok=True)
    table1()
    table1b()
    table2()
    table3()
    table4()
    appendix()
    with open(os.path.join(OUT, "provenance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "row", "column", "value", "source_file", "source_line"])
        w.writerows(PROV)
    print(f"wrote {len(PROV)} provenance entries")
    print("source keys:")
    for k, v in SRC.items():
        print(f"  {k} = {rel(k)}")


if __name__ == "__main__":
    main()
