#!/usr/bin/env python3
"""Paper-ready export for the RSS Stage-1 extended abstract (STREAM): Table 1 (core ablation) + appendix,
Table 2 (open loop vs published forecasters) + the 20 s closed-loop contact check, provenance and export.md.

Extends ../../paper_prelim_2026-11-27/scripts/build_tables.py (same provenance approach): every value is read
from an existing result file (CSV cells at full precision, formatted once here: 3 decimals for metres, 1 for %),
and logged with its source path and line in ../provenance.csv. The only values not in a pre-existing result
file come from ../computed/*.csv, written by compute_missing.py from saved prediction files with the unchanged
repository scoring code (protocol.paired / protocol.per_agent); they are labelled [computed] everywhere.
Stdlib only.

    python3 scripts/build_export.py          (from results/paper_export_2026-11-27)
"""
import csv
import math
import os
import re
import statistics

R = "/scratch/09865/mmunje"
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(OUT, "tables")

SRC = {
    "ABL_S": f"{R}/stars-ablation/results/stars_ablation_2026-11-18/summary.csv",
    "ABL_R": f"{R}/stars-ablation/results/stars_ablation_2026-11-18/README.md",
    "LAD_P": f"{OUT}/computed/ladder_paired.csv",
    "DIFF_P": f"{OUT}/computed/diffusion_paired.csv",
    "GT_C": f"{OUT}/computed/gt_contacts_protocol_def.csv",
    "PROT_P": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/primary.csv",
    "PROT_PF": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/primary_per_fold.csv",
    "PROT_CI": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci.csv",
    "PROT_CIP": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci_paired.csv",
    "PROT_TS": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage_paired.csv",
    "PROT_TSMD": f"{R}/stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage.md",
    "DIV_S": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/summary.csv",
    "DIV_P": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/paired.csv",
    "DIV_R": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/README.md",
    "DIV_F": f"{R}/stars-diversity/results/stars_diversity_2026-11-23/closed_loop/metrics/family.csv",
    "FIN_S": f"{R}/stars-final/results/stars_final_2026-11-24/closed_loop_summary.csv",
    "FIN_P": f"{R}/stars-final/results/stars_final_2026-11-24/paired_3seed.csv",
    "IMPR_AGG": f"{R}/stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv",
    "BENCH_CL": f"{R}/stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/closed_loop_metrics.csv",
}
COMPUTED = {"LAD_P", "DIFF_P", "GT_C"}
PROV = []


def rel(key):
    return SRC[key].replace(R + "/", "")


def log(table, row, col, val, key, line):
    PROV.append((table, row, col, val, rel(key) + (" [computed]" if key in COMPUTED else ""), line))


_rows = {}


def rows(key):
    if key not in _rows:
        with open(SRC[key], newline="") as f:
            _rows[key] = list(csv.reader(f))
    return _rows[key]


def find(key, match, header=1):
    """(line, dict) of the first CSV row (after `header` header lines) matching all items of `match`."""
    rr = rows(key)
    hdr = rr[header - 1]
    for i, r in enumerate(rr[header:], start=header + 1):
        d = dict(zip(hdr, r))
        if all(d.get(k) == v for k, v in match.items()):
            return i, d
    raise KeyError(f"{key}: {match}")


def find_line(key, substr):
    with open(SRC[key]) as f:
        for i, l in enumerate(f, start=1):
            if substr in l:
                return i
    raise KeyError(f"{key}: {substr!r}")


# ------------------------------------------------------------------ formatting (one rounding, from full precision)

def m3(x):
    return "n/a" if x in ("", None) or (isinstance(x, float) and math.isnan(x)) else f"{float(x):.3f}"


def d3(x):
    return "n/a" if x in ("", None) else f"{float(x):+.3f}"


def p1(x):
    return "n/a" if x in ("", None) else f"{100 * float(x):.1f}"


def dp1(x):
    return "n/a" if x in ("", None) else f"{100 * float(x):+.1f}"


def ci3(lo, hi, sign=True):
    f = d3 if sign else m3
    return f"[{f(lo)}, {f(hi)}]"


def cip(lo, hi, sign=True):
    f = dp1 if sign else p1
    return f"[{f(lo)}, {f(hi)}]"


def excl(lo, hi):
    return float(lo) > 0 or float(hi) < 0


def ms(vals, f=m3):
    v = [float(x) for x in vals]
    if len(v) == 1:
        return f(v[0])
    sd = statistics.stdev(v)
    return f"{f(statistics.mean(v))} ± {f(sd)}"


NO_PAIRED = "CI n/a (source has seed std only)"
RAD = {"contact20": "0.2", "contact40": "0.4"}


# ------------------------------------------------------------------ source accessors

def abl(rung_label, metric, T, row, col):
    ln, d = find("ABL_S", {"rung": rung_label})
    v = f"{m3(d[metric])} ± {m3(d[metric + '_std'])}" if d.get(metric + "_std") not in ("", None) and d["seeds"] != "1" else m3(d[metric])
    log(T, row, col, v, "ABL_S", ln)
    return v, ln


def ladder(comp, metric, T, row, col):
    """Computed paired CI (pooled) + per-seed differences/CIs and the claim-rule verdict."""
    ln, d = find("LAD_P", {"comparison": f"{comp} (seeds 1-3 pooled)"})
    diff, lo, hi = d[f"{metric}_diff"], d[f"{metric}_lo"], d[f"{metric}_hi"]
    seeds, sci, lines = [], [], [ln]
    for s in "123":
        l2, e = find("LAD_P", {"comparison": f"{comp} (seed {s})"})
        lines.append(l2)
        seeds.append(float(e[f"{metric}_diff"]))
        sci.append((e[f"{metric}_lo"], e[f"{metric}_hi"]))
    same = all(x > 0 for x in seeds) or all(x < 0 for x in seeds)
    each = all(excl(*c) for c in sci) and same
    verdict = ("sig. (pooled CI excl. 0, seeds agree" + ("; CI excl. 0 in each seed)" if each else ")")
               if excl(lo, hi) and same else "n.s.")
    out = {"diff": d3(diff), "ci": ci3(lo, hi), "seeds": " ".join(f"{x:+.3f}" for x in seeds),
           "seed_ci": " ".join(ci3(*c) for c in sci), "verdict": verdict, "lines": lines}
    log(T, row, col + " Δ [pooled CI]", f"{out['diff']} {out['ci']}", "LAD_P", ln)
    log(T, row, col + " per-seed Δ", out["seeds"], "LAD_P", ",".join(map(str, lines[1:])))
    return out


def ts(comp, metric):
    ln, d = find("PROT_TS", {"comparison": comp})
    return ln, d


def per_fold_seed_stats(row, seeds, metric="ade@4.8"):
    """mean ± sd over seeds of the 5-fold mean (primary_per_fold.csv), for seed subsets not in primary.csv."""
    hdr = rows("PROT_PF")[0]
    per = {}
    lines = []
    for i, r in enumerate(rows("PROT_PF")[1:], start=2):
        d = dict(zip(hdr, r))
        if d["row"] == row and d["seed"] in seeds:
            per.setdefault(d["seed"], []).append(float(d[metric]))
            lines.append(i)
    vals = [statistics.mean(v) for v in per.values()]
    assert all(len(v) == 5 for v in per.values()), (row, seeds)
    return vals, f"{min(lines)}-{max(lines)}"


def primary(row, metric):
    rr = rows("PROT_P")
    hdr = rr[0]
    idx = [j for j, h in enumerate(hdr) if h == metric]
    for i, r in enumerate(rr[3:], start=4):
        if r[0] == row:
            return i, r[idx[0]], r[idx[1]], r[-1]
    raise KeyError(row)


def div_s(row, metric, T, label, col):
    ln, d = find("DIV_S", {"row": row})
    v = f"{m3(d[metric + '_mean'])} ± {m3(d[metric + '_std'])}" if d[metric + "_std"] not in ("", "nan") else m3(d[metric + "_mean"])
    log(T, label, col, v, "DIV_S", ln)
    return v, ln


def div_p(a, b, metric, T, label, col, pct=False):
    ln, d = find("DIV_P", {"a": a, "b": b, "metric": metric})
    f, fc = (dp1, cip) if pct else (d3, ci3)
    seeds = d["per_seed"]
    if pct:
        seeds = " ".join(f"{100 * float(x):+.1f}" for x in seeds.split())
    verdict = "sig. (pooled CI excl. 0, seeds agree)" if excl(d["lo"], d["hi"]) and d["seeds_same_sign"] == "True" else "n.s."
    out = {"diff": f(d["diff"]), "ci": fc(d["lo"], d["hi"]), "seeds": seeds, "verdict": verdict, "line": ln}
    log(T, label, col, f"{out['diff']} {out['ci']} seeds {seeds}", "DIV_P", ln)
    return out


def fam(family, metric, h, T, label, col, pct=False):
    ln, d = find("DIV_F", {"h": h, "family": family, "metric": metric})
    f, fc = (p1, cip) if pct else (m3, ci3)
    if " - " in family:
        f, fc = (dp1, cip) if pct else (d3, ci3)
        v = f"{f(d['value'])} {fc(d['lo'], d['hi'])}"
    else:
        v = f"{f(d['value'])} {fc(d['lo'], d['hi'], sign=False)}"
    log(T, label, col, v, "DIV_F", ln)
    return v, d, ln


def fin(method, col):
    """3-seed mean ± sd (ddof 1, as final_summary.py) from closed_loop_summary.csv, full precision."""
    hdr = rows("FIN_S")[0]
    vals, lines = [], []
    for i, r in enumerate(rows("FIN_S")[1:], start=2):
        d = dict(zip(hdr, r))
        if d["method"] == method:
            vals.append(float(d[col]))
            lines.append(i)
    return vals, ",".join(map(str, lines))


def fin_ms(method, col, T, label, pct=False):
    vals, lines = fin(method, col)
    f = p1 if pct else m3
    v = ms(vals, f) if len(set(vals)) > 1 or len(vals) == 1 else f(vals[0])
    log(T, label, f"{col} (n={len(vals)})", v, "FIN_S", lines)
    return v, lines, len(vals)


def finp(a, b, metric, h, T, label, pct=False):
    ln, d = find("FIN_P", {"a": a, "b": b, "metric": metric, "horizon_s": h})
    f = dp1 if pct else d3
    sd = d["seed_diffs"].split()
    cis = re.findall(r"\[([^,]+),([^\]]+)\]", d["seed_cis"])
    if pct:
        sd = [f"{100 * float(x):+.1f}" for x in sd]
        cis = [(f"{100 * float(lo):+.1f}", f"{100 * float(hi):+.1f}") for lo, hi in cis]
    seed_ci = " ".join(f"[{lo}, {hi}]" for lo, hi in cis)
    verdict = "sig. (CI excl. 0 in each seed)" if d["all_seeds"] == "True" else "n.s."
    out = {"diff": f(d["mean_diff"]), "seeds": " ".join(sd), "seed_ci": seed_ci, "verdict": verdict, "line": ln}
    log(T, label, f"{metric}@{h}", f"{out['diff']}; per-seed CIs {seed_ci}", "FIN_P", ln)
    return out


# ------------------------------------------------------------------ writers (as build_tables.py)

def tex_escape(s):
    s = str(s)
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    for a, b in [("±", r"$\pm$"), ("†", r"$^\dagger$"), ("−", "$-$"), ("Δ", r"$\Delta$"), ("≤", r"$\le$"),
                 ("<", r"$<$"), (">", r"$>$"), ("‡", r"$^\ddagger$"), ("§", r"\S{}"), ("–", "--"), ("×", r"$\times$"),
                 ("→", r"$\to$"), ("~", r"$\sim$"), ("*", r"$^*$")]:
        s = s.replace(a, b)
    if s.startswith("["):
        s = "{" + s + "}"
    return s


def write_md(name, title, header, body, notes):
    with open(os.path.join(TAB, name + ".md"), "w") as f:
        f.write(f"# {title}\n\n| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n")
        for r in body:
            if r and r[0] == "__group__":
                f.write("| **" + r[1] + "** |" + " |" * (len(header) - 1) + "\n")
            else:
                f.write("| " + " | ".join(str(c) for c in r) + " |\n")
        f.write("\n" + notes.strip() + "\n")


def write_tex(name, caption, label, header, body, colspec, size=r"\scriptsize", notes="", star=True):
    env = "table*" if star else "table"
    n = len(header)
    with open(os.path.join(TAB, name + ".tex"), "w") as f:
        f.write("% generated by scripts/build_export.py -- do not edit; sources in ../provenance.csv\n")
        f.write(f"\\begin{{{env}}}[t]\n\\centering\n{size}\n\\setlength{{\\tabcolsep}}{{2.5pt}}\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n")
        f.write(" & ".join(tex_escape(h) for h in header) + r" \\" + "\n\\midrule\n")
        first = True
        for r in body:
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


# ================================================================== TABLE 1

STUDY = {
    "ABL": "ablation ladder (ETH/UCY-only decoder on SSL encoder pretrained on 4 datasets; seeds 1-3)",
    "PROT": "protocol study (STARS-MA pretrained on 4 datasets, 60 ep, CVAE KL 0.0799; A zero-shot, B = A + LOSO)",
    "DIVO": "(base B'-like: SSL enc., 20-ep stage A, fixed LOSO configs; seeds 1-3)",
    "DIVC": "(S3 models + per-fold RFT, 4x oversampling; 3 model seeds × 5 rollouts)",
    "FIN": "stars_final closed loop (S2 models A/B + RFT; 549 windows; 3 seeds × 5 rollouts)",
}


SHORT = {"1": "Original STARS [L0] vs CV", "2": "Constant velocity (ref.)", "3": "+ fine-tuned encoder [L5 vs L4]",
         "4": "+ 4-dataset pretraining [B vs scratch]", "5": "− node motion features", "6a": "CVAE vs det., open loop",
         "6b": "CVAE 0.03 vs det., closed loop", "7": "+ RFT", "8": "+ soft-ORCA filter"}


def table1():
    T = "T1"
    hdr = ["#", "Row (change)", "Source study / base", "n", "Metric", "Variant", "Reference", "Δ (variant − ref.)",
           "95% CI of Δ", "Per-seed Δ (per-seed 95% CI)", "Verdict", "Sources"]
    B = []
    tex = []

    def add(num, name, study, n, metric, var, ref, diff, ci, seeds, verdict, src, tex_row=True):
        B.append([num, name, study, n, metric, var, ref, diff, ci, seeds, verdict, src])
        if tex_row:
            short = SHORT[num] + (" (A)" if "[A+RFT" in name else " (B)" if "[B+RFT" in name else "")
            if num == "6a":
                short += " KL 0.08" if "0.08" in name else " KL 0.03"
            tex.append([num, short, study.split(" ")[0], n, metric, var, ref, diff, ci, verdict.split(" (")[0]])

    # --- 1. original STARS (L0) vs CV
    L0 = "L0 original STARS: frozen SSL encoder, linear probe, single target"
    for met, mlab in (("ss_ade@12", "ss ADE 4.8 s (m)"), ("ss_fde@12", "ss FDE 4.8 s (m)")):
        v, l1 = abl(L0, met, T, "L0", mlab)
        c, l2 = abl("cv", met, T, "CV", mlab)
        p = ladder("L0 vs CV", "ade@4.8" if "ade" in met else "fde@4.8", T, "L0 − CV", mlab)
        add("1", "Original STARS (frozen SSL enc. + single-target linear probe) [L0] vs CV", "S1", "3",
            mlab, v, c, p["diff"], p["ci"] + " [computed]", f"{p['seeds']} ({p['seed_ci']})", p["verdict"],
            f"ABL_S:{l1},{l2}; LAD_P:{','.join(map(str, p['lines']))}")
    # --- 2. CV reference (open + closed loop absolute values with CIs)
    ln, d = find("PROT_CI", {"method": "cv"})
    v = f"{m3(d['mean_ade'])} {ci3(d['mean_ade_lo'], d['mean_ade_hi'], False)} / {m3(d['mean_fde'])} {ci3(d['mean_fde_lo'], d['mean_fde_hi'], False)}"
    log(T, "CV", "open-loop ss ADE/FDE 4.8 s [CI]", v, "PROT_CI", ln)
    add("2", "Constant velocity (reference)", "S2 open-loop protocol (same windows as S1/S3)", "det.",
        "open-loop ADE / FDE 4.8 s [95% CI]", v, "–", "–", "–", "–", "reference", f"PROT_CI:{ln}")
    cl = []
    for h in ("4.8", "8", "12"):
        vals, lines = fin("cv", f"ade{h}")
        lo, _ = fin("cv", f"ade{h}_lo")
        hi, _ = fin("cv", f"ade{h}_hi")
        cl.append(f"{m3(vals[0])} {ci3(lo[0], hi[0], False)}")
        log(T, "CV", f"closed-loop ADE {h} s [CI]", cl[-1], "FIN_S", lines)
    c20, l20 = fin("cv", "contact20")
    c40, _ = fin("cv", "contact40")
    sp, _ = fin("cv", "speed_mean")
    add("2", "Constant velocity (reference)", "S4 realism simulator", "det.", "closed-loop ADE 4.8 / 8 / 12 s [95% CI]",
        " / ".join(cl), "–", "–", "–", "–", "reference", f"FIN_S:{lines}")
    add("2", "Constant velocity (reference)", "S4 realism simulator", "det.",
        "closed-loop contact <0.2 / <0.4 m @8 s (%); mean speed @8 s (m/s)",
        f"{p1(c20[0])} / {p1(c40[0])}; {m3(sp[0])}", "real: see row 8", "–", "–", "–", "reference", f"FIN_S:{l20}", tex_row=False)
    # --- 3. fine-tuned encoder L5 vs L4
    L4, L5 = "L4 + GRU decoder (deterministic), frozen encoder", "L5 + fine-tuned encoder"
    for met, mlab in (("ss_ade@12", "ss ADE 4.8 s (m)"), ("ss_fde@12", "ss FDE 4.8 s (m)")):
        v, l1 = abl(L5, met, T, "L5", mlab)
        c, l2 = abl(L4, met, T, "L4", mlab)
        p = ladder("L5 vs L4", "ade@4.8" if "ade" in met else "fde@4.8", T, "L5 − L4", mlab)
        add("3", "+ Fine-tuned encoder [L5 vs L4]", "S1", "3", mlab, v, c, p["diff"], p["ci"] + " [computed]",
            f"{p['seeds']} ({p['seed_ci']})", p["verdict"], f"ABL_S:{l1},{l2}; LAD_P:{','.join(map(str, p['lines']))}")
    # --- 4. large-scale pretraining: B vs LOSO from scratch
    ln, d = ts("B vs LOSO from scratch (seeds 0-2 vs 1-3)", "ade@4.8")
    bv, bl = per_fold_seed_stats("ep_loso", {"1", "2", "3"})
    sv, sl = per_fold_seed_stats("ep_scratch", {"0", "1", "2"})
    assert abs(statistics.mean(bv) - float(d["ade@4.8_a"])) < 1e-6 and abs(statistics.mean(sv) - float(d["ade@4.8_b"])) < 1e-6
    bf, _ = per_fold_seed_stats("ep_loso", {"1", "2", "3"}, "fde@4.8")
    sf, _ = per_fold_seed_stats("ep_scratch", {"0", "1", "2"}, "fde@4.8")
    for met, var, ref in (("ade@4.8", ms(bv), ms(sv)), ("fde@4.8", ms(bf), ms(sf))):
        diff, ci = d3(d[f"{met}_diff"]), ci3(d[f"{met}_lo"], d[f"{met}_hi"])
        log(T, "B − scratch", met, f"{diff} {ci}", "PROT_TS", ln)
        log(T, "B / scratch", met, f"{var} / {ref}", "PROT_PF", f"{bl};{sl}")
        add("4", "+ Large-scale human-human pretraining (STEPS, PTDPES, MADRAS, Grand Central) [protocol B vs LOSO from scratch]",
            "S2 (B seeds 1-3; scratch seeds 0-2)", "3 vs 3", f"ss {met.split('@')[0].upper()} 4.8 s (m)", var, ref, diff, ci,
            "n/a (seeds not matched; CI pools seeds)", "sig. (pooled CI excl. 0; per-seed sign n/a)",
            f"PROT_TS:{ln}; PROT_PF:{bl},{sl}")
    # 4-seed B for reference
    l4, m4, s4, n4 = primary("ep_loso", "ade@4.8")
    log(T, "B (4 seeds)", "ss ADE 4.8", f"{m3(m4)} ± {m3(s4)}", "PROT_P", l4)
    # --- 5. node motion features (diversity, base vs nf)
    for met, mlab in (("ss_ade@12", "ss ADE 4.8 s (m)"), ("ss_fde@12", "ss FDE 4.8 s (m)")):
        v, l1 = div_s("No node features (E3nf)", met, T, "nf", mlab)
        c, l2 = div_s("Deterministic GRU (base)", met, T, "det base", mlab)
        p = div_p("No node features (E3nf)", "Deterministic GRU (base)", met, T, "nf − base", mlab)
        add("5", "− Node motion features [S3 det. base without vs with]", "S3 open loop (det. GRU base)", "3", mlab, v, c,
            p["diff"], p["ci"], p["seeds"], p["verdict"], f"DIV_S:{l1},{l2}; DIV_P:{p['line']}")
    # --- 6a. CVAE vs deterministic, open loop
    for row, lab in (("CVAE KL 0.08 (B', 60 ep)", "CVAE KL 0.08 (= B', 60-ep stage A)"), ("CVAE KL 0.03", "CVAE KL 0.03")):
        v, l1 = div_s(row, "ss_ade@12", T, lab, "ss ADE 4.8")
        c, l2 = div_s("Deterministic GRU (base)", "ss_ade@12", T, "det", "ss ADE 4.8")
        p = div_p(row, "Deterministic GRU (base)", "ss_ade@12", T, lab + " − det", "ss ADE 4.8")
        add("6a", f"Decoder: {lab} vs deterministic, open loop", "S3 open loop", "3", "ss ADE 4.8 s (m)", v, c,
            p["diff"], p["ci"], p["seeds"], p["verdict"], f"DIV_S:{l1},{l2}; DIV_P:{p['line']}")
    # --- 6b. CVAE 0.03 + RFT vs det + RFT, closed loop
    lr = find_line("DIV_R", "At 12 s the pooled CIs exclude 0 but the seeds disagree")
    for h, hl in (("4.8", "4.8"), ("8.0", "8"), ("12.0", "12")):
        v, dv, l1 = fam("stars_div_cvae03", "ade", h, T, "CVAE0.03+RFT", f"ADE {hl}")
        c, dc, l2 = fam("stars_div_det", "ade", h, T, "det+RFT", f"ADE {hl}")
        dd, ddd, l3 = fam("stars_div_cvae03 - stars_div_det", "ade", h, T, "CVAE − det", f"ADE {hl}")
        seeds = " ".join(f"{float(a) - float(b):+.3f}" for a, b in zip(dv["per_seed"].split(), dc["per_seed"].split()))
        same = all(float(x) < 0 for x in seeds.split()) or all(float(x) > 0 for x in seeds.split())
        verdict = "sig. (pooled CI excl. 0, seeds agree)" if excl(ddd["lo"], ddd["hi"]) and same else "n.s. (seeds disagree)"
        add("6b", "Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop", "S3 closed loop", "3",
            f"closed-loop ADE {hl} s (m) [95% CI]", v, c, dd.split(" [")[0], "[" + dd.split(" [")[1],
            seeds + " (from 3dp per-seed values)", verdict, f"DIV_F:{l1},{l2},{l3}; DIV_R:{lr}")
    for metric, mlab in (("contact20", "contact <0.2 m @8 s (%, groups excl.)"), ("agent_collision", "agents in collision ≤0.4 m @8 s (%, groups incl.)")):
        v, dv, l1 = fam("stars_div_cvae03", metric, "8.0", T, "CVAE", mlab, pct=True)
        c, dc, l2 = fam("stars_div_det", metric, "8.0", T, "det", mlab, pct=True)
        dd, ddd, l3 = fam("stars_div_cvae03 - stars_div_det", metric, "8.0", T, "CVAE − det", mlab, pct=True)
        add("6b", "Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop", "S3 closed loop", "3", mlab, v, c,
            dd.split(" [")[0] + " pts", "[" + dd.split(" [")[1], "per-seed n/a in source",
            "sig. (pooled CI)" if excl(ddd["lo"], ddd["hi"]) else "n.s.", f"DIV_F:{l1},{l2},{l3}")
    # --- 7. RFT (A+RFT vs A, B+RFT vs B)
    for a, b, lab in (("stars_ep_zs_rft_os1", "stars_ep_zs_os1", "A+RFT vs A"), ("stars_ep_loso_rft_os1", "stars_ep_loso_os1", "B+RFT vs B")):
        for h, hl in (("4.8", "4.8"), ("8.0", "8"), ("12.0", "12")):
            v, l1, n = fin_ms(a, f"ade{hl}", T, lab.split(" vs")[0])
            c, l2, _ = fin_ms(b, f"ade{hl}", T, lab.split("vs ")[1])
            p = finp(a, b, "ade", h, T, lab)
            add("7", f"+ Closed-loop rollout fine-tuning (RFT) [{lab}]", "S4", str(n), f"closed-loop ADE {hl} s (m)", v, c,
                p["diff"], "per-seed CIs only →",
                f"{p['seeds']} ({p['seed_ci']})", p["verdict"], f"FIN_S:{l1};{l2}; FIN_P:{p['line']}")
        v, l1, n = fin_ms(a, "speed_mean", T, lab + " speed")
        c, l2, _ = fin_ms(b, "speed_mean", T, lab + " speed")
        g, lg, _ = fin_ms("ground_truth", "speed_mean", T, "real speed")
        add("7", f"+ RFT [{lab}]: speed drift", "S4", str(n), "mean speed @8 s (m/s); real = " + g.split(" ±")[0], v, c,
            "n/a", "CI n/a (no CI for speed in source)", "–", "descriptive", f"FIN_S:{l1};{l2};{lg}")
    # --- 8. soft-ORCA filter
    g20, lg, _ = fin_ms("ground_truth", "contact20", T, "real", pct=True)
    g40, _, _ = fin_ms("ground_truth", "contact40", T, "real", pct=True)
    for a, b, lab in (("hyb_orcas_ep_zs_rft", "stars_ep_zs_rft_os1", "A+RFT + soft ORCA vs A+RFT"),
                      ("hyb_orcas_ep_loso_rft", "stars_ep_loso_rft_os1", "B+RFT + soft ORCA vs B+RFT")):
        for h, hl in (("4.8", "4.8"), ("8.0", "8"), ("12.0", "12")):
            v, l1, n = fin_ms(a, f"ade{hl}", T, lab.split(" vs")[0])
            c, l2, _ = fin_ms(b, f"ade{hl}", T, lab.split("vs ")[1])
            p = finp(a, b, "ade", h, T, lab)
            add("8", f"+ Soft-ORCA execution filter [{lab}]", "S4", str(n), f"closed-loop ADE {hl} s (m)", v, c, p["diff"],
                "per-seed CIs only →", f"{p['seeds']} ({p['seed_ci']})", p["verdict"], f"FIN_S:{l1};{l2}; FIN_P:{p['line']}")
        for metric, real in (("contact20", g20), ("contact40", g40)):
            v, l1, n = fin_ms(a, metric, T, lab.split(" vs")[0], pct=True)
            c, l2, _ = fin_ms(b, metric, T, lab.split("vs ")[1], pct=True)
            p = finp(a, b, metric, "8.0", T, lab, pct=True)
            add("8", f"+ Soft-ORCA execution filter [{lab}]", "S4", str(n),
                f"contact <{RAD[metric]} m @8 s (%); real = {real.split(' ±')[0]}", v, c, p["diff"] + " pts",
                "per-seed CIs only →", f"{p['seeds']} ({p['seed_ci']})", p["verdict"], f"FIN_S:{l1};{l2};{lg}; FIN_P:{p['line']}")
    notes = f"""
**Studies (rows from different studies/bases are NOT strictly comparable; compare each Δ only with its own reference):**
- **S1** = {STUDY['ABL']}; `stars-ablation/results/stars_ablation_2026-11-18`. Open loop, ETH/UCY LOSO, 4.8 s.
- **S2** = {STUDY['PROT']}; `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18`.
- **S3** = diversity study, `stars-diversity/results/stars_diversity_2026-11-23`: open loop = {STUDY['DIVO']}; closed loop = {STUDY['DIVC']}.
- **S4** = {STUDY['FIN']}; `stars-final/results/stars_final_2026-11-24`.

**Metrics.** ss = single-sample ADE/FDE (one random sample, averaged over K = 20 draws; = the plain error for deterministic
models), 5-fold (scene) mean of per-agent micro averages; values are mean ± sd over seeds (sd: sample sd over seeds).
Closed loop: ETH/UCY realism simulator, 549 windows, micro ADE over scored agents; contacts = share of scored agents within
0.2 / 0.4 m (strict <) of another simulated agent at some step up to 8 s, pairs that walk as an observed group excluded;
"agents in collision" (S3 only) = within ≤ 0.4 m centre distance, groups NOT excluded. Real recordings: contact 1.2% / 15.6%.

**CIs.** Paired 95% block-bootstrap (blocks of 50 consecutive window starts, i.e. 20 s, of one recording; 2000 reps;
same blocks for both sides). S1/S2/S3-open: each side = per-agent mean over its seeds ("pooled"); per-seed differences
listed separately. S1 CIs did not exist in the ladder results: **[computed]** here from the saved ladder predictions with
the unchanged `forecast_bench.protocol.paired` (stars-final worktree, CPU) — see `scripts/compute_missing.py`,
`computed/ladder_paired.csv`. S4 (stars_final) has **per-seed CIs only, no pooled CI**: Δ = mean of the 3 per-seed
differences; per-seed CIs shown. Claim rule: pooled CI excludes 0 and per-seed signs agree (S4: CI excludes 0 in each seed).
Row 6b closed-loop per-seed differences are recomputed from the 3-decimal per-seed values printed in `family.csv`
(the source has no per-seed difference column); the 12 s seed disagreement matches `DIV_R` (README) text.

**Row 4.** B seeds 1–3 vs scratch seeds 0–2 (not seed-matched); B over its 4 seeds (42, 1, 2, 3) is
{m3(m4)} ± {m3(s4)} (`primary.csv` line {l4}). sd for the 1–3 / 0–2 subsets recomputed from `primary_per_fold.csv`.
**Row 7** speeds: no CI exists for mean speed. **Row 8** A+RFT + soft ORCA: the 4.8 s ADE CI excludes 0 (+) in seeds 1 and 3
but not seed 2 → n.s. under the rule.
"""
    write_md("table1_core_ablation", "Table 1. Core ablation (ETH/UCY LOSO; absolute values and Δ vs reference)", hdr, B, notes)
    write_tex("table1_core_ablation",
              r"Core ablation on ETH/UCY (leave-one-scene-out). Each row compares a variant with its own reference within one "
              r"study (S1--S4, see notes); rows from different studies use different bases and are not strictly comparable. "
              r"$\Delta$ = variant $-$ reference; 95\% paired block-bootstrap CI (S4: per-seed CIs only, see md). "
              r"ss = single-sample (1 of 20 samples); open loop at 4.8\,s; closed loop in the realism simulator.",
              "tab:core_ablation", ["#", "Change", "Study", "n", "Metric", "Variant", "Ref.", "Δ", "95% CI", "Verdict"],
              [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8].replace(" [computed]", "*").replace("per-seed CIs only →", "per seed (md)").replace("CI n/a (no CI for speed in source)", "n/a"), r[9]] for r in tex],
              r"c p{3.2cm} c c p{2.0cm} p{1.6cm} p{1.6cm} c p{1.7cm} p{1.6cm}",
              notes="S1: ablation ladder (ETH/UCY-only decoder on SSL encoder). S2: protocol study (4-dataset pretraining; "
                    "B = LOSO fine-tuned). S3: diversity study (SSL encoder, 20-epoch stage A). S4: stars_final closed loop "
                    "(S2 models + RFT). * CI computed here from saved predictions. Full table with per-seed values and sources: "
                    "table1_core_ablation.md.")
    return B


# ================================================================== APPENDIX TABLE

def appendix():
    T = "T1A"
    hdr = ["Comparison (a − b)", "Source study / base", "n", "Setting", "Metric", "a", "b", "Δ", "95% CI", "Per-seed Δ", "Verdict", "Sources"]
    B = []

    def add(*r):
        B.append(list(r))

    # SSL init vs E2E: A'/A, B'/B
    for comp, lab, n in (("A' vs A (seeds 1-3)", "A' (SSL-init) − A (end-to-end), zero-shot", "3"),
                         ("B' vs B (seeds 1-3)", "B' (SSL-init) − B (end-to-end), LOSO", "3"),
                         ("A' frozen vs A (seed 1)", "A' frozen SSL encoder − A", "1")):
        ln, d = ts(comp, "")
        for met in ("ade@1.2", "ade@4.8", "fde@4.8", "nll@4.8"):
            f = m3 if met != "nll@4.8" else (lambda x: f"{float(x):.2f}")
            fd = d3 if met != "nll@4.8" else (lambda x: f"{float(x):+.2f}")
            ci = f"[{fd(d[met + '_lo'])}, {fd(d[met + '_hi'])}]"
            log(T, lab, met, f"{fd(d[met + '_diff'])} {ci}", "PROT_TS", ln)
            add(lab, "S2", n, "open loop", ("ss " + met.split("@")[0].upper() if "nll" not in met else "KDE NLL") + f" {met.split('@')[1]} s",
                f(d[met + "_a"]), f(d[met + "_b"]), fd(d[met + "_diff"]), ci,
                "see PROT_TSMD" if n == "3" else "1 seed", ("CI excl. 0" if excl(d[met + "_lo"], d[met + "_hi"]) else "n.s.") + ("; seeds: see two_stage.md" if n == "3" else " (n=1)"),
                f"PROT_TS:{ln}")
    # GRU vs linear head
    for met in ("ss_ade@12", "ss_fde@12"):
        a, l1 = div_s("Linear head (STARS probe), fine-tuned encoder", met, T, "linear", met)
        b, l2 = div_s("Deterministic GRU (base)", met, T, "GRU", met)
        p = div_p("Linear head (STARS probe), fine-tuned encoder", "Deterministic GRU (base)", met, T, "linear − GRU", met)
        add("Linear head (original STARS) − GRU head", "S3 open loop", "3", "open loop", met.replace("ss_ade@12", "ss ADE 4.8 s").replace("ss_fde@12", "ss FDE 4.8 s"), a, b,
            p["diff"], p["ci"], p["seeds"], p["verdict"], f"DIV_S:{l1},{l2}; DIV_P:{p['line']}")
    for comp in ("L4 vs L3",):
        a, l1 = abl("L4 + GRU decoder (deterministic), frozen encoder", "ss_ade@12", T, "L4", "ss ADE 4.8")
        b, l2 = abl("L3 + multi-agent linear head (one graph per window)", "ss_ade@12", T, "L3", "ss ADE 4.8")
        p = ladder(comp, "ade@4.8", T, "L4 − L3", "ss ADE 4.8")
        add("GRU head [L4] − linear head [L3] (frozen encoder)", "S1", "3", "open loop", "ss ADE 4.8 s", a, b, p["diff"],
            p["ci"] + " [computed]", p["seeds"], p["verdict"], f"ABL_S:{l1},{l2}; LAD_P:{p['lines'][0]}")
    # other ladder steps (computed)
    for comp, la, lb, lab in (("L1 vs L0", "L1 + node motion features", "L0 original STARS: frozen SSL encoder, linear probe, single target", "+ node motion features, frozen enc. [L1 − L0]"),
                              ("L5 vs L5scratch", "L5 + fine-tuned encoder", "L5 control: same model from scratch (no pretraining)", "SSL-pretrained − scratch encoder [L5 − L5 scratch]"),
                              ("L6 vs L5", "L6 + CVAE decoder (K=20, KL 0.5)", "L5 + fine-tuned encoder", "CVAE KL 0.5 − deterministic [L6 − L5]")):
        a, l1 = abl(la, "ss_ade@12", T, la, "ss ADE 4.8")
        b, l2 = abl(lb, "ss_ade@12", T, lb, "ss ADE 4.8")
        p = ladder(comp, "ade@4.8", T, lab, "ss ADE 4.8")
        add(lab, "S1", "3", "open loop", "ss ADE 4.8 s", a, b, p["diff"], p["ci"] + " [computed]", p["seeds"], p["verdict"],
            f"ABL_S:{l1},{l2}; LAD_P:{p['lines'][0]}")
    # diversity: MH, ensemble, MoE, bagging (open loop)
    for row, lab, n in (("Multi-hypothesis K=6", "Multi-hypothesis K=6 − det.", "3"), ("Deep ensemble M=5", "Deep ensemble M=5 − det.", "3"),
                        ("Mixture of experts (4 datasets)", "Mixture of experts − det.", "3"), ("Bagged ensemble M=5 (65%)", "Bagged ensemble M=5 − det.", "1")):
        a, l1 = div_s(row, "ss_ade@12", T, row, "ss ADE 4.8")
        b, l2 = div_s("Deterministic GRU (base)", "ss_ade@12", T, "det", "ss ADE 4.8")
        p = div_p(row, "Deterministic GRU (base)", "ss_ade@12", T, lab, "ss ADE 4.8")
        add(lab, "S3 open loop", n, "open loop", "ss ADE 4.8 s", a, b, p["diff"], p["ci"], p["seeds"],
            p["verdict"] + (" (n=1)" if n == "1" else ""), f"DIV_S:{l1},{l2}; DIV_P:{p['line']}")
    # diversity closed loop: MH, ensemble vs det (+RFT)
    for fa, lab in (("stars_div_mh", "Multi-hypothesis + RFT − det. + RFT"), ("stars_div_ens", "Deep ensemble + RFT − det. + RFT")):
        for h in ("4.8", "8.0", "12.0"):
            v, dv, l1 = fam(fa, "ade", h, T, lab, f"ADE {h}")
            c, dc, l2 = fam("stars_div_det", "ade", h, T, "det", f"ADE {h}")
            dd, ddd, l3 = fam(f"{fa} - stars_div_det", "ade", h, T, lab, f"ADE {h}")
            seeds = " ".join(f"{float(a) - float(b):+.3f}" for a, b in zip(dv["per_seed"].split(), dc["per_seed"].split()))
            same = all(float(x) < 0 for x in seeds.split()) or all(float(x) > 0 for x in seeds.split())
            add(lab, "S3 closed loop", "3", "closed loop", f"ADE {h.rstrip('0').rstrip('.')} s", v.split(" [")[0], c.split(" [")[0],
                dd.split(" [")[0], "[" + dd.split(" [")[1], seeds, "sig." if excl(ddd["lo"], ddd["hi"]) and same else "n.s.",
                f"DIV_F:{l1},{l2},{l3}")
        v, _, l1 = fam(fa, "contact20", "8.0", T, lab, "contact20", pct=True)
        c, _, l2 = fam("stars_div_det", "contact20", "8.0", T, "det", "contact20", pct=True)
        dd, ddd, l3 = fam(f"{fa} - stars_div_det", "contact20", "8.0", T, lab, "contact20", pct=True)
        add(lab, "S3 closed loop", "3", "closed loop", "contact <0.2 m @8 s (%)", v.split(" [")[0], c.split(" [")[0],
            dd.split(" [")[0] + " pts", "[" + dd.split(" [")[1], "n/a", "CI excl. 0" if excl(ddd["lo"], ddd["hi"]) else "n.s.", f"DIV_F:{l1},{l2},{l3}")
    # MoE closed loop: not run
    add("Mixture of experts, closed loop", "S3", "–", "closed loop", "–", "n/a", "n/a", "n/a", "n/a", "n/a", "not run (no closed-loop MoE rollouts exist)", "DIV_R (closed-loop families: det, ens, MH, CVAE only)")
    # stars_final: ensemble vs CVAE 0.03 (no oversampling)
    for h in ("4.8", "8.0", "12.0"):
        p = finp("stars_div_ens_os1", "stars_div_cvae03_os1", "ade", h, T, "ens − CVAE")
        a, l1, _ = fin_ms("stars_div_ens_os1", f"ade{h.rstrip('0').rstrip('.')}", T, "ens")
        b, l2, _ = fin_ms("stars_div_cvae03_os1", f"ade{h.rstrip('0').rstrip('.')}", T, "cvae")
        add("Deep ensemble + RFT − CVAE 0.03 + RFT (no oversampling)", "S4 (S3 models)", "3", "closed loop", f"ADE {h.rstrip('0').rstrip('.')} s",
            a, b, p["diff"], "per-seed only: " + p["seed_ci"], p["seeds"], p["verdict"], f"FIN_S:{l1};{l2}; FIN_P:{p['line']}")
    # CV blend (closed loop only; open loop n/a)
    for a_, b_, lab in (("hyb_blend_ep_zs_rft", "stars_ep_zs_rft_os1", "A+RFT + CV blend − A+RFT"),
                        ("hyb_blend_ep_loso_rft", "stars_ep_loso_rft_os1", "B+RFT + CV blend − B+RFT"),
                        ("hyb_blend_ep_zs_rft", "cv", "A+RFT + CV blend − CV"), ("hyb_blend_ep_loso_rft", "cv", "B+RFT + CV blend − CV")):
        for h in ("4.8", "8.0", "12.0"):
            hh = h.rstrip("0").rstrip(".")
            p = finp(a_, b_, "ade", h, T, lab)
            a, l1, _ = fin_ms(a_, f"ade{hh}", T, lab)
            b, l2, _ = fin_ms(b_, f"ade{hh}", T, lab)
            add(lab, "S4", "3", "closed loop", f"ADE {hh} s", a, b, p["diff"], "per-seed only: " + p["seed_ci"], p["seeds"], p["verdict"],
                f"FIN_S:{l1};{l2}; FIN_P:{p['line']}")
        for metric in ("contact20", "contact40"):
            p = finp(a_, b_, metric, "8.0", T, lab, pct=True)
            a, l1, _ = fin_ms(a_, metric, T, lab, pct=True)
            b, l2, _ = fin_ms(b_, metric, T, lab, pct=True)
            add(lab, "S4", "3", "closed loop", f"contact <{RAD[metric]} m @8 s (%)", a, b, p["diff"] + " pts",
                "per-seed only: " + p["seed_ci"], p["seeds"], p["verdict"], f"FIN_S:{l1};{l2}; FIN_P:{p['line']}")
    add("CV blend, open loop", "–", "–", "open loop", "–", "n/a", "n/a", "n/a", "n/a", "n/a", "not applicable (closed-loop executor only)", "–")
    # diffusion (STEPS-only base, n = 1)
    for comp, lab in (("per-agent diffusion vs CVAE (STEPS-only, n=1)", "Per-agent diffusion − CVAE (STEPS-only base)"),
                      ("joint diffusion vs CVAE (STEPS-only, n=1)", "Joint diffusion − CVAE (STEPS-only base)")):
        ln, d = find("DIFF_P", {"comparison": comp})
        for met in ("ade@4.8", "fde@4.8"):
            log(T, lab, met, f"{d3(d[met + '_diff'])} {ci3(d[met + '_lo'], d[met + '_hi'])}", "DIFF_P", ln)
            add(lab, "STEPS-only base (cvae_kl01_finetune lineage), zero-shot on ETH/UCY", "1", "open loop", f"ss {met.split('@')[0].upper()} {met.split('@')[1]} s",
                m3(d[met + "_a"]), m3(d[met + "_b"]), d3(d[met + "_diff"]), ci3(d[met + "_lo"], d[met + "_hi"]) + " [computed]", "n=1",
                ("CI excl. 0" if excl(d[met + "_lo"], d[met + "_hi"]) else "n.s.") + " (n=1)", f"DIFF_P:{ln}")
    for meth, lab in (("stars_steps_diffusion", "Per-agent diffusion vs CVAE (STEPS-only base)"), ("stars_steps_joint_diffusion", "Joint diffusion vs CVAE (STEPS-only base)")):
        for h in ("4.8", "8.0", "12.0"):
            la, da = find("IMPR_AGG", {"method": meth, "horizon_s": h, "level": "micro", "metric": "ade"})
            lb, db = find("IMPR_AGG", {"method": "stars_steps", "horizon_s": h, "level": "micro", "metric": "ade"})
            a = f"{m3(da['value'])} {ci3(da['ci_low'], da['ci_high'], False)}"
            b = f"{m3(db['value'])} {ci3(db['ci_low'], db['ci_high'], False)}"
            log(T, lab, f"closed ADE {h}", f"{a} vs {b}", "IMPR_AGG", f"{la},{lb}")
            add(lab, "STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts", "1", "closed loop",
                f"ADE {h.rstrip('0').rstrip('.')} s [abs. 95% CI]", a, b, d3(float(da["value"]) - float(db["value"])),
                "paired CI n/a (source pairs only vs CV); absolute CIs do not overlap" if float(da["ci_low"]) > float(db["ci_high"]) else "paired CI n/a",
                "n=1", "worse (n=1, non-overlapping abs. CIs)" if float(da["ci_low"]) > float(db["ci_high"]) else "n/a", f"IMPR_AGG:{la},{lb}")
    notes = """
Δ = a − b. Studies as in Table 1 (S1 ladder, S2 protocol, S3 diversity, S4 stars_final); the diffusion rows use a fourth,
older base (STEPS-only STARS-MA, `cvae_kl01_finetune` lineage, n = 1), so they are comparable only with their own
STEPS-only CVAE row. Open-loop Δ of the closed-loop rows' Δ in S3 closed loop is Δ of the pooled point estimates
with the pooled paired CI from `family.csv`; per-seed differences from its 3-decimal per-seed values.
S2 per-seed differences for A'/A and B'/B are in `two_stage.md` (A' − A ss ADE 4.8 s: −0.011, −0.021, +0.004 → n.s. by
the claim rule although the pooled CI excludes 0; 1.2 s: −0.005, −0.005, −0.002 → sig.; KDE NLL 3/3 lower).
KDE NLL in S2 uses +1e-8 m² jitter. [computed] = CI computed here from saved predictions with `protocol.paired`.
Diffusion closed-loop rows: the source has paired CIs only against CV, so only absolute CIs are given.
"""
    write_md("table1_appendix", "Appendix to Table 1. Further design choices (open and closed loop where available)", hdr, B, notes)
    write_tex("table1_appendix",
              r"Further design choices. $\Delta$ = a $-$ b with 95\% paired block-bootstrap CI (S4: per-seed CIs only). "
              r"Rows from different studies (S1--S4, STEPS-only diffusion base) are not strictly comparable. Sources: table1\_appendix.md.",
              "tab:appendix_design", ["a − b", "Study", "n", "Setting", "Metric", "a", "b", "Δ", "95% CI", "Verdict"],
              [[r[0], r[1].split(" (")[0][:28], r[2], r[3], r[4], r[5].split(" [")[0], r[6].split(" [")[0], r[7],
                r[8].replace(" [computed]", "*").replace("per-seed only: ", "per seed: ").replace("paired CI n/a (source pairs only vs CV); absolute CIs do not overlap", "abs. CIs disjoint"), r[10].split(";")[0].split(" (")[0]] for r in B],
              r"p{3.6cm} p{1.6cm} c p{1.0cm} p{1.6cm} p{1.4cm} p{1.4cm} c p{2.8cm} p{1.8cm}")
    return B


# ================================================================== TABLE 2

def table2():
    T = "T2"
    spec = [("Social-GAN (official ckpt)", "sgan_official"), ("Trajectron++ (official ckpt, observed-only inputs)", "trajectron_official"),
            ("AgentFormer (official ckpt)", "agentformer_official"), ("SocialVAE (official ckpt)", "socialvae_official"),
            ("MoFlow (official ckpt)", "moflow_official"), ("Constant velocity", "cv"),
            ("STREAM (ours) = protocol B: A + LOSO fine-tune, 4 seeds", "ep_loso"),
            ("STREAM zero-shot = protocol A (no ETH/UCY data), 4 seeds", "ep_zs")]
    hdr = ["Method", "n", "1-sample ADE [95% CI]", "1-sample FDE [95% CI]", "minADE20 [CI]", "minFDE20 [CI]",
           "scene best-of-20 ADE [CI]", "scene best-of-20 FDE [CI]", "contact <0.2 m (%) [CI]", "contact <0.4 m (%) [CI]",
           "col. <0.2 m, groups incl. (%)", "Sources"]
    B, TX = [], []
    for name, m in spec:
        ln, d = find("PROT_CI", {"method": m})
        n = d["seeds"]
        cells = []
        for k in ("mean_ade", "mean_fde", "min_ade", "min_fde", "min_joint_ade", "min_joint_fde"):
            c = f"{m3(d[k])} {ci3(d[k + '_lo'], d[k + '_hi'], False)}"
            if n != "1":
                c += f" (seed sd {m3(d[k + '_seed_sd'])})"
            cells.append(c)
            log(T, name, k, c, "PROT_CI", ln)
        for k in ("contact20", "contact40"):
            c = f"{p1(d[k])} {cip(d[k + '_lo'], d[k + '_hi'], False)}"
            cells.append(c)
            log(T, name, k, c, "PROT_CI", ln)
        lp, cm, cs, _ = primary(m, "col20@4.8")
        _, am, _, _ = primary(m, "ade@4.8")
        assert abs(float(am) - float(d["mean_ade"])) < 1e-6, (m, am, d["mean_ade"])
        col = p1(cm) + (f" ± {p1(cs)}" if cs else "")
        log(T, name, "col20 groups incl.", col, "PROT_P", lp)
        B.append([name, n, *cells, col, f"PROT_CI:{ln}; PROT_P:{lp}"])
        TX.append([{"ep_loso": "STREAM (ours, B)", "ep_zs": "STREAM zero-shot (A)", "trajectron_official": "Trajectron++ (obs.-only)"}.get(m, name.split(" (")[0]),
                   "det." if m == "cv" else n,
                   f"{m3(d['mean_ade'])}/{m3(d['mean_fde'])}", f"{m3(d['min_ade'])}/{m3(d['min_fde'])}",
                   f"{m3(d['min_joint_ade'])}/{m3(d['min_joint_fde'])}", f"{p1(d['contact20'])} / {p1(d['contact40'])}", p1(cm)])
    lg, g = find("GT_C", {"fold": "5-fold mean"})
    lp, gm, _, _ = primary("ground_truth", "col20@4.8")
    log(T, "Ground truth", "contact20/40 (protocol def.)", f"{p1(g['contact20'])} / {p1(g['contact40'])}", "GT_C", lg)
    log(T, "Ground truth", "col20 groups incl.", p1(gm), "PROT_P", lp)
    B.append(["Ground truth (recorded futures)", "–", "–", "–", "–", "–", "–", "–", f"{p1(g['contact20'])} [computed]",
              f"{p1(g['contact40'])} [computed]", p1(gm), f"GT_C:{lg}; PROT_P:{lp}"])
    TX.append(["Ground truth", "–", "–", "–", "–", f"{p1(g['contact20'])} / {p1(g['contact40'])}", p1(gm)])
    # paired vs baselines
    P = []
    for a, alab in (("ep_loso", "STREAM (B)"), ("ep_zs", "STREAM zero-shot (A)")):
        for b, blab in (("socialvae_official", "SocialVAE"), ("moflow_official", "MoFlow"), ("agentformer_official", "AgentFormer"),
                        ("trajectron_official", "Trajectron++"), ("sgan_official", "Social-GAN"), ("cv", "CV")):
            ln, d = find("PROT_CIP", {"a": a, "b": b})
            cells = []
            for k in ("mean_ade", "mean_fde", "min_ade", "min_fde", "min_joint_ade", "min_joint_fde"):
                cells.append(f"{d3(d[k])} {ci3(d[k + '_lo'], d[k + '_hi'])}" + ("*" if excl(d[k + "_lo"], d[k + "_hi"]) else ""))
            for k in ("contact20", "contact40"):
                cells.append(f"{dp1(d[k])} {cip(d[k + '_lo'], d[k + '_hi'])}" + ("*" if excl(d[k + "_lo"], d[k + "_hi"]) else ""))
            log(T + "p", f"{alab} − {blab}", "all", " | ".join(cells), "PROT_CIP", ln)
            P.append([f"{alab} − {blab}", *cells, f"PROT_CIP:{ln}"])
    notes = """
**Setting.** ETH/UCY leave-one-scene-out with the standard Social-GAN/SocialVAE `test` files (scored agents 364 / 1197 /
24334 / 2356 / 5910), 8 observed / 12 predicted steps at 0.4 s (4.8 s horizon), K = 20 samples, 5-fold (scene) mean.
Baselines: one released official checkpoint per fold (n = 1); Trajectron++ run with observed-only inputs (its published
numbers use future-leaking preprocessing; `forecasting_2026-11-19_ethucy_protocol/report.md`). STREAM = protocol B
(STARS-MA pretrained on STEPS, PTDPES, MADRAS, Grand Central, then LOSO fine-tuned per fold), 4 pretraining seeds
(42, 1, 2, 3); zero-shot A = the same pretrained models without any ETH/UCY data. For seed-replicated rows the CI is over
test windows of the per-agent mean over seeds; seed sd listed separately.

**Metrics.** 1-sample ADE/FDE = error of one random sample, averaged over the 20 draws. minADE20/minFDE20 = per-agent best
of 20. Scene best-of-20 = minJointADE/FDE: one sample index for all agents of a window, the best window-mean of 20.
**Contact (Table-2 definition, `protocol.per_agent`):** per (scored agent, sample): closest approach to any other scored
agent of the same window in the same sample over the 12 predicted steps (4.8 s) < 0.2 / < 0.4 m; pairs that walk as an
observed group are **excluded**; agents alone in their window skipped; rate = share of (agent, sample) pairs, i.e. a
**per-agent** rate (not per pair). **"col. <0.2 m, groups incl."** = the agreed-protocol collision metric (`primary.csv`,
same but groups **not** excluded), mean ± sd over seeds. GT rows [computed] here with `protocol.per_agent` on the recorded
futures (= 0.2% / 3.3%, matching the benchmark headline); GT groups-incl. from `primary.csv`.

**Paired CIs** (`ci_paired.csv`, 95% block bootstrap, 2000 reps, blocks of 50 windows, 4-seed STREAM rows): see the
second table; * = CI excludes 0. Note: `two_stage_paired.csv` gives B − SocialVAE ss ADE −0.079 [−0.107, −0.048] with
seeds 1–3; the 4-seed value here is from `ci_paired.csv`.
"""
    body = B + [["__group__", "Paired differences (row − baseline), 95% CI; columns in order: 1-sample ADE, 1-sample FDE, minADE20, minFDE20, scene ADE, scene FDE, contact <0.2 (pts), contact <0.4 (pts); * = CI excludes 0"]]
    for r in P:
        body.append([r[0], "", *r[1:9], "", r[9]])
    write_md("table2_published_open_loop", "Table 2. Open-loop ETH/UCY LOSO vs published forecasters (official checkpoints)", hdr, body, notes)
    write_tex("table2_published_open_loop",
              r"Open-loop forecasting on ETH/UCY (leave-one-scene-out, 4.8\,s, 5-fold mean; official checkpoints, one per fold). "
              r"1-sample = one random sample (mean over 20 draws); minADE/FDE$_{20}$ = per-agent best of 20; scene = one sample "
              r"index for all agents (minJoint). Contact: share of (agent, sample) pairs within 0.2 / 0.4\,m of another predicted "
              r"agent over 4.8\,s, observed walking groups excluded; Col.: 0.2\,m, groups included. STREAM = protocol B (4 seeds); "
              r"zero-shot = protocol A (no ETH/UCY data). 95\% CIs and paired differences in table2\_published\_open\_loop.md.",
              "tab:published", ["Method", "n", "ADE/FDE (1 sample)", "minADE/FDE20", "scene ADE/FDE20", "Contact 0.2/0.4 (%)", "Col. 0.2 (%)"],
              TX, "l c c c c c c")
    s = open(os.path.join(TAB, "table2_published_open_loop.tex")).read().replace("minADE/FDE20", "minADE/FDE$_{20}$").replace("scene ADE/FDE20", "scene ADE/FDE$_{20}$")
    open(os.path.join(TAB, "table2_published_open_loop.tex"), "w").write(s)
    return B, P


def table2b():
    T = "T2b"
    spec = [("Ground truth (recorded)", "ground_truth"), ("Constant velocity", "cv"), ("SocialVAE (official) @1.6 s", "socialvae_official@4"),
            ("Trajectron++ (official, observed-only) @1.6 s", "trajectron_official@4"), ("AgentFormer (official) @1.6 s", "agentformer_official@4"),
            ("MoFlow (official) @1.6 s", "moflow_official@4"), ("Social-GAN (official) @1.6 s", "sgan_official@4"),
            ("STARS no-ETH/UCY (older, 5 ds incl. ATC) @1.6 s", "stars_noethucy@4"), ("STARS no-ETH/UCY, native 0.4 s loop", "stars_noethucy_native"),
            ("STARS LOO (open-loop FT only) @1.6 s", "stars_loo@4"), ("STARS LOO, native", "stars_loo_native"),
            ("STARS pooled, native [LEAK: hotel/univ/zara1]", "stars_pooled_native"), ("STARS STEPS-only, native", "stars_steps_native"),
            ("STARS no-ETH/UCY + oracle goal †, native", "stars_noethucy_goal_native")]
    hdr = ["Method", "agents in collision ≤0.4 m @20 s (%)", "@8 s (%)", "ADE 20 s (m)", "scored agents @20 s", "Source lines"]
    B = []
    pub = {}
    for name, m in spec:
        l20, d20 = find("BENCH_CL", {"method": m, "horizon_s": "20.0"})
        l8, d8 = find("BENCH_CL", {"method": m, "horizon_s": "8.0"})
        c20, c8 = p1(d20["collision_agent"]), p1(d8["collision_agent"])
        ade = "–" if m == "ground_truth" else m3(d20["ade"])
        log(T, name, "collision_agent@20", c20, "BENCH_CL", l20)
        log(T, name, "collision_agent@8", c8, "BENCH_CL", l8)
        B.append([name, c20, c8, ade, f"{float(d20['agents']):.0f}", f"BENCH_CL:{l20},{l8}"])
        if "official" in m:
            pub[name] = float(d20["collision_agent"])
    lo, hi = min(pub, key=pub.get), max(pub, key=pub.get)
    notes = f"""
**Check of "46–72% for rolled-out forecasters vs 33% for real pedestrians".** At 20 s the five official published
forecasters range from **{100 * pub[lo]:.1f}% ({lo.split(' (')[0]}) to {100 * pub[hi]:.1f}% ({hi.split(' (')[0]})**; ground truth 33.1%
(`closed_loop_metrics.csv`, rows above). So "46–72%" is correct after rounding (46.2 → 46, 71.7 → 72) **only for the five
published baselines** (SocialVAE 46.8, Trajectron++ 46.2, AgentFormer 66.0, MoFlow 50.0, Social-GAN 71.7); CV is 30.8%; the (older) non-privileged STARS rows
24.0–42.5% (STARS + oracle goal† 18.5%). The phrase originates in `stars-final/docs/results/forecasting_benchmark/README.md:104`.

**Definition** (`simplenavsim.realism.metrics.collisions`, `forecast_bench/report.py:257`): an agent is "in collision"
if its centre comes within **≤ 0.4 m (= 2 × 0.2 m body radius)** of any other *scored, simulated* agent at the same step,
at any step up to the horizon; **observed walking groups are NOT excluded**; rate = agents in collision / scored agents
(**per agent**), micro-averaged over the 5 scenes and the rollout seeds. Scored agents at 20 s = those whose recorded track
covers 20 s (438), so the population differs per horizon.

**Limitations.** Separate harness (`forecast_bench/closed_loop.py`, not the realism simulator of Table 1); windows every
10 s; **2 rollout seeds × 1 sample**, one checkpoint per method and fold (n = 1); **no CIs, no paired tests**; receding
horizon @1.6 s (predict 12 steps, execute 4) for all published methods — a protocol of ours, not theirs; groups not
excluded, so the real rate (33.1%) includes walking groups; the STARS rows are older models (5 training datasets
including ATC; LOO = open-loop fine-tune only), not STREAM A/B/RFT; the report's "MoFlow pending" sentence is stale
(MoFlow rows exist). Not comparable with Table 1 contacts (different radius semantics, group handling, windows).
"""
    write_md("table2b_closed_loop_20s_contacts", "Table 2b. Closed-loop 20 s collision check (secondary harness, n = 1, no CIs)", hdr, B, notes)
    write_tex("table2b_closed_loop_20s_contacts",
              r"Learned forecasters rolled out jointly in closed loop on ETH/UCY (secondary harness; 2 rollout seeds, one "
              r"checkpoint each, no CIs). Agents in collision: share of scored agents within 0.4\,m of another at some step "
              r"(groups not excluded).", "tab:cl20", hdr[:5], [r[:5] for r in B], "l c c c c", star=False)
    return pub


# ================================================================== main

def main():
    os.makedirs(TAB, exist_ok=True)
    table1()
    appendix()
    table2()
    table2b()
    with open(os.path.join(OUT, "provenance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "row", "column", "value", "source_file", "source_line"])
        w.writerows(PROV)
    print(f"wrote {len(PROV)} provenance entries")
    # export.md = template with the generated tables inlined
    tpl = open(os.path.join(OUT, "scripts", "export_template.md")).read()
    for name in ("table1_core_ablation", "table1_appendix", "table2_published_open_loop", "table2b_closed_loop_20s_contacts"):
        body = open(os.path.join(TAB, name + ".md")).read().split("\n", 2)[2]
        tpl = tpl.replace(f"<!--TABLE:{name}-->", body.strip())
    keys = "\n".join(f"| {k} | `{rel(k)}`{' (computed here)' if k in COMPUTED else ''} |" for k in SRC)
    tpl = tpl.replace("<!--SOURCEKEYS-->", "| Key | File |\n|---|---|\n" + keys)
    assert "<!--" not in tpl
    open(os.path.join(OUT, "export.md"), "w").write(tpl)


if __name__ == "__main__":
    main()
