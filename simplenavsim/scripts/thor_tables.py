"""Markdown tables for results/thor_magni_2026-12-09/README.md from thor_bench stats (stats.csv / paired.csv).

    python simplenavsim/scripts/thor_tables.py zeroshot > results/thor_magni_2026-12-09/tables.md
    python simplenavsim/scripts/thor_tables.py scaling > results/thor_magni_2026-12-09/scaling.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[2] / "results/thor_magni_2026-12-09"
CTL = ("", "_blind", "_mirror", "_shift")
ROWS = ["ground_truth", "cv", "sfm", "sfm_blind", "orca", "orca_blind"] + [f"{v}{c}" for v in ("stream_v2", "stream_goal") for c in CTL]
LABEL = {"ground_truth": "Real", "cv": "CV", "sfm": "SFM †", "sfm_blind": "SFM † robot-blind", "orca": "ORCA †",
         "orca_blind": "ORCA † robot-blind", "stream_v2": "STREAM † v2", "stream_goal": "STREAM †"}
for _v in ("stream_v2", "stream_goal"):
    for _c, _n in (("_blind", "robot-blind"), ("_mirror", "mirrored robot"), ("_shift", "time-shifted robot")):
        LABEL[_v + _c] = f"{LABEL[_v]} {_n}"


def label(r):
    m = re.fullmatch(r"run_thor_(ft|scr)_f(\d+)(_blind|_mirror|_shift)?", r)
    if m:
        return f"{'ft' if m.group(1) == 'ft' else 'scratch'} {int(m.group(2))}%" + {"_blind": " robot-blind", "_mirror": " mirrored",
                                                                                     "_shift": " time-shifted", None: ""}[m.group(3)]
    return LABEL.get(r, r)


def cell(r, d=3):
    return f"{r.value:.{d}f} [{r.ci_low:.{d}f}, {r.ci_high:.{d}f}]" if r is not None and pd.notna(r.value) else "-"


def get(st, row, h, sl, metric):
    f = st[(st.row == row) & ((st.horizon_s - h).abs() < 1e-6) & (st.slice == sl) & (st.metric == metric)]
    return f.iloc[0] if len(f) else None


def table(st, rows, cols, h, d=3):
    out = ["| Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in rows:
        if not (st.row == r).any():
            continue
        out.append(f"| {label(r)} | " + " | ".join(cell(get(st, r, h, sl, m), d) for _, sl, m in cols) + " |")
    agents = {c[0]: int(get(st, "ground_truth", h, c[1], "ade").agents) for c in cols if get(st, "ground_truth", h, c[1], "ade") is not None}
    return "\n".join(out) + "\n\nScored agents: " + ", ".join(f"{k} {v}" for k, v in agents.items()) + "\n"


def claim(f):
    lo, hi = f.ci_low.to_numpy(), f.ci_high.to_numpy()
    n = len(f)
    if n == 3:
        return "lower (all 3)" if (hi < 0).all() else "higher (all 3)" if (lo > 0).all() else "no"
    return "lower" if n == 1 and hi[0] < 0 else "higher" if n == 1 and lo[0] > 0 else "no"


def paired_table(pa, pairs, slices, metrics, h):
    out = ["| a - b | slice | metric | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        for sl in slices:
            for m in metrics:
                f = pa[(pa.a == a) & (pa.b == b) & (pa.slice == sl) & (pa.metric == m) & ((pa.horizon_s - h).abs() < 1e-6)]
                if f.empty:
                    continue
                f = f.sort_values("model_seed")
                cells = [f"{r.a_minus_b:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" for r in f.itertuples()]
                cells += ["-"] * (3 - len(cells))
                out.append(f"| {label(a)} - {label(b)} | {sl} | {m} | " + " | ".join(cells) + f" | {claim(f)} |")
    return "\n".join(out) + "\n"


SL = ["multi", "multi/moving", "multi/near3", "multi/near2", "multi/moving/near3", "multi/moving/near2"]


def zeroshot():
    p = print
    for s in ("moving_all", "moving_test", "stationary_all", "hri_all"):
        if not (RES / s / "stats.csv").exists():
            continue
        st, pa = pd.read_csv(RES / s / "stats.csv"), pd.read_csv(RES / s / "paired.csv")
        p(f"\n## Set `{s}`\n")
        for h in (8.0, 4.8):
            p(f"\n### ADE (m), {h:g} s\n")
            p(table(st, ROWS, [("all", "all", "ade"), ("moving robot", "multi/moving", "ade"), ("near < 3 m", "multi/near3", "ade"),
                               ("near < 2 m", "multi/near2", "ade"), ("moving & near < 3 m", "multi/moving/near3", "ade"),
                               ("sc3a", "multi/sc3a", "ade"), ("sc3b", "multi/sc3b", "ade")], h))
        for sl in ("multi", "multi/near3", "multi/moving/near2"):
            p(f"\n### Robot-response metrics, 8 s, slice `{sl}`\n")
            p("Min centre distance to the robot (m), its |pred - real| error, max lateral deviation (m), its error, overlap "
              "rate with the robot (centre distance < 0.7 m), FDE.\n")
            p(table(st, ROWS, [("clearance", sl, "clr_pred"), ("clearance err", sl, "clr_err"), ("lateral", sl, "lat_pred"),
                               ("lateral err", sl, "lat_err"), ("overlap", sl, "overlap"), ("FDE", sl, "fde")], 8.0))
        pairs = [(f"{v}", f"{v}{c}") for v in ("stream_v2", "stream_goal") for c in CTL[1:]] + \
                [(f"{v}{c}", f"{v}_blind") for v in ("stream_v2", "stream_goal") for c in ("_mirror", "_shift")] + \
                [("sfm", "sfm_blind"), ("orca", "orca_blind")]
        for h in (8.0, 4.8):
            p(f"\n### Paired: does seeing the robot change predictions? {h:g} s\n")
            p(paired_table(pa, pairs, SL, ["ade", "clr_pred", "clr_err", "lat_err", "overlap"], h))
        p("\n### Paired: model comparisons, 8 s\n")
        p(paired_table(pa, [("stream_v2", "stream_goal"), ("stream_v2", "sfm"), ("stream_v2", "orca"), ("stream_v2", "cv"),
                            ("stream_goal", "sfm"), ("sfm", "cv"), ("orca", "cv")], ["all", "multi/near3"], ["ade", "fde", "clr_err", "lat_err"], 8.0))


def scaling():
    p = print
    st, pa = pd.read_csv(RES / "moving_test/stats.csv"), pd.read_csv(RES / "moving_test/paired.csv")
    runs = sorted({r for r in st.row if re.fullmatch(r"run_thor_(ft|scr)_f\d+(_blind|_mirror|_shift)?", r)},
                  key=lambda r: (r.split("_")[2], int(re.search(r"_f(\d+)", r).group(1)), r))
    rows = ["ground_truth", "cv", "sfm", "orca", "stream_v2", "stream_v2_blind", "stream_v2_mirror", "stream_v2_shift"] + runs
    for h in (8.0, 4.8):
        p(f"\n### moving_test ADE (m), {h:g} s\n")
        p(table(st, rows, [("all", "all", "ade"), ("moving robot", "multi/moving", "ade"), ("near < 3 m", "multi/near3", "ade"),
                           ("near < 2 m", "multi/near2", "ade"), ("moving & near < 2 m", "multi/moving/near2", "ade")], h))
    p("\n### Robot-response metrics, 8 s, near < 3 m\n")
    p(table(st, rows, [("clearance", "multi/near3", "clr_pred"), ("clearance err", "multi/near3", "clr_err"),
                       ("lateral err", "multi/near3", "lat_err"), ("overlap", "multi/near3", "overlap")], 8.0))
    fr = sorted({int(re.search(r"_f(\d+)", r).group(1)) for r in runs})
    pairs = [(f"run_thor_ft_f{f:03d}", "stream_v2") for f in fr] + [(f"run_thor_ft_f{f:03d}", f"run_thor_scr_f{f:03d}") for f in fr]
    pairs += [(f"run_thor_{a}_f100", f"run_thor_{a}_f100{c}") for a in ("ft", "scr") for c in ("_blind", "_mirror", "_shift")]
    pairs += [(f"run_thor_{a}_f100_shift", f"run_thor_{a}_f100_blind") for a in ("ft", "scr")]
    for h in (8.0, 4.8):
        p(f"\n### Paired, {h:g} s\n")
        p(paired_table(pa, pairs, ["all", "multi/moving", "multi/near3", "multi/near2", "multi/moving/near2"],
                       ["ade", "clr_pred", "clr_err", "lat_err", "overlap"], h))


if __name__ == "__main__":
    {"zeroshot": zeroshot, "scaling": scaling}[sys.argv[1]]()
