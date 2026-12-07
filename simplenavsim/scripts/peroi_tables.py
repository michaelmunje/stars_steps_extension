"""Markdown tables for results/peroi_2026-12-07/README.md from peroi_bench stats (stats.csv / paired.csv).

    python simplenavsim/scripts/peroi_tables.py > results/peroi_2026-12-07/tables.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[2] / "results/peroi_2026-12-07"
ROWS = ["ground_truth", "cv", "sfm", "orca", "stream_goal", "stream_goal_blind", "stream_goal_mirror", "stream_nogoal",
        "stream_nogoal_blind", "stream_nogoal_mirror"]
LABEL = {"ground_truth": "Real", "cv": "CV", "sfm": "SFM †", "orca": "ORCA †", "stream_goal": "STREAM † (sees robot)",
         "stream_goal_blind": "STREAM † robot-blind", "stream_goal_mirror": "STREAM † mirrored-robot control",
         "stream_nogoal": "STREAM goal-free (sees robot)", "stream_nogoal_blind": "STREAM goal-free robot-blind",
         "stream_nogoal_mirror": "STREAM goal-free mirrored-robot control"}


def cell(r, d=3):
    return f"{r.value:.{d}f} [{r.ci_low:.{d}f}, {r.ci_high:.{d}f}]" if r is not None else "-"


def get(st, row, h, sl, metric):
    f = st[(st.row == row) & ((st.horizon_s - h).abs() < 1e-6) & (st.slice == sl) & (st.metric == metric)]
    return f.iloc[0] if len(f) else None


def table(st, rows, cols, h, d=3):
    out = ["| Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in rows:
        if not (st.row == r).any():
            continue
        out.append(f"| {LABEL.get(r, r)} | " + " | ".join(cell(get(st, r, h, sl, m), d) for _, sl, m in cols) + " |")
    agents = {c[0]: int(get(st, "ground_truth", h, c[1], "ade").agents) for c in cols if get(st, "ground_truth", h, c[1], "ade") is not None}
    return "\n".join(out) + "\n\nScored agents: " + ", ".join(f"{k} {v}" for k, v in agents.items()) + "\n"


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
                lo, hi = f.ci_low.to_numpy(), f.ci_high.to_numpy()
                claim = "lower (all 3)" if len(f) == 3 and (hi < 0).all() else "higher (all 3)" if len(f) == 3 and (lo > 0).all() else "no"
                out.append(f"| {LABEL.get(a, a)} - {LABEL.get(b, b)} | {sl} | {m} | " + " | ".join(cells) + f" | {claim} |")
    return "\n".join(out) + "\n"


def main():
    p = print
    st = pd.read_csv(RES / "robot_test/stats.csv")
    pa = pd.read_csv(RES / "robot_test/paired.csv")
    for h in (8.0, 4.8):
        p(f"\n### Robot-present test windows, {h:g} s: ADE (m)\n")
        p(table(st, ROWS, [("all", "all", "ade"), ("lone ped", "lone", "ade"), ("2+ peds", "multi", "ade"),
                           ("stationary", "stationary", "ade"), ("moving", "moving", "ade"), ("avoid", "avoid", "ade"),
                           ("neutral", "neutral", "ade"), ("attract", "attract", "ade")], h))
    for h in (8.0,):
        p(f"\n### Robot response metrics, {h:g} s (all scored agents)\n")
        p("min clearance to the robot (mean, m), |predicted - real| min clearance, max lateral deviation (m), "
          "|predicted - real| lateral deviation, robot overlap rate (centre distance < 0.5 m)\n")
        p(table(st, ROWS, [("clearance", "all", "clr_pred"), ("clearance err", "all", "clr_err"),
                           ("lateral", "all", "lat_pred"), ("lateral err", "all", "lat_err"), ("overlap", "all", "overlap")], h))
        p(f"\n### By label (2+ pedestrian windows), {h:g} s\n")
        for lab in ("avoid", "neutral", "attract"):
            p(f"\n**{lab}**\n")
            p(table(st, ROWS, [("ADE", f"multi/{lab}", "ade"), ("clearance", f"multi/{lab}", "clr_pred"),
                               ("clearance err", f"multi/{lab}", "clr_err"), ("lateral", f"multi/{lab}", "lat_pred"),
                               ("lateral err", f"multi/{lab}", "lat_err")], h))
    pairs = [("stream_goal", "stream_goal_blind"), ("stream_goal", "stream_goal_mirror"), ("stream_goal_mirror", "stream_goal_blind"),
             ("stream_nogoal", "stream_nogoal_blind"), ("stream_nogoal", "stream_nogoal_mirror")]
    slices = ["all", "lone", "multi", "multi/stationary", "multi/moving", "multi/avoid", "multi/neutral", "multi/attract",
              "multi/near", "multi/near/avoid"]
    for h in (8.0, 4.8):
        p(f"\n### Paired differences (a - b), {h:g} s, per training seed (95% block-bootstrap CI)\n")
        p(paired_table(pa, pairs, slices, ["ade", "clr_err", "lat_err"], h))
    p("\n### STREAM vs classical baselines on robot-present windows, 8 s\n")
    p(paired_table(pa, [("stream_goal", "sfm"), ("stream_goal", "orca"), ("stream_goal", "cv"), ("stream_nogoal", "cv")],
                   ["all", "lone", "multi", "multi/avoid"], ["ade", "clr_err", "lat_err"], 8.0))
    LABEL.update({"stream_goal": "STREAM †", "stream_nogoal": "STREAM goal-free"})   # no robot in these windows
    st = pd.read_csv(RES / "norobot_test/stats.csv")
    pa = pd.read_csv(RES / "norobot_test/paired.csv")
    for h in (8.0, 4.8):
        p(f"\n### No-robot test recordings (site transfer only), {h:g} s: ADE (m)\n")
        p(table(st, ROWS, [("all", "all", "ade"), ("lone ped", "lone", "ade"), ("2+ peds", "multi", "ade"),
                           ("lateral err", "all", "lat_err")], h))
    p("\n### No-robot test, paired, 8 s\n")
    p(paired_table(pa, [("stream_goal", "sfm"), ("stream_goal", "orca"), ("stream_goal", "cv"), ("stream_goal", "stream_nogoal")],
                   ["all", "lone", "multi"], ["ade"], 8.0))


if __name__ == "__main__":
    main()
