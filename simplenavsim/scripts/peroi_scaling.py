"""Step-4 scaling tables and figure (results/peroi_2026-12-07) from robot_test stats.csv / paired.csv.

    python simplenavsim/scripts/peroi_bench.py stats --set robot_test --pairs "$(python simplenavsim/scripts/peroi_scaling.py pairs)"
    python simplenavsim/scripts/peroi_scaling.py report > results/peroi_2026-12-07/scaling.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[2] / "results/peroi_2026-12-07"
ARMS = {"ft": "fine-tuned, robot = pedestrian node", "ftnt": "fine-tuned, robot node type", "scr": "from scratch (robot node type)"}
FRACS = ["001", "005", "010", "025", "050", "100"]


def pairs() -> str:
    out = []
    for a in ARMS:
        for f in FRACS:
            out.append(f"run_peroi_{a}_f{f}:stream_goal")
        for c in ("blind", "mirror"):
            out.append(f"run_peroi_{a}_f100:run_peroi_{a}_f100_{c}")
    for f in FRACS:
        out += [f"run_peroi_ftnt_f{f}:run_peroi_ft_f{f}", f"run_peroi_ftnt_f{f}:run_peroi_scr_f{f}"]
    return ",".join(out)


def val(st, row, h, sl, m):
    f = st[(st.row == row) & ((st.horizon_s - h).abs() < 1e-6) & (st.slice == sl) & (st.metric == m)]
    return f.iloc[0] if len(f) else None


def fmt(r):
    return "-" if r is None else f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"


def claim(pa, a, b, h, sl, m):
    f = pa[(pa.a == a) & (pa.b == b) & ((pa.horizon_s - h).abs() < 1e-6) & (pa.slice == sl) & (pa.metric == m)].sort_values("model_seed")
    if len(f) < 3:
        return "-", "-"
    cells = " / ".join(f"{r.a_minus_b:+.3f}" for r in f.itertuples())
    c = "lower" if (f.ci_high < 0).all() else "higher" if (f.ci_low > 0).all() else "no"
    return cells, c


def report():
    st = pd.read_csv(RES / "robot_test/stats.csv")
    pa = pd.read_csv(RES / "robot_test/paired.csv")
    p = print
    ref = ["stream_goal", "sfm", "orca"]
    for h in (8.0, 4.8):
        for sl, m, title in [("all", "ade", "ADE, all scored agents"), ("multi", "ade", "ADE, 2+ pedestrian windows"),
                             ("lone", "ade", "ADE, lone pedestrians"), ("multi/avoid", "ade", "ADE, avoid pedestrians (2+ windows)"),
                             ("multi/avoid", "lat_err", "lateral-deviation error, avoid pedestrians (2+ windows)"),
                             ("multi/avoid", "clr_err", "clearance error, avoid pedestrians (2+ windows)"),
                             ("multi/near", "clr_err", "clearance error, pedestrians within 2 m of the robot (2+ windows)")]:
            p(f"\n### {title}, {h:g} s (pooled over 3 seeds; zero-shot STREAM † = {fmt(val(st, 'stream_goal', h, sl, m))}, "
              f"SFM † = {fmt(val(st, 'sfm', h, sl, m))}, ORCA † = {fmt(val(st, 'orca', h, sl, m))})\n")
            p("| fraction | " + " | ".join(ARMS) + " |\n|---" * 1 + "|---" * len(ARMS) + "|")
            for f in FRACS:
                p(f"| {int(f)}% | " + " | ".join(fmt(val(st, f"run_peroi_{a}_f{f}", h, sl, m)) for a in ARMS) + " |")
            p(f"\nPaired vs zero-shot STREAM † (same training seed; per-seed differences, claim = CI excludes 0 in all 3 seeds):\n")
            p("| fraction | " + " | ".join(ARMS) + " |\n" + "|---" * (len(ARMS) + 1) + "|")
            for f in FRACS:
                p(f"| {int(f)}% | " + " | ".join("{} ({})".format(*claim(pa, f"run_peroi_{a}_f{f}", "stream_goal", h, sl, m)) for a in ARMS) + " |")
    p("\n### Robot node type vs plain fine-tuning (ftnt - ft), 8 s\n")
    p("| fraction | ADE all | ADE 2+ | ADE avoid (2+) | lat err avoid (2+) | clr err near (2+) |\n|---|---|---|---|---|---|")
    for f in FRACS:
        cs = [claim(pa, f"run_peroi_ftnt_f{f}", f"run_peroi_ft_f{f}", 8.0, sl, m) for sl, m in
              [("all", "ade"), ("multi", "ade"), ("multi/avoid", "ade"), ("multi/avoid", "lat_err"), ("multi/near", "clr_err")]]
        p(f"| {int(f)}% | " + " | ".join(f"{c[0]} ({c[1]})" for c in cs) + " |")
    p("\n### Does the fine-tuned model respond to the robot? 100% runs vs their robot-blind / mirrored-robot controls, 8 s\n")
    p("| run | control | ADE all | ADE lone | ADE 2+ | ADE avoid (2+) | lat err avoid (2+) | clr err near (2+) |\n|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        for c in ("blind", "mirror"):
            cs = [claim(pa, f"run_peroi_{a}_f100", f"run_peroi_{a}_f100_{c}", 8.0, sl, m) for sl, m in
                  [("all", "ade"), ("lone", "ade"), ("multi", "ade"), ("multi/avoid", "ade"), ("multi/avoid", "lat_err"), ("multi/near", "clr_err")]]
            p(f"| {a} | {c} | " + " | ".join(f"{x[0]} ({x[1]})" for x in cs) + " |")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = pd.read_csv(RES / "robot_test/stats.csv")
    panels = [("all", "ade", "ADE all (m)"), ("multi", "ade", "ADE, 2+ pedestrians (m)"), ("lone", "ade", "ADE, lone pedestrian (m)"),
              ("multi/avoid", "lat_err", "lateral err, avoid, 2+ (m)")]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    x = [int(f) for f in FRACS]
    for ax, (sl, m, title) in zip(axs, panels):
        for a, c in zip(ARMS, ("C0", "C1", "C3")):
            rs = [val(st, f"run_peroi_{a}_f{f}", 8.0, sl, m) for f in FRACS]
            y = [r.value if r is not None else np.nan for r in rs]
            lo = [r.ci_low if r is not None else np.nan for r in rs]
            hi = [r.ci_high if r is not None else np.nan for r in rs]
            ax.plot(x, y, "o-", c=c, label=a)
            ax.fill_between(x, lo, hi, color=c, alpha=0.15)
        for ref, ls, c in (("stream_goal", "--", "k"), ("sfm", ":", "C2"), ("orca", "-.", "C4")):
            r = val(st, ref, 8.0, sl, m)
            if r is not None:
                ax.axhline(r.value, ls=ls, c=c, label=f"{ref} (zero-shot)")
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{v}%" for v in x]); ax.set_title(title + ", 8 s", fontsize=9)
        ax.set_xlabel("fraction of PeRoI robot training data")
    axs[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(RES / "figures/scaling.png", dpi=90)


if __name__ == "__main__":
    {"pairs": lambda: print(pairs()), "report": report, "figure": figure}[sys.argv[1]]()
