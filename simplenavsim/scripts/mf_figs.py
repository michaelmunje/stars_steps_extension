"""Figures of results/model_fixes_2026-12-07 (static PNG)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results/model_fixes_2026-12-07"
COL = {"ep_tsg_pre4": "#eb6834", "ep_rft_tsg": "#2a78d6", "ep_rft_ts": "#1baf7a"}
NAME = {"ep_tsg_pre4": "STREAM † before RFT", "ep_rft_tsg": "STREAM † (RFT)", "ep_rft_ts": "goal-free STREAM"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)


def w2w5():
    d = pd.read_csv(OUT / "diag/w2_w5_per_step.csv")
    d["spread_ratio"] = d.spread / d.error
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for col, set_name in enumerate(("ethucy", "steps")):
        for row, (q, lab) in enumerate((("speed_ratio", "simulated / recorded speed"), ("spread_ratio", "spread across rollouts / error"))):
            ax = axes[row, col]
            style(ax)
            for run in ("ep_tsg_pre4", "ep_rft_tsg"):
                g = d[(d.set == set_name) & (d.run == run)].groupby("time_s")[q].mean()
                ax.plot(g.index, g.values, color=COL[run], lw=2, label=NAME[run])
            ax.axhline(1.0, color="#52514e", lw=1, ls="--")
            ax.set_ylabel(lab, fontsize=9, color="#0b0b0b")
            ax.set_title(f"{'ETH/UCY (held out)' if set_name == 'ethucy' else 'STEPS test'}", fontsize=10, loc="left")
            if row == 1:
                ax.set_xlabel("simulated time (s)", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "dashed: replay (speed) / a calibrated sampler (spread ratio 1). Mean of 3 training seeds x 5 rollouts.",
             fontsize=7, color="#52514e")
    fig.tight_layout()
    fig.savefig(OUT / "figures/w2_w5_speed_spread_vs_time.png", dpi=150)


if __name__ == "__main__":
    {"w2w5": w2w5}[sys.argv[1]]()
