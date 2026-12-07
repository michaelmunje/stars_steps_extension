"""Figures for docs/results/long_episodes_2026-12-07 (``long_episodes.py figures``).

a_per_minute_<mode>: per-minute statistics vs. the recording (mean over the 35 test windows, 95 % CI over
                     recordings); b_dwell_cdf: stationary-bout durations; c_atrium_strip: snapshots of one busy
                     window over 4.8 min (walls in dark); d_atrium_long.gif: the same window animated.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402

import long_episodes as LE                           # noqa: E402
from simplenavsim.longsim import atrium as A         # noqa: E402
from simplenavsim.longsim import stats as S          # noqa: E402

FIG = LE.RESULTS / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# categorical slots in fixed order (reference palette, light); the recording is neutral ink
COLORS = {"real": INK, "stream": "#2a78d6", "stream_map": "#eb6834", "stream_nomap": "#1baf7a",
          "sfm": "#eda100", "orca": "#e87ba4", "replay": "#6250d6"}
LABELS = {"real": "recording", "stream": "STREAM† (all data)", "stream_map": "STREAM† floor plan (STEPS)",
          "stream_nomap": "STREAM† no map (STEPS)", "sfm": "SFM", "orca": "ORCA", "replay": "re-timed replay"}
ORDER = ["real", "stream", "stream_map", "stream_nomap", "sfm", "orca", "replay"]
PANELS = [("density", "pedestrians present"), ("speed_mean", "mean speed (m/s)"),
          ("w1_speed", "speed W1 to recording (m/s)"), ("w1_nn", "nearest-neighbour W1 (m)"),
          ("js_occupancy", "occupancy JS distance"), ("stationary", "share stationary"),
          ("standing_group", "share standing in a group"), ("stalled", "share of walkers stalled"),
          ("overlap_050", "pairs < 0.5 m per agent-step"), ("wall", "share of agent-steps in walls")]


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#a9a8a1")
    ax.tick_params(colors=INK2, labelsize=8)


def per_minute(mode):
    import pandas as pd
    lv = pd.read_csv(LE.RESULTS / "tables/minute_levels.csv")
    lv = lv[(lv.minute != "all")]
    lv["minute"] = lv.minute.astype(int)
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.6))
    for ax, (metric, title) in zip(axes.ravel(), PANELS):
        for fam in ORDER:
            src = "recorded" if fam == "real" else mode
            g = lv[(lv["mode"] == src) & (lv.model == fam) & (lv.metric == metric)].sort_values("minute")
            if g.empty or (fam == "real" and metric in ("w1_speed", "w1_nn", "js_occupancy")):
                continue
            x = g.minute + 0.5
            ax.plot(x, g.value, color=COLORS[fam], lw=2, marker="o", ms=4, label=LABELS[fam],
                    ls="--" if fam == "real" else "-")
            ax.fill_between(x, g.lo, g.hi, color=COLORS[fam], alpha=0.12, lw=0)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlabel("minute of episode", fontsize=8, color=INK2)
        style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9)
    fig.suptitle(f"Per-minute crowd statistics, {mode} entries (35 test windows of 4.8 min; 95 % CI over recordings)",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / f"a_per_minute_{mode}.png", dpi=130)
    plt.close(fig)


def dwell_cdf():
    fams = {"real": [("recorded", "real", 0)]}
    for f in ORDER[1:6]:
        fams[f] = [("recorded", f if f in ("sfm", "orca") else f"{f}_s{k}", s)
                   for k in (1, 2, 3) for s in ((0,) if f in ("sfm", "orca") else (0, 1, 2))]
        fams[f] = list(dict.fromkeys(fams[f]))
    real = np.load(LE.scene_file("recorded", 0))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for fam, runs in fams.items():
        d = []
        for mode, model, seed in runs:
            if model == "real":
                pos, act = real["ref"], np.stack([S.fill_presence(v) for v in real["valid"]])
            else:
                path = LE.run_file(mode, model, seed)
                if not path.exists():
                    continue
                z = np.load(path)
                pos, act = z["pos"], z["active"]
            for b in range(pos.shape[0]):
                n = int(real["npeds"][b])
                p = np.where(act[b, :n, :, None], pos[b, :n], np.nan)
                d.append(S.bouts(S.stationary_mask(p, act[b, :n])))
        if not d:
            continue
        d = np.sort(np.concatenate(d))
        ax.plot(d, 1 - np.arange(len(d)) / len(d), color=COLORS[fam], lw=2, label=LABELS[fam],
                ls="--" if fam == "real" else "-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1.2)
    ax.set_xlabel("stationary bout duration (s)", fontsize=9, color=INK2)
    ax.set_ylabel("share of bouts longer", fontsize=9, color=INK2)
    ax.set_title("Dwell times, recorded entries (all seeds pooled)", fontsize=10, color=INK)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "b_dwell_cdf.png", dpi=130)
    plt.close(fig)


def _walls(ax):
    seg = A.wall_segments()
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(seg.reshape(-1, 2, 2), colors="#3b3d55", lw=1.6))
    x0, x1, y0, y1 = A.COVERAGE
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#a9a8a1", lw=0.6, ls=":")
    ax.set_xlim(-3, 16)
    ax.set_ylim(16, -4)       # STEPS +y points (almost) south: north up
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


STRIP_MODELS = [("real", None), ("stream", "stream_s1"), ("stream_map", "stream_map_s1"), ("sfm", "sfm"), ("orca", "orca")]


def _tracks(window):
    real = np.load(LE.scene_file("recorded", 0))
    n = int(real["npeds"][window])
    out = {"real": (real["ref"][window, :n], S.fill_presence(real["valid"][window, :n]))}
    for fam, model in STRIP_MODELS[1:]:
        z = np.load(LE.run_file("recorded", model, 0))
        out[fam] = (z["pos"][window, :n], z["active"][window, :n])
    return out, real


def busy_window():
    """The window with the most walking (agent-steps faster than 0.5 m/s) in the recording."""
    real = np.load(LE.scene_file("recorded", 0))
    moving = []
    for ref, v in zip(real["ref"], real["valid"]):
        sp = np.linalg.norm(np.diff(ref, axis=1), axis=-1) / S.DT
        moving.append(int(((sp > 0.5) & v[:, 1:] & v[:, :-1]).sum()))
    return int(np.argmax(moving))


def strip(window):
    tr, real = _tracks(window)
    times = [0, 60, 120, 180, 240, 286]
    fig, axes = plt.subplots(len(STRIP_MODELS), len(times), figsize=(2.3 * len(times), 2.45 * len(STRIP_MODELS)))
    for r, (fam, _) in enumerate(STRIP_MODELS):
        pos, act = tr[fam]
        for c, t in enumerate(times):
            ax = axes[r, c]
            _walls(ax)
            k = int(round(t / S.DT))
            lo = max(0, k - 10)
            for i in np.flatnonzero(act[:, k]):
                seg = np.where(act[i, lo:k + 1, None], pos[i, lo:k + 1], np.nan)
                ax.plot(seg[:, 0], seg[:, 1], color=COLORS[fam], lw=0.8, alpha=0.6)
            ax.scatter(pos[act[:, k], k, 0], pos[act[:, k], k, 1], s=9, color=COLORS[fam], edgecolors="white", lw=0.4, zorder=3)
            if r == 0:
                ax.set_title(f"t = {t} s", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(LABELS[fam], fontsize=8, color=INK)
            ax.text(15.6, -3.4, f"n={int(act[:, k].sum())}", ha="right", va="top", fontsize=7, color=INK2)
    fig.suptitle(f"{real['recording'][window]} (window {window}): recorded entries, 4 s tails; walls from the floor plan",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "c_atrium_strip.png", dpi=110)
    plt.close(fig)


def gif(window, every=2.0):
    from matplotlib.animation import FuncAnimation, PillowWriter
    tr, real = _tracks(window)
    fig, axes = plt.subplots(1, len(STRIP_MODELS), figsize=(2.2 * len(STRIP_MODELS), 2.55), dpi=72)
    for ax, (fam, _) in zip(axes, STRIP_MODELS):
        _walls(ax)
        ax.set_title(LABELS[fam].replace(" (", "\n("), fontsize=7, color=INK)
    dots = [ax.scatter([], [], s=8, color=COLORS[fam]) for ax, (fam, _) in zip(axes, STRIP_MODELS)]
    clock = fig.text(0.5, 0.02, "", ha="center", fontsize=8, color=INK2)
    T = tr["real"][0].shape[1]
    frames = list(range(0, T, int(round(every / S.DT))))

    def draw(k):
        for d, (fam, _) in zip(dots, STRIP_MODELS):
            pos, act = tr[fam]
            d.set_offsets(pos[act[:, k], k] if act[:, k].any() else np.zeros((0, 2)))
        clock.set_text(f"t = {k * S.DT:.0f} s (x{every / 0.1 / 10 * 5:.0f} speed)")
        return dots

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FuncAnimation(fig, draw, frames=frames, blit=False).save(FIG / "d_atrium_long.gif", writer=PillowWriter(fps=5))
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for mode in ("recorded", "synthetic"):
        per_minute(mode)
    dwell_cdf()
    w = int(os.environ.get("LONG_EP_WINDOW", busy_window()))
    strip(w)
    gif(w)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
