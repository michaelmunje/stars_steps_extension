"""Qualitative closed-loop example for the paper (row of four models).

All pedestrians of a recorded ETH/UCY scene start from the same 3.2 s history and are simulated jointly in closed
loop for ``--seconds`` by each model. Each highlighted pedestrian has its own colour and a top-down person icon
(outline = start, solid with an arrow = end); solid line = simulated path with a dot every 1 s, dashed line = the
recorded path, faint line = the observed history, grey = other pedestrians. A red ring marks two simulated bodies
overlapping (centres < 0.4 m; observed walking groups excluded). Each panel reports ADE over the highlighted people.
Optional per-panel notes (``NOTES``) must be checked against the numbers printed by ``--check``.
Reads saved closed-loop trajectories; nothing is re-simulated.

    PYTHONPATH=src python simplenavsim/scripts/paper_figure_qual.py --scene zara2-crowds_zara02-641 --check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Wedge
from matplotlib.transforms import Affine2D

import simplenavsim.realism.data as D

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/paper_runs_2026-11-27"
DT, BODY = 0.4, 0.2
INK, GREY, FLOOR, ALERT, GOOD = "#2b2d42", "#b9bdc5", "#f7f7f5", "#d1495b", "#2a7f62"
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000"]
TITLES = {"ground_truth": "Replay", "cv": "Constant velocity", "sfm": "Social Force", "orca": "ORCA", "socialvae": "SocialVAE", "stream_nogoal_s1": "STREAM (ours)",
          "stream_goal_s1": "STREAM (ours)", "stream_goal_nofilter_s1": "STREAM (ours)"}
SCENE_NAMES = {"eth": "ETH", "hotel": "ETH Hotel", "univ": "UCY Univ", "zara1": "UCY Zara1", "zara2": "UCY Zara2"}
ICON = 2.2          # icons drawn larger than life so they read at two-column width
FS = 7.5            # minimum text size (pt)
# Per-scene colours (by highlighted-person index) so similar hues never mark different roles.
COLOURS = {"zara2-crowds_zara02-641": ["#D55E00", "#009E73", "#CC79A7", "#6A4C93", "#56B4E9", "#E69F00"]}
# Verified per-scene notes: (text, is_good, people the note points at). Checked with --check (displacements / final errors per person).
NOTES = {
    "zara2-crowds_zara02-891": {
        "sfm": ("Walks into the standing group", False, []),
        "socialvae": ("Pedestrians stall and turn back", False, []),
        "stream_goal_nofilter_s1": ("Passes around the group", True, []),
    },
    "zara2-crowds_zara02-641": {
        "sfm": ("Splits the standing group", False, []),
        "orca": ("Splits the standing group", False, []),
        "socialvae": ("Pedestrians stall, drift, and collide", False, []),
        "stream_nogoal_s1": ("Group stays together", True, []),
        "stream_goal_s1": ("Group stays together", True, []),
    },
}


def window(scene: str) -> D.Window:
    return next(w for w in D.benchmark_windows(stride=10) if w.scene_id == scene)


def load(scene: str, method: str) -> np.ndarray:
    return np.load(RUNS / "ethucy/trajectories" / f"{method}_r0.npz")[scene]


ICON_STYLE = "pictogram"


def person(ax, p, heading, color, *, start=False, scale=1.0, z=6, arrow=False) -> None:
    """Pedestrian icon in style ``ICON_STYLE``; outline = start, solid = end (optionally with a heading arrow)."""
    t = Affine2D().rotate(heading).translate(*p) + ax.transData
    kw = (dict(facecolor="white", edgecolor=color, lw=0.9, alpha=0.8) if start
          else dict(facecolor=color, edgecolor="white", lw=0.5, alpha=1.0))
    st = ICON_STYLE
    if st == "shoulders":       # top-down: shoulders across the walking direction, head slightly ahead
        ax.add_patch(Ellipse((-0.03 * scale, 0), 0.2 * scale, 0.46 * scale, transform=t, zorder=z, **kw))
        ax.add_patch(Circle((0.07 * scale, 0), 0.095 * scale, transform=t, zorder=z + 0.1, **kw))
    elif st == "teardrop":      # disc with a pointed front (common in crowd-simulation figures)
        r = 0.17 * scale
        pts = np.r_[[[1.9 * r, 0.0]], np.c_[r * np.cos(np.linspace(0.55, 2 * np.pi - 0.55, 40)),
                                             r * np.sin(np.linspace(0.55, 2 * np.pi - 0.55, 40))]]
        ax.add_patch(Polygon(pts, closed=True, transform=t, zorder=z, joinstyle="round", **kw))
    elif st == "disc":          # body disc with a heading tick (agent-based-model convention)
        r = 0.17 * scale
        ax.add_patch(Circle((0, 0), r, transform=t, zorder=z, **kw))
        ax.plot([0, r * 0.95], [0, 0], color=color if start else "white", lw=1.1, transform=t, zorder=z + 0.1,
                solid_capstyle="round")
    elif st == "pictogram":     # upright person pictogram (no heading; reads instantly as "a person")
        u = Affine2D().translate(*p) + ax.transData
        h = 0.5 * scale
        ax.add_patch(Circle((0, 0.32 * h), 0.13 * h, transform=u, zorder=z + 0.1, **kw))
        ax.add_patch(FancyBboxPatch((-0.17 * h, -0.42 * h), 0.34 * h, 0.6 * h,
                                    boxstyle=f"round,pad=0,rounding_size={0.12 * h}", transform=u, zorder=z, **kw))
    else:
        raise ValueError(st)
    if arrow:
        d = np.array([np.cos(heading), np.sin(heading)])
        a = np.asarray(p) + d * (0.22 if st != "teardrop" else 0.38) * scale
        ax.add_patch(FancyArrowPatch(a, a + d * 0.3 * scale, arrowstyle="-|>", mutation_scale=5, color=color,
                                     lw=0.9, zorder=z + 0.2, shrinkA=0, shrinkB=0))


def heading_of(path: np.ndarray, k: int) -> float:
    for j in range(k, 0, -1):
        v = path[j] - path[j - 1]
        if np.linalg.norm(v) > 0.02:
            return float(np.arctan2(v[1], v[0]))
    v = path[-1] - path[0]
    return float(np.arctan2(v[1], v[0]))


def groups(obs: np.ndarray) -> np.ndarray:
    v = (obs[:, -1] - obs[:, -2]) / DT
    d = np.linalg.norm(obs[:, -1, None] - obs[None, :, -1], axis=-1)
    return (d < 1.0) & (np.linalg.norm(v[:, None] - v[None], axis=-1) < 0.3)


def check(scene: str, seconds: float, methods: list[str]) -> None:
    w, T = window(scene), int(round(seconds / DT))
    k = np.where(w.scored(T))[0]
    s0 = w.obs[k, -1]
    for m in ["ground_truth"] + methods:
        s = w.future[:, :T] if m == "ground_truth" else load(scene, m)[:, :T]
        print(f"{m:18s} moved {np.round(np.linalg.norm(s[k, -1] - s0, axis=-1), 1)}  "
              f"final err {np.round(np.linalg.norm(s[k, -1] - w.future[k, T - 1], axis=-1), 1)}")
    print("observed groups:", np.argwhere(np.triu(groups(w.obs[k]), 1)).tolist())


def render(scene: str, seconds: float, methods: list[str], out: Path, tag: str) -> Path:
    w = window(scene)
    T = int(round(seconds / DT))
    keep = np.where(w.scored(T))[0]
    ctx = np.where(w.obs_valid[:, -1] & ~w.scored(T))[0]
    start, gt = w.obs[:, -1], w.future[:, :T]
    sims = {m: gt if m == "ground_truth" else load(scene, m)[:, :T] for m in methods}
    replay = "ground_truth" in methods
    pts = np.concatenate([start[keep], gt[keep].reshape(-1, 2)] + [sims[m][keep].reshape(-1, 2) for m in methods])
    lo, hi = pts.min(0) - 1.3, pts.max(0) + 1.3
    c, half = (lo + hi) / 2, (hi - lo) / 2
    half = np.maximum(half, [half[1] * 1.15, half[0] * 0.45])
    lim = ((c[0] - half[0], c[0] + half[0]), (c[1] - half[1], c[1] + half[1]))
    grp = groups(w.obs[keep])
    base = COLOURS.get(scene, OKABE_ITO)
    pal = [base[i % len(base)] for i in range(len(keep))]
    notes = NOTES.get(scene, {})

    sns.set_theme(context="paper", style="white", font="DejaVu Sans",
                  rc={"axes.facecolor": FLOOR, "axes.edgecolor": "#d6d6d2", "pdf.fonttype": 42})
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(7.16, 7.16 / n * half[1] / half[0] + 0.75), gridspec_kw={"wspace": 0.05})
    for ax, m in zip(axes, methods):
        sim = sims[m]
        ax.set_xlim(lim[0]); ax.set_ylim(lim[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ours = m.startswith("stream")
        for s in ax.spines.values():
            s.set_color(INK if ours else "#d6d6d2"); s.set_linewidth(1.4 if ours else 0.8)
            if m == "ground_truth":
                s.set_linestyle((0, (3, 2)))
        ax.set_title(f"Replay ({SCENE_NAMES.get(scene.split('-')[0], scene)})" if m == "ground_truth" else TITLES[m], fontsize=9, color=INK, fontweight="bold" if ours else "normal", pad=13)
        for i in ctx[:0]:                          # other simulated pedestrians are not drawn
            p = np.concatenate([start[i:i + 1], sim[i]])
            ax.plot(p[:, 0], p[:, 1], color=GREY, lw=0.5, alpha=0.6, zorder=1)
            person(ax, p[-1], heading_of(p, len(p) - 1), GREY, scale=ICON * 0.7, z=1.5)
        for k, i in enumerate(keep):
            col = pal[k]
            hist = w.obs[i][w.obs_valid[i]]
            ax.plot(hist[:, 0], hist[:, 1], color=col, lw=0.7, alpha=0.3, zorder=2, solid_capstyle="round")
            if not replay:
                g = np.concatenate([start[i:i + 1], gt[i]])
                ax.plot(g[:, 0], g[:, 1], color=col, lw=0.9, ls=(0, (2.4, 1.6)), alpha=0.85, zorder=2)
            p = np.concatenate([start[i:i + 1], sim[i]])
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.1, zorder=3, solid_capstyle="round")
            ticks = [j for j in range(1, T + 1) if abs(round(j * DT, 6) - round(j * DT)) < 1e-6]
            ax.scatter(p[ticks, 0], p[ticks, 1], s=5, color=col, zorder=4, linewidths=0)
            if np.linalg.norm(p[-1] - p[0]) > 0.5:          # standing people: one icon is enough
                person(ax, p[0], heading_of(np.concatenate([hist, p[1:]]), len(hist) - 1), col, start=True,
                       scale=ICON * 0.85, z=5)
            person(ax, p[-1], heading_of(np.concatenate([hist, p[1:]]), len(hist) + len(p) - 2), col,
                   scale=ICON, z=6, arrow=np.linalg.norm(p[-1] - p[-4]) > 0.3)
        P = np.concatenate([start[keep, None], sim[keep]], 1)
        pairs = {}
        for t in range(1, T + 1):
            d = np.linalg.norm(P[:, t, None] - P[None, :, t], axis=-1)
            for a, b in zip(*np.where(np.triu((d < 2 * BODY) & ~grp, 1))):
                pairs.setdefault((a, b), (P[a, t] + P[b, t]) / 2)
        for q in pairs.values():
            ax.add_patch(Circle(q, 0.6, facecolor="none", edgecolor=ALERT, lw=1.4, zorder=8))
        err = np.linalg.norm(sim[keep] - gt[keep], axis=-1).mean()
        ax.text(0.5, 1.015, "recorded pedestrians" if m == "ground_truth" else f"ADE (8 s) = {err:.2f} m", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=FS - 0.5, color="#555b6e")
        if m in notes:
            text, good, who = notes[m]
            colr = GOOD if good else ALERT
            ax.text(0.5, 0.95, text, transform=ax.transAxes, ha="center", va="top", fontsize=FS - 1,
                    color=colr, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9))
            for j in who:
                ax.annotate("", xy=sim[keep[j], -1], xytext=(0.5, 0.82), textcoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color=colr, lw=0.8, shrinkA=0, shrinkB=9,
                                            mutation_scale=6, connectionstyle="arc3,rad=0.15"), zorder=9)
    # scale bar, bottom-right of the first panel
    x1, y0 = lim[0][1] - 0.5, lim[1][0] + 0.45
    axes[0].plot([x1 - 2, x1], [y0, y0], color=INK, lw=1.6, solid_capstyle="butt", zorder=9)
    axes[0].text(x1 - 1, y0 + 0.15, "2 m", ha="center", va="bottom", fontsize=FS - 1, color=INK, zorder=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.12)
    fig.canvas.draw()
    first, last = axes[0].get_position(), axes[-1].get_position()
    # legend drawn with the figure's own glyphs, in metres so icons match the panels
    mpi = (lim[0][1] - lim[0][0]) / (first.width * fig.get_figwidth())   # metres per inch
    width_in = (last.x1 - first.x0) * fig.get_figwidth()
    h_in = 0.2                                                             # legend band height (inches)
    hb = h_in / fig.get_figheight()
    lax = fig.add_axes([first.x0, first.y0 - 0.015 - hb, last.x1 - first.x0, hb])
    lax.set_xlim(0, width_in * mpi); lax.set_ylim(-h_in * mpi / 2, h_in * mpi / 2); lax.axis("off")
    W = width_in * mpi
    x, gap = 0.4, 0.012 * W

    def label(x, s):
        t = lax.text(x, 0, s, va="center", fontsize=FS, color=INK)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(lax.transData.inverted())
        return bb.x1 + 3 * gap

    x += 0.3
    person(lax, (x, 0), 0.0, INK, start=True, scale=ICON); x = label(x + 0.75, "start (0 s)")
    x += 0.3
    person(lax, (x, 0), 0.0, INK, scale=ICON, arrow=True); x = label(x + 1.35, f"after {seconds:g} s")
    lax.plot([x, x + 1.6], [0, 0], color=INK, lw=1.1); lax.scatter([x + 0.8], [0], s=5, color=INK, zorder=3)
    x = label(x + 1.9, "path (dots every 1 s)")
    if not replay:
        lax.plot([x, x + 1.6], [0, 0], color=INK, lw=0.9, ls=(0, (2.4, 1.6)), alpha=0.85); x = label(x + 1.9, "recorded")
    lax.plot([x, x + 1.6], [0, 0], color="#56B4E9", lw=0.9, alpha=0.4); x = label(x + 1.9, "observed history (3.2 s)")
    lax.add_patch(Circle((x + 0.4, 0), 0.4, facecolor="none", edgecolor=ALERT, lw=1.3))
    x_end = label(x + 1.0, "collide") - 3 * gap
    shift = (W - x_end) / 2                                                # centre the legend under the panels
    lax.set_xlim(-shift, W - shift)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"qual_{tag}_{ICON_STYLE}_{scene}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)
    return stem.with_suffix(".png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="zara2-crowds_zara02-641")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--methods", default="ground_truth,orca,socialvae,stream_goal_s1")
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--icon", default="pictogram", choices=["shoulders", "teardrop", "disc", "pictogram"])
    ap.add_argument("--out", type=Path, default=RUNS / "figures/qualitative")
    a = ap.parse_args()
    global ICON_STYLE
    ICON_STYLE = a.icon
    if a.check:
        check(a.scene, a.seconds, a.methods.split(","))
    print(render(a.scene, a.seconds, a.methods.split(","), a.out, a.tag))


if __name__ == "__main__":
    main()
