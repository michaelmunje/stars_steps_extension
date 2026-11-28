"""Qualitative row figure: one ETH/UCY window simulated closed loop by four pedestrian models.

Five alternative styles of the same 1x4 row (Social Force, ORCA, SocialVAE, STREAM), read from the saved
closed-loop trajectories of ``paper_bench.py sim`` (no new simulation):

  A  trails       - simulated paths coloured by time, bodies at the final step, recorded paths as ghosts
  B  strobe       - stroboscopic bodies every 1.6 s, one colour per pedestrian
  C  error        - paths coloured by distance to the recorded position at the same time
  D  occupancy    - KDE of where the simulated crowd went, with paths
  E  proxemics    - final snapshot with personal-space rings; overlaps (< 0.4 m apart) in red

    PYTHONPATH=src python simplenavsim/scripts/paper_figure_rollouts.py --scene zara2-crowds_zara02-641
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch

import simplenavsim.realism.data as D

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/paper_runs_2026-11-27"
DT = 0.4
BODY = 0.2                      # body radius (m): two bodies touch at 0.4 m
METHODS = [("sfm", "Social Force"), ("orca", "ORCA"), ("socialvae", "SocialVAE"),
           ("stream_nogoal_s1", "STREAM (ours)")]
INK, GHOST, FLOOR, ALERT = "#2b2d42", "#9aa0ac", "#f6f6f4", "#d1495b"


def load(set_name: str, scene: str, method: str, rollout: int = 0) -> np.ndarray:
    name = f"{method}_r{rollout}.npz"
    if not (RUNS / set_name / "trajectories" / name).exists():
        name = f"{method}_r0.npz"
    return np.load(RUNS / set_name / "trajectories" / name)[scene]


def window(scene: str) -> D.Window:
    for w in D.benchmark_windows(stride=10):
        if w.scene_id == scene:
            return w
    raise KeyError(scene)


def style() -> None:
    sns.set_theme(context="paper", style="white", font="DejaVu Sans", font_scale=1.0,
                  rc={"axes.facecolor": FLOOR, "figure.facecolor": "white", "axes.edgecolor": "#d9d9d6",
                      "axes.linewidth": 0.8, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


def frame(ax, lim, title, highlight=False) -> None:
    ax.set_xlim(lim[0]); ax.set_ylim(lim[1]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK if highlight else "#d9d9d6"); s.set_linewidth(1.6 if highlight else 0.8)
    ax.set_title(title, fontsize=10, color=INK, fontweight="bold" if highlight else "normal", pad=5)


def scalebar(ax, lim, metres=2.0) -> None:
    x0 = lim[0][0] + 0.05 * (lim[0][1] - lim[0][0]); y0 = lim[1][0] + 0.06 * (lim[1][1] - lim[1][0])
    ax.plot([x0, x0 + metres], [y0, y0], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x0 + metres / 2, y0 + 0.03 * (lim[1][1] - lim[1][0]), f"{metres:g} m", ha="center", va="bottom",
            fontsize=7, color=INK)


def gradient_line(ax, xy, cmap, norm, values, lw=1.8, z=3) -> None:
    seg = np.stack([xy[:-1], xy[1:]], 1)
    ax.add_collection(LineCollection(seg, cmap=cmap, norm=norm, array=values, linewidths=lw, zorder=z,
                                     capstyle="round", joinstyle="round"))


def body(ax, p, color, alpha=1.0, z=5, edge="white", r=BODY) -> None:
    ax.add_patch(Circle(p, r, facecolor=color, edgecolor=edge, linewidth=0.6, alpha=alpha, zorder=z))


def heading(ax, a, b, color, z=6) -> None:
    v = b - a
    if np.linalg.norm(v) < 1e-3:
        return
    v = v / np.linalg.norm(v) * 0.45
    ax.add_patch(FancyArrowPatch(b, b + v, arrowstyle="-|>", mutation_scale=6, color=color, lw=0.8, zorder=z))


def contacts(pos: np.ndarray, group: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Pairs closer than two body radii, ignoring observed walking groups (as in the contact metric)."""
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    close = np.triu(d < 2 * BODY, 1)
    if group is not None:
        close &= ~group
    i, j = np.where(close)
    return list(zip(i, j))


def walking_groups(obs: np.ndarray) -> np.ndarray:
    """Observed groups (metric rule): within 1 m and velocities within 0.3 m/s at the last observed step."""
    v = (obs[:, -1] - obs[:, -2]) / DT
    d = np.linalg.norm(obs[:, -1, None] - obs[None, :, -1], axis=-1)
    return (d < 1.0) & (np.linalg.norm(v[:, None] - v[None], axis=-1) < 0.3)


def history(ax, obs, valid) -> None:
    for o, v in zip(obs, valid):
        if v.sum() >= 2:
            ax.plot(o[v, 0], o[v, 1], color=INK, lw=1.0, alpha=0.55, zorder=2, solid_capstyle="round")


def ghosts(ax, gt, gv, T) -> None:
    for g, v in zip(gt[:, :T], gv[:, :T]):
        if v.sum() >= 2:
            ax.plot(g[v, 0], g[v, 1], color=GHOST, lw=0.9, ls=(0, (2, 2)), zorder=1)


def render(scene: str, take: str, T: int, out: Path) -> Path:
    w = window(scene)
    obs, ov = w.obs, w.obs_valid
    gt, gv = w.future, w.future_valid
    keep = w.scored(T)                                    # recorded track covers the whole shown horizon
    context = ov[:, -1] & ~keep                           # other simulated pedestrians (drawn faintly)
    sims = {m: load("ethucy", scene, m)[:, :T] for m, _ in METHODS}
    start = obs[:, -1]
    pts = np.concatenate([obs[keep][ov[keep]], gt[keep, :T].reshape(-1, 2)])
    lo, hi = pts.min(0) - 0.8, pts.max(0) + 0.8
    span = (hi - lo).max()
    c = (lo + hi) / 2
    lim = ((c[0] - span / 2, c[0] + span / 2), (c[1] - span / 2 * 0.78, c[1] + span / 2 * 0.78))

    style()
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.15), gridspec_kw={"wspace": 0.04})
    tcmap = sns.color_palette("mako_r", as_cmap=True)
    tnorm = mpl.colors.Normalize(0, T * DT)
    ecmap = sns.color_palette("rocket_r", as_cmap=True)
    enorm = mpl.colors.Normalize(0, 2.0)
    agents = sns.color_palette("husl", len(obs))
    for ax, (m, title) in zip(axes, METHODS):
        sim = sims[m]
        path = np.concatenate([start[:, None], sim], 1)
        frame(ax, lim, title, highlight=m.startswith("stream"))
        if take == "occupancy":
            pts_m = sim[keep].reshape(-1, 2)
            sns.kdeplot(x=pts_m[:, 0], y=pts_m[:, 1], ax=ax, fill=True, levels=8, thresh=0.08, bw_adjust=0.6,
                        cmap=sns.light_palette("#3a7ca5", as_cmap=True), alpha=0.85, zorder=0)
        ghosts(ax, gt[keep], gv[keep], T)
        history(ax, obs[keep], ov[keep])
        for i in np.where(context)[0]:
            ax.plot(path[i, :, 0], path[i, :, 1], color=GHOST, lw=0.6, alpha=0.45, zorder=1)
            body(ax, path[i, -1], GHOST, alpha=0.35, z=2, edge="none")
        for i in np.where(keep)[0]:
            p = path[i]
            if take == "trails":
                gradient_line(ax, p, tcmap, tnorm, np.arange(T) * DT)
                body(ax, p[-1], tcmap(1.0)); heading(ax, p[-2], p[-1], INK)
            elif take == "strobe":
                ax.plot(p[:, 0], p[:, 1], color=agents[i], lw=1.0, alpha=0.7, zorder=3)
                for k in range(0, T + 1, 4):
                    body(ax, p[k], agents[i], alpha=0.25 + 0.75 * k / T, z=4 + k / T)
            elif take == "error":
                err = np.linalg.norm(sim[i] - gt[i, :T], axis=-1)
                err = np.where(gv[i, :T], err, np.nan)
                err = np.nan_to_num(err, nan=np.nanmax(err) if np.isfinite(err).any() else 0.0)
                gradient_line(ax, p, ecmap, enorm, err, lw=2.0)
                body(ax, p[-1], ecmap(enorm(err[-1])))
            elif take == "occupancy":
                ax.plot(p[:, 0], p[:, 1], color=INK, lw=0.9, alpha=0.8, zorder=3)
                body(ax, p[-1], "#3a7ca5"); heading(ax, p[-2], p[-1], INK)
            elif take == "proxemics":
                ax.plot(p[:, 0], p[:, 1], color="#7b8794", lw=0.9, alpha=0.8, zorder=3)
        if take == "proxemics":
            fin = path[keep, -1]
            grp = walking_groups(obs[keep])
            hot = {k for pair in contacts(fin, grp) for k in pair}
            for k, q in enumerate(fin):
                ax.add_patch(Circle(q, 0.6, facecolor="none", edgecolor=ALERT if k in hot else "#3a7ca5",
                                    lw=0.7, ls=(0, (1.5, 1.5)), zorder=4, alpha=0.9))
                body(ax, q, ALERT if k in hot else "#3a7ca5")
            pairs = {pr for k in range(1, T + 1) for pr in contacts(path[keep, k], grp)}
            ax.text(0.97, 0.04, f"{len(pairs)} touching pair{'s' if len(pairs) != 1 else ''}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6.5, color=ALERT if pairs else INK, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        for i in np.where(keep)[0]:   # start markers on top
            ax.add_patch(Circle(start[i], 0.07, facecolor=INK, edgecolor="none", zorder=7))
    scalebar(axes[0], lim)
    bar = take in ("trails", "error")
    fig.subplots_adjust(left=0.01, right=0.9 if bar else 0.99, top=0.9, bottom=0.12)
    fig.canvas.draw()                                 # resolve equal-aspect axes positions
    first, last = axes[0].get_position(), axes[-1].get_position()
    if bar:
        cm, nm, label = (tcmap, tnorm, "time (s)") if take == "trails" else (ecmap, enorm, "error vs.\nrecorded (m)")
        cax = fig.add_axes([last.x1 + 0.012, first.y0, 0.008, first.height])
        cb = fig.colorbar(mpl.cm.ScalarMappable(nm, cm), cax=cax)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2); cb.set_label(label, fontsize=7)
    handles = [mpl.lines.Line2D([], [], color=INK, lw=1.0, alpha=0.55, label="observed (3.2 s)"),
               mpl.lines.Line2D([], [], color=GHOST, lw=0.9, ls=(0, (2, 2)), label="recorded future"),
               mpl.lines.Line2D([], [], marker="o", ls="", color=INK, markersize=3, label="simulation start"),
               mpl.lines.Line2D([], [], color=GHOST, lw=0.6, alpha=0.6, label="other pedestrians")]
    if take == "proxemics":
        handles.append(mpl.lines.Line2D([], [], marker="o", ls="", color=ALERT, markersize=4, label="bodies touching"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=((first.x0 + last.x1) / 2, first.y0 - 0.01), handlelength=1.8, columnspacing=1.2)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"rollouts_{take}_{scene}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return stem.with_suffix(".png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="univ-students003-91")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--takes", default="trails,strobe,error,occupancy,proxemics")
    ap.add_argument("--out", type=Path, default=RUNS / "figures/qualitative")
    a = ap.parse_args()
    for take in a.takes.split(","):
        print(render(a.scene, take, int(round(a.seconds / DT)), a.out))


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------- v2: recorded panel + fading strobe

PANELS = [("ground_truth", "Recorded")] + METHODS


def faded_line(ax, xy, color, a0, a1, lw, z) -> None:
    """Polyline whose opacity ramps from ``a0`` (oldest) to ``a1`` (newest): time reads as opacity."""
    if len(xy) < 2:
        return
    rgb = np.array(mpl.colors.to_rgb(color))
    alpha = np.linspace(a0, a1, len(xy) - 1)
    seg = np.stack([xy[:-1], xy[1:]], 1)
    ax.add_collection(LineCollection(seg, colors=np.c_[np.tile(rgb, (len(seg), 1)), alpha], linewidths=lw,
                                     capstyle="round", joinstyle="round", zorder=z))


def render_strobe(scene: str, T: int, out: Path, every: int = 4) -> Path:
    w = window(scene)
    obs, ov, gt, gv = w.obs, w.obs_valid, w.future, w.future_valid
    keep = w.scored(T)
    context = ov[:, -1] & ~keep
    sims = {"ground_truth": gt[:, :T]} | {m: load("ethucy", scene, m)[:, :T] for m, _ in METHODS}
    pts = np.concatenate([obs[keep][ov[keep]]] + [s[keep].reshape(-1, 2) for s in sims.values()])
    lo, hi = np.percentile(pts, 0.5, 0) - 0.7, np.percentile(pts, 99.5, 0) + 0.7
    c, half = (lo + hi) / 2, (hi - lo) / 2
    half = np.maximum(half, [half[1] * 1.25, half[0] * 0.5])      # landscape panels, at most 2:1
    lim = ((c[0] - half[0], c[0] + half[0]), (c[1] - half[1], c[1] + half[1]))

    style()
    ratio = half[1] / half[0]
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 7.16 / 5 * ratio + 0.75), gridspec_kw={"wspace": 0.04})
    idx = np.where(keep)[0]
    pal = dict(zip(idx, sns.color_palette("colorblind", len(idx))))
    n_obs = obs.shape[1]
    for ax, (m, title) in zip(axes, PANELS):
        sim = sims[m]
        frame(ax, lim, title, highlight=m.startswith("stream"))
        if m == "ground_truth":
            for s in ax.spines.values():
                s.set_linestyle((0, (3, 2)))
        for i in np.where(context)[0]:                 # other pedestrians: faint, no strobe
            p = np.concatenate([obs[i][ov[i]], sim[i][gv[i, :T]] if m == "ground_truth" else sim[i]])
            faded_line(ax, p, GHOST, 0.05, 0.45, 0.7, 1)
            if len(p):
                body(ax, p[-1], GHOST, alpha=0.4, z=2, edge="none")
        for i in idx:
            col = pal[i]
            hist = obs[i][ov[i]]
            path = np.concatenate([hist, sim[i]])
            faded_line(ax, hist, col, 0.08, 0.45, 1.0, 3)                       # observed past: thin, faint
            faded_line(ax, np.concatenate([hist[-1:], sim[i]]), col, 0.45, 1.0, 1.8, 3)
            for k in range(every, T, every):                                    # strobe every 1.6 s
                body(ax, sim[i, k - 1], col, alpha=0.25 + 0.55 * k / T, z=4 + k / T, r=0.2)
            body(ax, sim[i, -1], col, z=6, r=0.24)
            heading(ax, sim[i, -2], sim[i, -1], col, z=6)
            ax.add_patch(Circle(hist[-1], 0.06, facecolor=INK, edgecolor="none", zorder=7))
    scalebar(axes[0], lim)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.24)
    fig.canvas.draw()
    first, last = axes[0].get_position(), axes[-1].get_position()
    # time legend: an opacity ramp from -3.2 s to +8 s
    lax = fig.add_axes([first.x0 + 0.02, first.y0 - 0.13, 0.2, 0.03])
    ramp = np.linspace(0, 1, 200)
    rgba = np.zeros((1, 200, 4)); rgba[..., :3] = mpl.colors.to_rgb(INK)
    rgba[..., 3] = np.clip(np.where(ramp < n_obs * DT / (n_obs * DT + T * DT), 0.08 + 0.37 * ramp / (n_obs * DT / (n_obs * DT + T * DT)),
                            0.45 + 0.55 * (ramp - 0.285) / 0.715), 0, 1)
    lax.imshow(rgba, aspect="auto", extent=(-n_obs * DT, T * DT, 0, 1))
    lax.axvline(0, color="white", lw=1.2)
    lax.set_yticks([]); lax.set_xticks([-n_obs * DT, 0, T * DT])
    lax.set_xticklabels([f"{-n_obs * DT:g} s", "0", f"{T * DT:g} s"], fontsize=6.5)
    lax.tick_params(length=2, pad=1)
    for s in lax.spines.values():
        s.set_visible(False)
    lax.set_title("time (opacity)", fontsize=6.5, pad=2, color=INK)
    handles = [mpl.lines.Line2D([], [], marker="o", ls="", color=INK, markersize=2.5, label="simulation start (t = 0)"),
               mpl.lines.Line2D([], [], marker="o", ls="", color=GHOST, alpha=0.6, markersize=4,
                                markerfacecolor="none", label="body every 1.6 s"),
               mpl.lines.Line2D([], [], color=GHOST, lw=0.7, alpha=0.6, label="other pedestrians")]
    fig.legend(handles=handles, loc="center left", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(first.x0 + 0.27, first.y0 - 0.115), handlelength=1.6, columnspacing=1.4)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"rollouts_v2_strobe_{scene}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return stem.with_suffix(".png")
