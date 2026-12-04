#!/usr/bin/env python3
"""Animated examples of policy-matrix episodes (GIF), drawn from the stored evaluation trajectories.

    PYTHONPATH=src python simplenavsim/scripts/policy_matrix_gifs.py

Nothing is re-simulated: robot poses, pedestrian positions and outcomes are read from
``checkpoints/policy_matrix/eval/<sim>/<policy>.pkl`` (the matrix evaluation itself); only the static
scene geometry (walls) is regenerated with the same generator, split and seed.

Scene rule (one scene per kind among the 30 test scenes of Oncoming group, Two-way corridor and Recorded
STEPS crowd): over the 12 cells (4 CMA-ES seed-0 policies trained in Replay / Social Force / ORCA / STREAM†
x 3 crowds Replay / Social Force / STREAM†), maximise lexicographically (1) the number of distinct outcomes
(success / collision / timeout), (2) min(#successes, #failures), (3) the mean symmetric Hausdorff distance
between the four policies' robot paths in the same crowd (path divergence).
"""
from __future__ import annotations

import argparse
import itertools
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

from simplenavsim.core.scenarios import make_scenario
from simplenavsim.policy_matrix import common as C

INK, FLOOR, ALERT, GOOD, WALL = "#2b2d42", "#f7f7f5", "#d1495b", "#2a7f62", "#4a4e5a"
PED_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]   # Okabe-Ito (no black)
POLICIES = {"cmaes_replay_s0": "Replay", "cmaes_social_force_s0": "Social Force",
            "cmaes_orca_s0": "ORCA", "cmaes_stream_s0": "STREAM†"}
CROWDS = {"replay": "Replay", "social_force": "Social Force", "stream": "STREAM†"}
KINDS = {"group_toward": "Oncoming group", "dense_flow": "Two-way corridor", "recorded": "Recorded STEPS crowd"}
ROBOT_R, INTIMATE = 0.3, 0.45


def load(eval_dir: Path):
    return {(p, s): pickle.load(open(eval_dir / s / f"{p}.pkl", "rb")) for p in POLICIES for s in CROWDS}


def outcome(res, i):
    t = res["traj"]
    if t["success"][i]:
        return "success"
    return "collision" if t["ped_collision"][i] or t["obstacle_collision"][i] else "timeout"


def path(res, i):
    t = res["traj"]
    return t["robot_pose"][i, : int(t["end_step"][i]) + 1, :2]


def hausdorff(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return max(d.min(1).max(), d.min(0).max())


def pick_scenes(R):
    ref = R[next(iter(R))]
    picks = {}
    for kind in KINDS:
        best = None
        for i in (j for j, k in enumerate(ref["kinds"]) if k == kind):
            o = [outcome(R[p, s], i) for p in POLICIES for s in CROWDS]
            ns = o.count("success")
            div = np.mean([np.mean([hausdorff(path(R[a, s], i), path(R[b, s], i))
                                    for a, b in itertools.combinations(POLICIES, 2)]) for s in CROWDS])
            key = (len(set(o)), min(ns, len(o) - ns), div)
            if best is None or key > best[0]:
                best = (key, i)
        picks[kind] = best[1]
        print(f"{kind}: {ref['names'][best[1]]}  key={best[0]}")
    return picks


def view_of(R, i, segments, cells, margin=2.5, aspect=None):
    pts = [path(R[c], i) for c in cells] + [R[cells[0]]["traj"]["robot_pose"][i, :1, :2]]
    goal = scene_goal(R, i)
    pts = np.concatenate(pts + [goal[None]])
    lo, hi = pts.min(0) - margin, pts.max(0) + margin
    if aspect:                                 # widen the short side to the requested width / height
        span, centre = hi - lo, (lo + hi) / 2
        span = np.maximum(span, [span[1] * aspect, span[0] / aspect])
        lo, hi = centre - span / 2, centre + span / 2
    return lo, hi


def scene_goal(R, i):
    return SCENES["robot_goal"][i]


def faded_trail(ax, pts, color, lw, z):
    if len(pts) < 2:
        return
    segs = np.stack([pts[:-1], pts[1:]], 1)
    alpha = np.linspace(0.05, 0.7, len(segs))
    rgba = np.tile(matplotlib.colors.to_rgba(color), (len(segs), 1))
    rgba[:, 3] = alpha
    ax.add_collection(LineCollection(segs, colors=rgba, linewidths=lw, zorder=z, capstyle="round"))


def draw_cell(ax, res, i, k, segments, view, *, fs=8.0, trail_s=2.0, show_scale=True, big=False):
    t, dt = res["traj"], res["dt"]
    end = int(t["end_step"][i])
    kk = min(k, end)
    lo, hi = view
    ax.clear()
    ax.set_facecolor(FLOOR)
    ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d6d6d2"), side.set_linewidth(0.8)
    for x0, y0, x1, y1 in segments:
        ax.plot([x0, x1], [y0, y1], color=WALL, lw=3.0 if big else 2.2, solid_capstyle="butt", zorder=2)
    goal = SCENES["robot_goal"][i]
    ax.add_patch(Circle(goal, 1.0, facecolor=GOOD, alpha=0.08, edgecolor=GOOD, lw=0.8, ls=(0, (3, 2)), zorder=1))
    ax.plot(*goal, marker="X", color=GOOD, ms=9 if big else 6.5, mec="white", mew=0.6, zorder=3)
    trail = int(round(trail_s / dt))
    x, y, th = t["robot_pose"][i, kk]
    radius = SCENES["ped_radius"][i]
    for p in np.flatnonzero(SCENES["ped_mask"][i]):
        if not t["ped_active"][i, p, kk]:
            continue
        col = PED_COLOURS[p % len(PED_COLOURS)]
        k0 = max(0, kk - trail)
        act = t["ped_active"][i, p, k0:kk + 1]
        seg = t["ped_pos"][i, p, k0:kk + 1].astype(np.float32)
        first = np.argmax(act)            # contiguous active run ending now
        faded_trail(ax, seg[first:], col, 1.6 if big else 1.1, 4)
        q = t["ped_pos"][i, p, kk].astype(np.float32)
        near = np.hypot(*(q - (x, y))) - radius[p] - ROBOT_R < INTIMATE
        ax.add_patch(Circle(q, radius[p], facecolor=col, edgecolor=ALERT if near else "white",
                            lw=1.6 if near else 0.5, zorder=5))
    rp = t["robot_pose"][i, : kk + 1, :2]
    ax.plot(*rp.T, color=INK, lw=1.4 if big else 1.0, alpha=0.55, zorder=6, solid_capstyle="round")
    ax.add_patch(Rectangle((x - ROBOT_R, y - ROBOT_R), 2 * ROBOT_R, 2 * ROBOT_R, facecolor=INK, edgecolor="white",
                           lw=0.8, zorder=7,
                           transform=matplotlib.transforms.Affine2D().rotate_around(x, y, th) + ax.transData))
    d = np.array([np.cos(th), np.sin(th)])
    ax.add_patch(FancyArrowPatch((x, y), (x + 0.5 * d[0], y + 0.5 * d[1]), arrowstyle="-|>",
                                 mutation_scale=7 if big else 5, color="white", lw=1.0, zorder=8))
    oc = outcome(res, i)
    done = k >= end
    if done and oc == "collision":
        ax.add_patch(Circle((x, y), 0.75, facecolor="none", edgecolor=ALERT, lw=2.0, zorder=9))
    label = f"{kk * dt:4.1f} s"
    color = INK
    if done:
        label += {"success": "  reached goal", "collision": "  collision", "timeout": "  timed out"}[oc]
        color = GOOD if oc == "success" else ALERT
    ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", ha="left", fontsize=fs, color=color,
            fontweight="bold" if done else "normal", family="DejaVu Sans Mono" if not done else None, zorder=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))
    if show_scale:
        sx = hi[0] - 0.06 * (hi[0] - lo[0])
        sy = lo[1] + 0.06 * (hi[1] - lo[1])
        ax.plot([sx - 1, sx], [sy, sy], color=INK, lw=1.8, solid_capstyle="butt", zorder=10)
        ax.text(sx - 0.5, sy + 0.04 * (hi[1] - lo[1]), "1 m", ha="center", va="bottom", fontsize=fs - 1, color=INK,
                zorder=10)


def legend(fig, y, fs, n=6):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", color=INK, ls="", ms=7, label="robot (heading arrow)"),
         Line2D([], [], color=INK, alpha=0.55, lw=1.2, label="robot path"),
         Line2D([], [], marker="X", color=GOOD, mec="white", ls="", ms=8, label="goal (1 m circle)"),
         Line2D([], [], marker="o", color=PED_COLOURS[0], ls="", ms=7, label="pedestrian (2 s trail)"),
         Line2D([], [], marker="o", color=PED_COLOURS[1], mec=ALERT, mew=1.6, ls="", ms=7,
                label="within 0.45 m of robot"),
         Line2D([], [], marker="o", mfc="none", mec=ALERT, mew=1.6, ls="", ms=10, label="collision")]
    fig.legend(handles=h, loc="center", ncol=n, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, y),
               handletextpad=0.3, columnspacing=1.0)


def frames_to_gif(fig, draw, steps, path, fps, hold_s):
    imgs = []
    for k in steps:
        draw(k)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    imgs += [imgs[-1]] * int(hold_s * fps)
    sample = imgs[:: max(1, len(imgs) // 12)] + [imgs[-1]]          # palette from frames across the episode
    w, h = imgs[0].size
    montage = Image.new("RGB", (w, h * len(sample)))
    for j, im in enumerate(sample):
        montage.paste(im, (0, h * j))
    pal = montage.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)
    imgs[-1].save(Path(path).with_suffix(".png"))
    return len(imgs)


def grid_gif(R, i, kind, segments, path, *, every=2, fps=10, hold_s=2.0):
    rows, cols = list(POLICIES), list(CROWDS)
    cells = [(p, s) for p in rows for s in cols]
    cw, chh, left, top, bottom = 2.45, 1.85, 1.05, 0.62, 0.42       # inches, 100 dpi -> ~840 px wide
    lo, hi = view_of(R, i, segments, cells, aspect=cw / chh)
    W, H = left + cw * len(cols) + 0.05, top + chh * len(rows) + bottom
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(W, H), dpi=95, squeeze=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=left / W, right=1 - 0.05 / W, bottom=bottom / H, top=1 - top / H,
                        wspace=0.03, hspace=0.03)
    name = R[cells[0]]["names"][i]
    fig.text(0.5, 1 - 0.08 / H, f"CMA-ES policies (seed 0) across crowd models: {KINDS[kind]} ({name}), 2x speed",
             ha="center", va="top", fontsize=9.5, color=INK, fontweight="bold")
    fig.text(left / W + (1 - left / W) / 2, 1 - 0.36 / H, "evaluated in crowd model  →", ha="center", va="top",
             fontsize=8, color="#555b6e")
    fig.text(0.012, bottom / H + (1 - (top + bottom) / H) / 2, "trained in  →", rotation=90, ha="left",
             va="center", fontsize=8, color="#555b6e")
    for c, s in enumerate(cols):
        axes[0, c].set_title(CROWDS[s], fontsize=9, color=INK, pad=3)
    legend(fig, 0.2 / H, 7.0)
    last = max(int(R[c]["traj"]["end_step"][i]) for c in cells)

    def draw(k):
        for r, p in enumerate(rows):
            for c, s in enumerate(cols):
                ax = axes[r, c]
                draw_cell(ax, R[p, s], i, k, segments, (lo, hi), fs=7.0, show_scale=(r, c) == (0, 0))
                if r == 0:
                    ax.set_title(CROWDS[s], fontsize=9, color=INK, pad=3)
                if c == 0:
                    ax.set_ylabel(POLICIES[p], fontsize=8.5, color=INK, rotation=0, ha="right", va="center",
                                  labelpad=4)
    n = frames_to_gif(fig, draw, list(range(0, last + 1, every)) + [last], path, fps, hold_s)
    plt.close(fig)
    return n


def single_gif(res, i, kind, segments, path, *, every=2, fps=10, hold_s=2.5):
    lo, hi = view_of({("x", "y"): res}, i, segments, [("x", "y")], margin=3.0, aspect=1.45)
    fig = plt.figure(figsize=(7.6, 5.95), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.11, 0.98, 0.81])
    fig.text(0.5, 0.985, "STREAM†-trained policy in the STREAM† crowd", ha="center", va="top", fontsize=12,
             color=INK, fontweight="bold")
    fig.text(0.5, 0.945, f"CMA-ES seed 0; {KINDS[kind]} test scene {res['names'][i]}; pedestrians react to the robot;"
             " 2x speed", ha="center", va="top", fontsize=8.5, color="#555b6e")
    legend(fig, 0.05, 8.0, n=3)
    end = int(res["traj"]["end_step"][i])
    n = frames_to_gif(fig, lambda k: draw_cell(ax, res, i, k, segments, (lo, hi), fs=10, big=True),
                      list(range(0, end + 1, every)) + [end], path, fps, hold_s)
    plt.close(fig)
    return n


SCENES: dict = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=C.ROOT / "docs/results/policy_matrix_2026-11-30/gifs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    eval_dir = C.OUT / "eval"
    R = load(eval_dir)
    SCENES.update(pickle.load(open(eval_dir / "replay" / "_scenes.pkl", "rb")))
    cfg = C.base_config()
    cm, pool = cfg["cmaes"], C.pool_for(cfg)
    picks = pick_scenes(R)
    for kind, i in picks.items():
        name = SCENES["names"][i]
        k, seed = name.rsplit("-", 1)
        sc = make_scenario(k, int(seed), dt=cm["dt"], duration=cm["duration"], pool=pool, split="test")
        assert sc.name == name and np.allclose(sc.robot_goal, SCENES["robot_goal"][i])
        for p in POLICIES:
            print("  " + POLICIES[p].ljust(13) + "  ".join(
                f"{CROWDS[s]}: {outcome(R[p, s], i)} {R[p, s]['traj']['end_step'][i] * R[p, s]['dt']:.1f}s"
                for s in CROWDS))
        out = a.out / f"grid_{kind}_{name.rsplit('-', 1)[1]}.gif"
        print(f"  -> {out} ({grid_gif(R, i, kind, sc.segments, out)} frames)")
        if kind == "recorded":
            out = a.out / f"single_stream_policy_stream_crowd_{kind}_{seed}.gif"
            print(f"  -> {out} ({single_gif(R['cmaes_stream_s0', 'stream'], i, kind, sc.segments, out)} frames)")


if __name__ == "__main__":
    main()
