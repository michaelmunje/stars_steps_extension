"""Aligned floor plan in the STEPS frame: exports (geometry, 0.1 m occupancy) and checkpoint-A figures.

    python simplenavsim/scripts/floorplan_figs.py export     # experiments/floorplan/steps_frame_*.npz
    python simplenavsim/scripts/floorplan_figs.py figures    # results/floorplan_2026-12-04/figures/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simplenavsim/scripts"))
from baselines import floorplan as FP  # noqa: E402
from paper_figure_qual import FLOOR, GREY, INK, OKABE_ITO, FS  # noqa: E402

EXP = ROOT / "experiments/floorplan"
OUT = ROOT / "results/floorplan_2026-12-04"
GRID_RES = 0.1
GRID_BOX = (-10.0, -10.0, 24.0, 25.0)       # STEPS frame (x0, y0, x1, y1)
WALL_C, THIN_C, BEHIND_C, DOOR_C = "#3d405b", "#e07a5f", "#d9d9d4", "#8d99ae"


def transform() -> FP.Similarity:
    return FP.Similarity.load(EXP / "transform.json")


def steps_grid(T: FP.Similarity, plan: FP.PlanRaster, res: float = GRID_RES):
    """Class grid in the STEPS frame: each cell takes the highest-priority class of 4 x 4 sub-samples
    (wall > thin > behind > open), so 1-cell walls of the 0.05 m plan raster are not lost."""
    x0, y0, x1, y1 = GRID_BOX
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    off = (np.arange(4) + 0.5) / 4 * res
    gx = x0 + np.arange(nx)[None, :, None, None] * res + off[None, None, None, :]
    gy = y0 + np.arange(ny)[:, None, None, None] * res + off[None, None, :, None]
    pts = np.stack(np.broadcast_arrays(gx, gy), -1).reshape(-1, 2)
    c = plan.lookup(T.to_plan(pts)).reshape(ny, nx, 16)
    prio = np.array([0, 3, 1, 2])                 # OPEN, WALL, BEHIND, THIN -> priority
    inv = np.array([FP.OPEN, FP.BEHIND, FP.THIN, FP.WALL])
    return inv[prio[c].max(-1)].astype(np.uint8), (x0, y0, res)


def cmd_export(args) -> None:
    T, plan = transform(), FP.build_plan_raster()
    z = np.load(EXP / "plan_layers.npz")

    def seg(a):
        a = a.reshape(-1, 2)
        return T.to_steps(a).reshape(-1, 4).astype(np.float32)

    np.savez_compressed(EXP / "steps_frame_geometry.npz", line=seg(z["line"]), door=seg(z["door"]), tread=seg(z["tread"]),
                        note="segments x0,y0,x1,y1 in the STEPS ground-plane frame (metres); plan_layers.npz holds the plan-frame copy")
    cls, (x0, y0, res) = steps_grid(T, plan)
    np.savez_compressed(EXP / "steps_frame_occupancy_0p1.npz", cls=cls, x0=x0, y0=y0, res=res,
                        classes=json.dumps({"open": FP.OPEN, "wall": FP.WALL, "behind": FP.BEHIND, "thin": FP.THIN}),
                        note="cls[iy, ix] covers [x0 + ix*res, x0 + (ix+1)*res) x [y0 + iy*res, ...) in the STEPS frame")
    print({k: int((cls == v).sum()) for k, v in dict(open=FP.OPEN, wall=FP.WALL, behind=FP.BEHIND, thin=FP.THIN).items()})


# ----------------------------------------------------------------------------- figures


def theme():
    import seaborn as sns
    sns.set_theme(context="paper", style="white", font="DejaVu Sans",
                  rc={"axes.facecolor": FLOOR, "axes.edgecolor": "#d6d6d2", "pdf.fonttype": 42})


def scale_bar(ax, length=1.0):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xe, ye = x1 - 0.04 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([xe - length, xe], [ye, ye], color=INK, lw=1.6, solid_capstyle="butt", zorder=9)
    ax.text(xe - length / 2, ye + 0.012 * (y1 - y0), f"{length:g} m", ha="center", va="bottom", fontsize=FS - 1, color=INK, zorder=9)


def draw_plan(ax, cls, meta, geom, alpha=1.0, thin=True, doors=True):
    x0, y0, res = meta
    ny, nx = cls.shape
    ext = (x0, x0 + nx * res, y0, y0 + ny * res)
    rgba = np.zeros((ny, nx, 4))
    for c, col, a in ((FP.BEHIND, BEHIND_C, 0.85), (FP.WALL, WALL_C, 1.0)):
        rgba[cls == c] = (*matplotlib.colors.to_rgb(col), a * alpha)
    ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest", zorder=3)
    if thin:
        ax.add_collection(LineCollection(geom["line"].reshape(-1, 2, 2)[_thin_mask(geom["line"], cls, meta)], colors=THIN_C,
                                         lw=0.9, zorder=4))
    if doors:
        ax.add_collection(LineCollection(geom["door"].reshape(-1, 2, 2), colors=DOOR_C, lw=0.5, zorder=4))
        ax.add_collection(LineCollection(geom["tread"].reshape(-1, 2, 2), colors=DOOR_C, lw=0.4, zorder=4))


def _thin_mask(seg, cls, meta):
    x0, y0, res = meta
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    ix, iy = np.floor((mid[:, 0] - x0) / res).astype(int), np.floor((mid[:, 1] - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < cls.shape[1]) & (iy >= 0) & (iy < cls.shape[0])
    m = np.zeros(len(seg), bool)
    m[ok] = cls[iy[ok], ix[ok]] == FP.THIN
    return m


def load_points(split):
    sys.path.insert(0, str(ROOT / "simplenavsim/scripts"))
    import floorplan_align as A
    recs = A.recordings(split)
    return A.samples(recs), recs


def save(fig, name):
    d = OUT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(d / f"{name}.png")


def legend(ax, extra=()):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=WALL_C, label="wall / column (plan)"), Patch(color=BEHIND_C, label="behind a door / enclosed"),
         Line2D([], [], color=THIN_C, lw=1.2, label="single drawn line (glazing, railing,\noverhead or floor edge)"),
         Line2D([], [], color=DOOR_C, lw=0.8, label="door swing / stair tread"), *extra]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=FS - 0.5)


def cmd_figures(args) -> None:
    import floorplan_align as A
    from scipy.ndimage import binary_dilation

    theme()
    T = transform()
    occ = np.load(EXP / "steps_frame_occupancy_0p1.npz")
    cls, meta = occ["cls"], (float(occ["x0"]), float(occ["y0"]), float(occ["res"]))
    geom = dict(np.load(EXP / "steps_frame_geometry.npz"))
    (tr_pts, _), _ = load_points("train")
    te_recs = A.recordings("test")

    # (a) density of train samples under the aligned plan
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    H, xe, ye = np.histogram2d(tr_pts[:, 0], tr_pts[:, 1], bins=[np.arange(-6, 18, 0.1), np.arange(-6, 18, 0.1)])
    Hm = np.ma.masked_equal(H.T, 0)
    im = ax.imshow(np.log10(np.ma.masked_less(Hm, 1)), origin="lower", extent=(xe[0], xe[-1], ye[0], ye[-1]), cmap="mako_r", zorder=2,
                   interpolation="nearest")
    draw_plan(ax, cls, meta, geom)
    ax.set_xlim(-6, 18); ax.set_ylim(-6, 18); ax.set_aspect("equal")
    ax.set_xlabel("STEPS x (m)", color=INK); ax.set_ylabel("STEPS y (m)", color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.45, pad=0.02, location="right", anchor=(0.0, 0.0))
    cb.set_label("log10 train samples / 0.1 m cell", fontsize=FS - 0.5)
    scale_bar(ax); legend(ax)
    ax.set_title(f"Aligned GDC floor plan over STEPS train samples ({len(A.recordings('train'))} recordings)", color=INK, fontsize=FS + 1)
    save(fig, "a_plan_over_train_density")

    # (b) atrium zoom, test trajectories
    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    draw_plan(ax, cls, meta, geom)
    rng = np.random.default_rng(0)
    for k, r in enumerate(te_recs):
        f = pd.read_parquet(ROOT / "datasets/steps/converted" / f"{r}.traj.parquet").sort_values(["track_id", "step"])
        tids = f.track_id.unique()
        for t in rng.choice(tids, min(len(tids), 25), replace=False):
            g = f[f.track_id == t]
            ax.plot(g.x, g.y, lw=0.45, alpha=0.55, color=OKABE_ITO[k % 6], zorder=5)
    ax.set_xlim(-3.5, 15.5); ax.set_ylim(-3.5, 15.5); ax.set_aspect("equal")
    ax.set_xlabel("STEPS x (m)", color=INK); ax.set_ylabel("STEPS y (m)", color=INK)
    scale_bar(ax); legend(ax)
    ax.set_title(f"Atrium zoom: held-out TEST trajectories ({len(te_recs)} recordings, 25 tracks each)", color=INK, fontsize=FS + 1)
    save(fig, "b_atrium_zoom_test_tracks")

    # (c) plan vs never-visited walkability map
    import torch
    import walkability as WK
    idx = torch.load(ROOT / "experiments/walkability/eval_bank.pt", map_location="cpu", weights_only=False)["index"]
    g = WK.load_grids(ROOT / "experiments/walkability/eval_bank_grids.npz")[idx["steps"]]
    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    ny, nx = g.obstacle.shape
    ext = (g.x0, g.x0 + nx * g.res, g.y0, g.y0 + ny * g.res)
    rgba = np.zeros((ny, nx, 4))
    rgba[g.obstacle] = (*matplotlib.colors.to_rgb("#56B4E9"), 0.75)
    ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest", zorder=2)
    ax.contour(np.arange(nx) * g.res + g.x0 + g.res / 2, np.arange(ny) * g.res + g.y0 + g.res / 2, g.hull.astype(float),
               levels=[0.5], colors=["#0072B2"], linewidths=0.7, linestyles="--", zorder=2)
    draw_plan(ax, cls, meta, geom, alpha=0.9)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.set_xlim(-3.5, 15.5); ax.set_ylim(-3.5, 15.5); ax.set_aspect("equal")
    ax.set_xlabel("STEPS x (m)", color=INK); ax.set_ylabel("STEPS y (m)", color=INK)
    scale_bar(ax)
    legend(ax, extra=[Patch(color="#56B4E9", alpha=0.75, label="never visited (walkability map, 0.25 m)"),
                      Line2D([], [], color="#0072B2", ls="--", lw=0.8, label="hull of train samples")])
    ax.set_title("Floor plan vs. the trajectory-derived 'never visited' map", color=INK, fontsize=FS + 1)
    save(fig, "c_plan_vs_walkability_map")

    # (e) best vs runner-up basin (the transposed room frame), train density
    R = pd.read_csv(EXP / "refine_restarts.csv")
    alt = R[(R.reflect != T.reflect) | (np.abs(((R.theta_deg - math.degrees(T.theta) + 180) % 360) - 180) > 20)].iloc[0]
    T2 = FP.Similarity(math.radians(alt.theta_deg), alt.tx, alt.ty, alt.scale, int(alt.reflect))
    plan = FP.build_plan_raster()
    zl = np.load(EXP / "plan_layers.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw={"wspace": 0.05})
    best = R.iloc[0]
    for ax, TT, row, name in ((axes[0], T, best, "selected"), (axes[1], T2, alt, "runner-up basin")):
        c2, m2 = steps_grid(TT, plan)
        g2 = {k: TT.to_steps(zl[k].reshape(-1, 2)).reshape(-1, 4) for k in ("line", "door", "tread")}
        ax.imshow(np.log10(np.ma.masked_less(H.T, 1)), origin="lower", extent=(xe[0], xe[-1], ye[0], ye[-1]), cmap="mako_r", zorder=2)
        draw_plan(ax, c2, m2, g2)
        ax.set_xlim(-6, 18); ax.set_ylim(-6, 18); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{name}: {'mirrored' if TT.reflect < 0 else 'proper'}, {math.degrees(TT.theta) % 360:.1f} deg, s = {TT.scale:.3f}\n"
                     f"moving samples in wall / behind {100 * row.bad:.2f} %, edge chamfer {row.chamfer:.2f} m",
                     color=INK, fontsize=FS)
        scale_bar(ax)
    save(fig, "e_selected_vs_runner_up")

    # (d) objective landscape
    L = pd.read_csv(EXP / "coarse_landscape.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, refl in zip(axes, (1, -1)):
        s = L[L.reflect == refl].sort_values("angle")
        ax.plot(s.angle, s.J, color=INK, lw=0.9, label="coarse: best over translations (0.2 m)")
        ax.plot(s.angle, s.bad, color=OKABE_ITO[1], lw=0.7, label="  of which: share in wall / behind")
        r = R[R.reflect == refl]
        ax.scatter(r.theta_deg, r.J, s=10, color=OKABE_ITO[0], zorder=5, label="refined restarts")
        ax.axvline(math.degrees(T.theta) % 360, color=OKABE_ITO[2], lw=0.8, ls=":") if T.reflect == refl else None
        ax.set_title("proper rotation" if refl == 1 else "mirrored (y flipped)", color=INK, fontsize=FS + 0.5)
        ax.set_xlabel("rotation (deg)", color=INK); ax.set_xticks(range(0, 361, 90)); ax.set_xlim(0, 360)
    axes[0].set_ylabel("objective J", color=INK)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=FS - 1)
    save(fig, "d_objective_landscape")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("export"); sp.add_parser("figures")
    args = ap.parse_args(argv)
    {"export": cmd_export, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
