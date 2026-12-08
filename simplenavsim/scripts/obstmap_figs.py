"""Figures for results/obstacle_maps_2026-12-07 (data-derived obstacle maps overlaid on the aligned GDC plan).

    python simplenavsim/scripts/obstmap_figs.py maps        # a_*: selected map / region rules on the plan
    python simplenavsim/scripts/obstmap_figs.py amount      # b_*: quality vs minutes scanned
    python simplenavsim/scripts/obstmap_figs.py time        # c_*: per-day maps, held-out block rate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simplenavsim/scripts"))
import floorplan_figs as FF  # noqa: E402
import obstmap_study as S  # noqa: E402
from baselines import obstmap as OM  # noqa: E402
from paper_figure_qual import FS, INK  # noqa: E402

OUT = S.OUT
DATA_C, FP_EDGE_C = "#0072B2", "#E69F00"
XLIM, YLIM = (-3.5, 15.5), (-3.5, 16.0)


def save(fig, name):
    d = OUT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(d / f"{name}.png")


def plan_bits():
    z = np.load(FF.EXP / "steps_frame_geometry.npz")
    occ = np.load(FF.EXP / "steps_frame_occupancy_0p1.npz")
    return occ["cls"], (float(occ["x0"]), float(occ["y0"]), float(occ["res"])), {k: z[k] for k in z.files}


def draw_map(ax, sc, grid, title, E=True, plan=None):
    cls, meta, geom = plan or plan_bits()
    FF.draw_plan(ax, cls, meta, geom, alpha=0.9)
    pred = sc.on_plan_grid(grid)
    ny, nx = pred.shape
    ext = (sc.x0, sc.x0 + nx * sc.res, sc.y0, sc.y0 + ny * sc.res)
    rgba = np.zeros((ny, nx, 4))
    rgba[pred & sc.E] = (*matplotlib.colors.to_rgb(DATA_C), 0.55)
    rgba[pred & ~sc.E] = (*matplotlib.colors.to_rgb(DATA_C), 0.15)
    ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest", zorder=5)
    if E:
        ax.contour(sc.centres[..., 0], sc.centres[..., 1], sc.E.astype(float), levels=[0.5], colors=[INK],
                   linewidths=0.6, linestyles=":", zorder=6)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=FS + 1, color=INK)
    ax.tick_params(labelsize=FS)


def legend_items():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [Patch(color=DATA_C, alpha=0.55, label="data-derived obstacle"),
            Line2D([], [], color=INK, lw=0.8, ls=":", label="scored region (coverage + 1 m)")]


def cmd_maps(args) -> None:
    FF.theme()
    tr = S.tracks()
    m, train, test = S.splits()
    sc = S.Scorer(tr, train, test)
    spec = S.best_spec()
    plan = plan_bits()
    C = S.Counts({r: tr[r] for r in train}, cells=(spec.cell,))
    c, e = C.sum(spec.cell, train)
    fr = OM.frame_of(spec.cell)
    variants = [("hull", OM.MapSpec(**{**spec.__dict__, "region": "hull"})),
                ("band (1 m)", OM.MapSpec(**{**spec.__dict__, "region": "band"})),
                ("band minus track-end edges (selected)", spec)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, (name, s) in zip(axes, variants):
        g = OM.build(s, c, e, fr)
        r = sc.score(g)
        draw_map(ax, sc, g, f"{name}\nF1@0.3m {r['f1_tol']:.2f}  P {r['precision_tol']:.2f}  R {r['recall_tol']:.2f}", plan=plan)
    FF.legend(axes[-1], legend_items())
    save(fig, "a_region_rules_on_plan")
    # selected map large, with endpoint density and FP classes
    g = OM.build(spec, c, e, fr)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    draw_map(axes[0], sc, g, "Selected data-derived map (157 train recordings, 19 h)", plan=plan)
    FF.draw_plan(axes[1], *plan, alpha=0.9)
    ny, nx = e.shape
    ext = (fr[0], fr[0] + nx * spec.cell, fr[1], fr[1] + ny * spec.cell)
    im = axes[1].imshow(np.log10(np.maximum(e, 0.5)), origin="lower", extent=ext, cmap="magma_r", vmin=0, vmax=3, zorder=2, alpha=0.8)
    vis = np.log10(np.maximum(c, 0.5))
    axes[1].contour(np.linspace(ext[0], ext[1], nx), np.linspace(ext[2], ext[3], ny), (c >= 1).astype(float), levels=[0.5],
                    colors=[DATA_C], linewidths=0.8, zorder=6)
    axes[1].set_xlim(*XLIM); axes[1].set_ylim(*YLIM); axes[1].set_aspect("equal")
    axes[1].set_title("Track starts / ends per 0.25 m cell (log10); blue = edge of walked area", fontsize=FS + 1, color=INK)
    fig.colorbar(im, ax=axes[1], shrink=0.6)
    save(fig, "a_selected_map_and_track_ends")
    # FP classes
    pred = sc.on_plan_grid(g) & sc.E
    from scipy.ndimage import distance_transform_edt  # noqa: F401
    fpm = pred & ~sc.truth
    margin = fpm & (sc.d_truth <= 0.5)
    thin = fpm & ~margin & (sc.d_thin <= 0.3)
    edge = fpm & ~margin & ~thin & ~sc.hull
    inter = fpm & ~margin & ~thin & sc.hull
    fig, ax = plt.subplots(figsize=(8, 7))
    FF.draw_plan(ax, *plan, alpha=0.9)
    rgba = np.zeros(pred.shape + (4,))
    for msk, col in ((pred & sc.truth, "#009E73"), (margin, "#56B4E9"), (thin, "#CC79A7"), (edge, FP_EDGE_C), (inter, "#D55E00")):
        rgba[msk] = (*matplotlib.colors.to_rgb(col), 0.75)
    ny, nx = pred.shape
    ax.imshow(rgba, origin="lower", extent=(sc.x0, sc.x0 + nx * sc.res, sc.y0, sc.y0 + ny * sc.res), interpolation="nearest", zorder=5)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect("equal")
    from matplotlib.patches import Patch
    FF.legend(ax, [Patch(color="#009E73", label="data obstacle on plan obstacle"),
                   Patch(color="#56B4E9", label="extra: within 0.5 m of a plan wall"),
                   Patch(color="#CC79A7", label="extra: on a single drawn line"),
                   Patch(color=FP_EDGE_C, label="extra: outside the walked hull\n(camera edge)"),
                   Patch(color="#D55E00", label="extra: inside the walked area\n(furniture / seating / rarely used)")])
    ax.set_title("Where the data-derived map disagrees with the plan", fontsize=FS + 1, color=INK)
    save(fig, "a_disagreement_classes")


def cmd_amount(args) -> None:
    FF.theme()
    d = pd.read_csv(OUT / "tuning/amount.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, metric, lab in zip(axes, ("f1_tol", "recall_tol", "precision_tol"), ("F1 (0.3 m tolerance)", "recall", "precision")):
        sel = d[d.selected_k].groupby("n_recordings").agg(minutes=("minutes", "mean"), v=(metric, "mean"), lo=(metric, "min"), hi=(metric, "max"))
        best = d.groupby(["n_recordings", "draw"]).apply(lambda g: g.loc[g.f1_tol.idxmax(), metric]).groupby("n_recordings").mean()
        ax.fill_between(sel.minutes, sel.lo, sel.hi, color=DATA_C, alpha=0.15, lw=0)
        ax.plot(sel.minutes, sel.v, "o-", color=DATA_C, ms=3, label="selected k")
        ax.plot(sel.minutes, best.loc[sel.index], "s--", color="#D55E00", ms=3, label="best k per amount")
        ax.set_xscale("log"); ax.set_xlabel("minutes of video scanned", fontsize=FS + 1); ax.set_ylabel(lab, fontsize=FS + 1)
        ax.tick_params(labelsize=FS)
    axes[0].legend(fontsize=FS, frameon=False)
    save(fig, "b_quality_vs_minutes")


def cmd_time(args) -> None:
    FF.theme()
    z = np.load(OUT / "time/day_blocked.npz")
    plan = plan_bits()
    bl = z["blocked"].astype(int).sum(0)
    cell, x0, y0 = float(z["cell"]), float(z["x0"]), float(z["y0"])
    ny, nx = bl.shape
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    FF.draw_plan(axes[0], *plan, alpha=0.9)
    im = axes[0].imshow(np.ma.masked_where(bl == 0, bl), origin="lower", extent=(x0, x0 + nx * cell, y0, y0 + ny * cell),
                        cmap="plasma_r", vmin=1, vmax=max(3, bl.max()), zorder=5, interpolation="nearest")
    axes[0].set_xlim(*XLIM); axes[0].set_ylim(*YLIM); axes[0].set_aspect("equal")
    axes[0].set_title("Cells walked on other days but (almost) never on this day\n(number of days, of 19)", fontsize=FS + 1, color=INK)
    fig.colorbar(im, ax=axes[0], shrink=0.6)
    d = pd.read_csv(OUT / "time/day_blocked.csv")
    xs = np.arange(len(d))
    axes[1].bar(xs, d.blocked_m2, color=DATA_C, label="observed")
    axes[1].plot(xs, d.null_p95_m2, "_", color="#D55E00", ms=12, mew=2, label="null 95th pct (recordings shuffled across days)")
    axes[1].set_xticks(xs, [s[4:6] + "/" + s[6:] for s in d.day.astype(str)], rotation=60, fontsize=FS)
    axes[1].set_ylabel("blocked area that day (m^2)", fontsize=FS + 1)
    axes[1].legend(fontsize=FS, frameon=False)
    save(fig, "c_time_variation")


def cmd_results(args) -> None:
    """d_results: probe (enters a plan wall, reaches the goal) and STEPS windows (agent-steps inside a plan wall at
    12 s, ADE at 8 s) per arm; bars = mean over the 3 training seeds, dots = seeds."""
    FF.theme()
    arms = [("fp_nomap", "no map"), ("fp_map", "floor plan"), ("om_static", "data map\n(static)"), ("om_local", "data map\n(static + today)")]
    cols = ["#8d99ae", "#3d405b", DATA_C, "#56B4E9"]
    pl = pd.read_csv(OUT / "probe/levels.csv")
    sl = pd.read_csv(OUT / "steps/metrics/levels.csv")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    panels = [("probe", "enters_wall", None, "probe: enters a plan wall"), ("probe", "reached", None, "probe: reaches the goal"),
              ("steps", "wall_steps", 12.0, "STEPS: agent-steps in a wall (12 s)"), ("steps", "ade", 8.0, "STEPS: ADE at 8 s (m)")]
    for ax, (src, metric, h, title) in zip(axes, panels):
        for i, ((arm, lab), c) in enumerate(zip(arms, cols)):
            if src == "probe":
                r = pl[(pl.row == arm) & (pl.metric == metric)].iloc[0]
                mean, seeds = r["mean"], [r[f"s{k}"] for k in (1, 2, 3)]
            else:
                f = sl[(sl.metric == metric) & (sl.horizon_s == h)]
                mean = f[f.row == arm].value.iloc[0]
                seeds = [f[f.row == f"{arm}_s{k}"].value.iloc[0] for k in (1, 2, 3)]
            ax.bar(i, mean, color=c, width=0.7)
            ax.plot([i] * 3, seeds, "o", color=INK, ms=3, zorder=5)
        ax.set_xticks(range(len(arms)), [a[1] for a in arms], fontsize=FS)
        ax.set_title(title, fontsize=FS + 1, color=INK)
        ax.tick_params(labelsize=FS)
    fig.tight_layout()
    save(fig, "d_results")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["maps", "amount", "time", "results"])
    a = ap.parse_args(argv)
    {"maps": cmd_maps, "amount": cmd_amount, "time": cmd_time, "results": cmd_results}[a.stage](a)


if __name__ == "__main__":
    main()
