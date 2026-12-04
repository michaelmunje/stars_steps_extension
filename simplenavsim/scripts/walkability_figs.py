"""Figures of the walkability study (results/walkability_2026-12-04/figures): maps with trajectories, off-walkable
rates, example rollouts, before / after comparisons. Style of paper_figure_qual.py (light floor, Okabe-Ito, thin
lines, 1 m scale bar, equal aspect).

    PYTHONPATH=src python simplenavsim/scripts/walkability_figs.py maps --out results/walkability_2026-12-04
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
import seaborn as sns  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
import walkability as WK  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000"]
INK, GREY, FLOOR, ALERT = "#2b2d42", "#b9bdc5", "#f7f7f5", "#d1495b"
OBST = "#8d8f99"
FS = 7.5
BANK = REPO / "experiments/walkability"
SCENE_NAMES = {"eth": "ETH", "hotel": "Hotel", "univ": "Univ", "zara1": "Zara1", "zara2": "Zara2", "steps": "STEPS atrium"}


def style():
    sns.set_theme(context="paper", style="white", font="DejaVu Sans",
                  rc={"axes.facecolor": FLOOR, "axes.edgecolor": "#d6d6d2", "pdf.fonttype": 42, "font.size": FS,
                      "axes.titlesize": 9, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                      "legend.fontsize": FS})


def draw_map(ax, grid, *, lim=None):
    """Obstacle cells (grey), outside-hull unknown cells (white, hatched), walkable floor."""
    ext = grid.extent
    unknown = ~grid.hull
    ax.imshow(np.where(unknown, 1.0, np.nan), extent=ext, origin="lower", cmap=ListedColormap(["#ffffff"]),
              interpolation="nearest", zorder=0)
    ax.contourf(np.arange(grid.obstacle.shape[1]) * grid.res + grid.x0 + grid.res / 2,
                np.arange(grid.obstacle.shape[0]) * grid.res + grid.y0 + grid.res / 2, unknown.astype(float),
                levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=0.5)
    for c in ax.collections[-1:]:
        c.set_edgecolor("#dcdcd8"); c.set_linewidth(0.0)
    ax.imshow(np.where(grid.obstacle, 1.0, np.nan), extent=ext, origin="lower", cmap=ListedColormap([OBST]),
              interpolation="nearest", alpha=0.85, zorder=1)
    ax.contour(np.arange(grid.obstacle.shape[1]) * grid.res + grid.x0 + grid.res / 2,
               np.arange(grid.obstacle.shape[0]) * grid.res + grid.y0 + grid.res / 2, grid.hull.astype(float),
               levels=[0.5], colors=[INK], linewidths=0.6, linestyles="--", zorder=2)
    if lim is None:
        ys, xs = np.nonzero(grid.hull)
        lim = ((grid.x0 + xs.min() * grid.res - 0.5, grid.x0 + (xs.max() + 1) * grid.res + 0.5),
               (grid.y0 + ys.min() * grid.res - 0.5, grid.y0 + (ys.max() + 1) * grid.res + 0.5))
    ax.set_xlim(lim[0]); ax.set_ylim(lim[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return lim


def scale_bar(ax, length=1.0):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xe, ye = x1 - 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([xe - length, xe], [ye, ye], color=INK, lw=1.6, solid_capstyle="butt", zorder=9)
    ax.text(xe - length / 2, ye + 0.012 * (y1 - y0), f"{length:g} m", ha="center", va="bottom", fontsize=FS - 1, color=INK, zorder=9)


def tracks_of(paths, max_tracks=None, seed=0):
    out = []
    for p in paths:
        f = WK.read_tracks(p)
        for _, g in f.groupby("track_id"):
            out.append(g[["x", "y"]].to_numpy())
    if max_tracks and len(out) > max_tracks:
        keep = np.random.default_rng(seed).choice(len(out), max_tracks, replace=False)
        out = [out[i] for i in keep]
    return out


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(out / f"{name}.png")


def cmd_maps(args):
    style()
    _, index = WK.load_bank(BANK / "eval_bank.pt")
    grids = WK.load_grids(BANK / "eval_bank_grids.npz")
    man = pd.read_csv(D.ROOT / "steps/split_manifests/grouped-seed42.csv")
    steps_train = sorted(man[(man.dataset == "steps") & (man.split == "train")].recording)
    panels = [(s, grids[index[f"preview:{s}"]], [WK._eth_path(r) for r in WK.SAME_FRAME[s]]) for s in ("eth", "hotel", "univ", "zara1")]
    panels.append(("steps", grids[index["steps"]], [D.ROOT / "steps/converted" / f"{r}.traj.parquet" for r in steps_train]))
    fig, axes = plt.subplots(1, 5, figsize=(7.2 * 1.6, 2.6 * 1.3))
    for ax, (scene, grid, paths) in zip(axes, panels):
        draw_map(ax, grid)
        for t in tracks_of(paths, max_tracks=600):
            ax.plot(t[:, 0], t[:, 1], color=OKABE_ITO[0], lw=0.35, alpha=0.25, zorder=3)
        name = SCENE_NAMES[scene] if scene != "zara1" else "Zara (zara1 / zara2)"
        share = grid.obstacle.sum() / max(1, grid.hull.sum())
        ax.set_title(f"{name}\n{100 * share:.0f}% of the hull non-walkable", color=INK)
        scale_bar(ax)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=OBST, label="non-walkable (never walked, inside hull)"),
               Patch(facecolor=FLOOR, edgecolor="#d6d6d2", label="walkable (visited + 0.3 m)"),
               Patch(facecolor="white", edgecolor="#c8c8c4", hatch="////", label="outside hull: unknown, treated walkable"),
               plt.Line2D([], [], color=INK, ls="--", lw=0.6, label="convex hull of map sources"),
               plt.Line2D([], [], color=OKABE_ITO[0], lw=0.8, alpha=0.6, label="recorded trajectories")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Walkability maps (0.25 m grid). ETH/UCY: all recordings of the scene (preview; evaluation maps leave the window out). "
                 "STEPS: train recordings", fontsize=FS + 0.5, color=INK, y=1.10)
    save(fig, args.out / "figures", "maps_overview")

    # leave-out example: one ETH/UCY window's evaluation map vs the full preview
    import paper_bench as PB
    wins = {w.scene_id: w for w in PB.window_set("ethucy")}
    sid = args.example or "zara2-crowds_zara02-641"
    w = wins[sid]
    scene = w.dataset
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (title, grid) in zip(axes, [("All recordings of the scene (preview)", grids[index[f"preview:{scene}"]]),
                                         (f"Evaluation map of window {sid}\n(evaluated period ± 20 s and cohort tracks removed)", grids[index[sid]])]):
        lim = draw_map(ax, grid)
        for a in range(len(w.agent_ids)):
            p = np.concatenate([w.obs[a], w.future[a]])
            ax.plot(p[:, 0], p[:, 1], color=OKABE_ITO[1], lw=0.9, zorder=4)
            ax.scatter(*w.obs[a, -1], s=6, color=OKABE_ITO[1], zorder=5, linewidths=0)
        ax.set_title(title, color=INK, fontsize=FS + 0.5)
        scale_bar(ax)
    save(fig, args.out / "figures", "map_leaveout_example")


ROW_LABEL = {"ground_truth": "Real (replay)", "cv": "Const. velocity", "sfm": "SFM †", "orca": "ORCA †", "socialvae": "SocialVAE",
             "goal_straight": "Straight to goal †", "stream_nogoal_nofilter": "STREAM goal-free", "stream_goal_nofilter": "STREAM †",
             "stream_goal_ftctl": "STREAM † + FT (no map)", "stream_goal_map": "STREAM † + map"}
ROW_COLOUR = {"ground_truth": INK, "cv": GREY, "sfm": "#9aa0aa", "orca": "#7c828c", "socialvae": OKABE_ITO[3],
              "goal_straight": OKABE_ITO[5], "stream_nogoal_nofilter": OKABE_ITO[4], "stream_goal_nofilter": OKABE_ITO[0],
              "stream_goal_ftctl": OKABE_ITO[6], "stream_goal_map": OKABE_ITO[2]}


def bars(ax, st, rows, metric, horizon, scale=100.0, xlabel=""):
    d = st[(st.metric == metric) & (st.horizon_s == horizon)].set_index("row")
    rows = [r for r in rows if r in d.index]
    y = np.arange(len(rows))[::-1]
    v = d.loc[rows, "value"].to_numpy() * scale
    lo, hi = d.loc[rows, "ci_low"].to_numpy() * scale, d.loc[rows, "ci_high"].to_numpy() * scale
    ax.barh(y, v, color=[ROW_COLOUR[r] for r in rows], height=0.62, alpha=0.9)
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    if "ground_truth" in rows:
        ax.axvline(d.loc["ground_truth", "value"] * scale, color=INK, lw=0.6, ls=":", zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([ROW_LABEL[r] for r in rows])
    ax.set_xlabel(xlabel); ax.set_xlim(left=0)
    sns.despine(ax=ax)
    ax.set_facecolor("white")


def cmd_offwalk(args):
    style()
    rows = ["ground_truth", "cv", "sfm", "orca", "socialvae", "goal_straight", "stream_nogoal_nofilter", "stream_goal_nofilter",
            "stream_goal_ftctl", "stream_goal_map"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="row")
    for i, (set_name, title) in enumerate([("ethucy", "ETH/UCY (549 windows)"), ("steps", "STEPS held-out (600 windows)")]):
        st = pd.read_csv(args.stats_dir / set_name / "offwalk_stats.csv")
        for j, h in enumerate((8.0, 20.0)):
            ax = axes[i, j]
            bars(ax, st, rows, "off_ever", h, xlabel=f"agents ever in a non-walkable cell by {h:g} s (%)")
            ax.set_title(f"{title}, {h:g} s", color=INK)
    fig.suptitle("Off-walkable rate (95% block-bootstrap CI; dotted line = real data, the map's false-positive level)",
                 fontsize=FS + 0.5, color=INK)
    fig.tight_layout()
    save(fig, args.out / "figures", args.name or "offwalk_rates")


def cmd_examples(args):
    """Example rollouts with agents entering non-walkable cells (ETH/UCY evaluation maps)."""
    import paper_bench as PB
    style()
    _, index = WK.load_bank(BANK / "eval_bank.pt")
    grids = WK.load_grids(BANK / "eval_bank_grids.npz")
    wins = {w.scene_id: w for w in PB.window_set("ethucy")}
    per = pd.read_csv(args.stats_dir / "ethucy/offwalk_per_window.csv.gz")
    panels = []
    for method, seed in [(m.split(":")[0], int(m.split(":")[1])) for m in args.methods.split(",")]:
        f = per[(per.method == method) & (per.seed == seed) & (per.horizon_s == 8.0)].copy()
        f["entered"] = f.off_ever_n - f.start_off_n       # agents that start walkable and enter a non-walkable cell
        f = f[(f.start_off_n == 0) & (f.entered > 0)].sort_values(["entered", "cohort"], ascending=False)
        cands = [s for s in f.scene_id if s not in [p[2] for p in panels]]
        pick = cands[min(args.rank, len(cands) - 1)] if method.startswith("stream_") else cands[0]
        panels.append((method, seed, pick))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (method, seed, sid) in zip(axes, panels):
        w = wins[sid]
        g = grids[index[sid]]
        traj = np.load(args.traj / f"{method}_r{seed}.npz")[sid]
        sc = w.scored(20) if w.scored(20).any() else w.obs_valid.all(1)
        pts = np.concatenate([w.obs[sc].reshape(-1, 2), traj[sc, :20].reshape(-1, 2)])
        pts = pts[np.isfinite(pts).all(1)]
        cx, cy = pts.mean(0)
        half = max(5.0, 0.5 * np.ptp(pts, 0).max() + 1.5)
        lim = ((cx - half, cx + half), (cy - half, cy + half))
        draw_map(ax, g, lim=lim)
        for a in np.flatnonzero(sc):
            ax.plot(w.future[a, :20, 0], w.future[a, :20, 1], color=GREY, lw=0.8, ls=(0, (2.4, 1.6)), zorder=3)
            ax.plot(w.obs[a, :, 0], w.obs[a, :, 1], color=INK, lw=0.7, alpha=0.4, zorder=3)
            p = np.concatenate([w.obs[a, -1:], traj[a, :20]])
            off = g.lookup(traj[a, :20])
            col = ALERT if off.any() else ROW_COLOUR.get(PB.model_of(method)[0], OKABE_ITO[0])
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.0, zorder=4)
            ax.scatter(traj[a, :20][off, 0], traj[a, :20][off, 1], s=9, color=ALERT, marker="x", linewidths=0.8, zorder=5)
            ax.scatter(*w.obs[a, -1], s=8, color=INK, zorder=5, linewidths=0)
        name = ROW_LABEL.get(PB.model_of(method)[0], method)
        ax.set_title(f"{name}  ·  {sid}", color=INK, fontsize=FS + 0.5)
        scale_bar(ax)
    handles = [plt.Line2D([], [], color=ALERT, lw=1.0, marker="x", ms=4, label="simulated, enters non-walkable cells"),
               plt.Line2D([], [], color=OKABE_ITO[0], lw=1.0, label="simulated, stays walkable (method colour)"),
               plt.Line2D([], [], color=GREY, lw=0.8, ls=(0, (2.4, 1.6)), label="recorded future"),
               plt.Line2D([], [], color=INK, lw=0.7, alpha=0.4, label="observed history")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("First 8 s of closed-loop rollouts on the window's leakage-safe map", fontsize=FS + 0.5, color=INK)
    save(fig, args.out / "figures", args.name or "offwalk_examples")


CMP_ROWS = ["stream_goal_nofilter", "stream_goal_ftctl", "stream_goal_map"]


def cmd_compare(args):
    """Pooled values with 95% CIs for STREAM †, the no-map fine-tune control and + map (ETH/UCY, STEPS), and a forest
    plot of the paired per-seed differences."""
    style()
    panels = [("ade", (4.8, 8.0, 12.0), "ADE (m)", 1), ("contact20", (8.0,), "contact < 0.2 m @ 8 s (%)", 100),
              ("contact40", (8.0,), "contact < 0.4 m @ 8 s (%)", 100), ("off_ever", (8.0, 20.0), "agents ever off-walkable (%)", 100)]
    fig, axes = plt.subplots(2, len(panels), figsize=(7.2 * 1.35, 4.4))
    for i, set_name in enumerate(("ethucy", "steps")):
        st = pd.read_csv(args.out / f"summary_{set_name}.csv")
        for j, (metric, hs, xl, k) in enumerate(panels):
            ax = axes[i, j]
            for r, row in enumerate(CMP_ROWS):
                for t, h in enumerate(hs):
                    d = st[(st.row == row) & (st.metric == metric) & (st.horizon_s == h)]
                    if d.empty:
                        continue
                    x = t + (r - 1) * 0.22
                    v, lo, hi = k * d.value.iloc[0], k * d.ci_low.iloc[0], k * d.ci_high.iloc[0]
                    ax.errorbar([x], [v], yerr=[[v - lo], [hi - v]], fmt="o", ms=3.5, color=ROW_COLOUR[row], elinewidth=0.9,
                                capsize=2, label=ROW_LABEL[row] if (i, j, t) == (0, 0, 0) else None)
            gt = st[(st.row == "ground_truth") & (st.metric == metric)]
            if metric != "ade" and not gt.empty:
                for t, h in enumerate(hs):
                    g = gt[gt.horizon_s == h]
                    if not g.empty:
                        ax.hlines(k * g.value.iloc[0], t - 0.4, t + 0.4, color=INK, lw=0.7, ls=":")
            ax.set_xticks(range(len(hs))); ax.set_xticklabels([f"{h:g} s" for h in hs])
            ax.set_ylabel(xl); ax.set_facecolor("white"); sns.despine(ax=ax)
            ax.set_title({"ethucy": "ETH/UCY", "steps": "STEPS"}[set_name], color=INK, fontsize=FS + 0.5)
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("STREAM † vs + walkability map (pooled over 3 training seeds × 2 rollout seeds; 95% block-bootstrap CI; "
                 "dotted = real data)", fontsize=FS + 0.5, color=INK)
    fig.tight_layout()
    save(fig, args.out / "figures", "compare_rows")

    # forest plot of paired differences
    sel = [("ade", 4.8, "ADE 4.8 s (m)", 1), ("ade", 8.0, "ADE 8 s (m)", 1), ("ade", 12.0, "ADE 12 s (m)", 1),
           ("contact20", 8.0, "contact < 0.2 m (pp)", 100), ("contact40", 8.0, "contact < 0.4 m (pp)", 100),
           ("goal_reached", -1.0, "goal reached (pp)", 100), ("frozen", -1.0, "freezing (pp)", 100),
           ("off_ever", 8.0, "off-walkable 8 s (pp)", 100), ("off_ever", 20.0, "off-walkable 20 s (pp)", 100)]
    pairs = [("stream_goal_map", "stream_goal_nofilter", "+ map − STREAM †"), ("stream_goal_map", "stream_goal_ftctl", "+ map − FT control")]
    fig, axes = plt.subplots(2, len(sel), figsize=(7.2 * 1.6, 4.0))
    for i, set_name in enumerate(("ethucy", "steps")):
        pr = pd.read_csv(args.out / f"paired_{set_name}.csv")
        pr = pr[pr.set == set_name]
        for j, (metric, h, title, k) in enumerate(sel):
            ax = axes[i, j]
            for pi, (a, b, lab) in enumerate(pairs):
                g = pr[(pr.a == a) & (pr.b == b) & (pr.metric == metric) & (pr.horizon_s == h)]
                for s_, x in g.groupby("model_seed"):
                    y = pi * 4 + s_
                    v, lo, hi = k * x.a_minus_b.iloc[0], k * x.ci_low.iloc[0], k * x.ci_high.iloc[0]
                    col = OKABE_ITO[2] if pi == 0 else OKABE_ITO[6]
                    ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt="o", ms=3, color=col, elinewidth=0.9, capsize=1.5)
            ax.axvline(0, color=INK, lw=0.6)
            ax.set_yticks([2, 6] if j == 0 else []); ax.set_yticklabels([p[2] for p in pairs] if j == 0 else [])
            ax.invert_yaxis(); ax.set_facecolor("white"); sns.despine(ax=ax, left=j != 0)
            ax.set_title(title, fontsize=FS, color=INK)
            ax.tick_params(axis="x", labelsize=FS - 1)
        axes[i, 0].set_ylabel({"ethucy": "ETH/UCY", "steps": "STEPS"}[set_name], color=INK)
    fig.suptitle("Paired differences per training seed (1, 2, 3 top to bottom), 95% block-bootstrap CI", fontsize=FS + 0.5, color=INK)
    fig.tight_layout()
    save(fig, args.out / "figures", "compare_paired")


def cmd_beforeafter(args):
    """Same windows, same rollout seed: STREAM † vs STREAM † + map on the window's evaluation map."""
    import paper_bench as PB
    style()
    _, index = WK.load_bank(BANK / "eval_bank.pt")
    grids = WK.load_grids(BANK / "eval_bank_grids.npz")
    wins = {w.scene_id: w for w in PB.window_set("ethucy")}
    tdir = args.out / "ethucy/trajectories"
    k = args.seed_model
    rows = [f"stream_goal_nofilter_s{k}", f"stream_goal_map_s{k}"]
    A = np.load(tdir / f"{rows[0]}_r0.npz"); B = np.load(tdir / f"{rows[1]}_r0.npz")
    if args.scene:
        scenes = args.scene.split(",")
    else:   # windows where STREAM † agents enter non-walkable cells within 8 s (starting walkable), most first
        cand = []
        for sid, w in wins.items():
            g = grids[index[sid]]
            sc = w.scored(20)
            if not sc.any():
                continue
            ok = ~g.lookup(w.obs[:, -1])
            na = (g.lookup(A[sid][:, :20]).any(1) & sc & ok).sum()
            nb = (g.lookup(B[sid][:, :20]).any(1) & sc & ok).sum()
            if na:
                cand.append((na - nb, na, sid))
        cand.sort(reverse=True)
        scenes = [c[2] for c in cand[:3]]
    fig, axes = plt.subplots(len(scenes), 2, figsize=(7.2, 3.3 * len(scenes)))
    axes = np.atleast_2d(axes)
    for r, sid in enumerate(scenes):
        w, g = wins[sid], grids[index[sid]]
        sc = w.scored(20) if w.scored(20).any() else w.obs_valid.all(1)
        pts = np.concatenate([w.obs[sc].reshape(-1, 2), A[sid][sc, :20].reshape(-1, 2), B[sid][sc, :20].reshape(-1, 2)])
        pts = pts[np.isfinite(pts).all(1)]
        cx, cy = pts.mean(0)
        half = max(5.0, 0.5 * np.ptp(pts, 0).max() + 1.5)
        for c, (row, T) in enumerate(zip(rows, (A, B))):
            ax = axes[r, c]
            draw_map(ax, g, lim=((cx - half, cx + half), (cy - half, cy + half)))
            n_off = 0
            for a in np.flatnonzero(sc):
                ax.plot(w.future[a, :20, 0], w.future[a, :20, 1], color=GREY, lw=0.8, ls=(0, (2.4, 1.6)), zorder=3)
                p = np.concatenate([w.obs[a, -1:], T[sid][a, :20]])
                off = g.lookup(T[sid][a, :20])
                n_off += int(off.any())
                ax.plot(p[:, 0], p[:, 1], color=ALERT if off.any() else ROW_COLOUR[PB.model_of(row)[0]], lw=1.0, zorder=4)
                ax.scatter(T[sid][a, :20][off, 0], T[sid][a, :20][off, 1], s=9, color=ALERT, marker="x", linewidths=0.8, zorder=5)
                ax.scatter(*w.obs[a, -1], s=8, color=INK, zorder=5, linewidths=0)
            ax.set_title(f"{ROW_LABEL[PB.model_of(row)[0]]} (seed {k}, rollout 0) · {sid}\n{n_off} agent(s) enter non-walkable cells",
                         color=INK, fontsize=FS)
            scale_bar(ax)
    fig.suptitle("Before / after: first 8 s, same windows and rollout seed", fontsize=FS + 0.5, color=INK)
    fig.tight_layout()
    save(fig, args.out / "figures", "before_after")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["maps", "offwalk", "examples", "compare", "beforeafter"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--example")
    p.add_argument("--stats-dir", type=Path)
    p.add_argument("--traj", type=Path)
    p.add_argument("--methods", default="stream_goal_nofilter_s1:0,socialvae:0")
    p.add_argument("--scene")
    p.add_argument("--name")
    p.add_argument("--seed-model", type=int, default=1)
    p.add_argument("--rank", type=int, default=0, help="examples: STREAM panel takes the rank-th candidate window")
    args = p.parse_args(argv)
    {"maps": cmd_maps, "offwalk": cmd_offwalk, "examples": cmd_examples, "compare": cmd_compare,
     "beforeafter": cmd_beforeafter}[args.stage](args)


if __name__ == "__main__":
    main()
