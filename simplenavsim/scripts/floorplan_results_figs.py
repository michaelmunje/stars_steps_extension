"""Checkpoint-B figures (results/floorplan_2026-12-04/figures): bar charts of the closed-loop STEPS metrics and the
probe metrics (4 variants, training-seed dots), probe rollouts over the plan (no map vs map, with / without the wall
constraint) and one constrained rollout next to a wall. Called by ``floorplan_bench.py figures``."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import floorplan_bench as B  # noqa: E402
import floorplan_figs as FF  # noqa: E402
from paper_figure_qual import FS, INK  # noqa: E402

FIG = B.OUT / "figures"
NAMES = {"fp_nomap": "STREAM †\n(no map)", "fp_map": "STREAM †\n+ floor plan", "fp_nomap_wall": "no map\n+ wall constraint",
         "fp_map_wall": "floor plan\n+ wall constraint"}
COL = {"fp_nomap": "#D55E00", "fp_map": "#0072B2", "fp_nomap_wall": "#E69F00", "fp_map_wall": "#56B4E9"}


def plan_layers():
    occ = np.load(FF.EXP / "steps_frame_occupancy_0p1.npz")
    return occ["cls"], (float(occ["x0"]), float(occ["y0"]), float(occ["res"])), dict(np.load(FF.EXP / "steps_frame_geometry.npz"))


def bars(ax, vals: dict, seeds: dict, title, scale=1.0, ref=None):
    xs = np.arange(len(B.ARMS))
    for i, arm in enumerate(B.ARMS):
        if arm not in vals:
            continue
        v, lo, hi = vals[arm]
        ax.bar(i, v * scale, color=COL[arm], width=0.7, zorder=2)
        if np.isfinite(lo):
            ax.errorbar(i, v * scale, yerr=[[max(0, (v - lo) * scale)], [max(0, (hi - v) * scale)]], color=INK, lw=0.8, capsize=2, zorder=3)
        s = [x * scale for x in seeds.get(arm, []) if np.isfinite(x)]
        ax.scatter(np.full(len(s), i) + np.linspace(-0.12, 0.12, len(s)), s, s=7, color="white", edgecolor=INK, lw=0.5, zorder=4)
    if ref is not None:
        ax.axhline(ref * scale, color=INK, ls=":", lw=0.8, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([NAMES[a] for a in B.ARMS], fontsize=FS - 1.5, rotation=0)
    ax.set_title(title, fontsize=FS, color=INK)
    ax.tick_params(axis="y", labelsize=FS - 1)


def fig_steps():
    lv = pd.read_csv(B.OUT / "steps/metrics/levels.csv")
    kin = pd.read_csv(B.OUT / "steps/metrics/kinematics_8s.csv")
    spec = [("ade", 8.0, "ADE 8 s (m)", 1), ("contact40", 8.0, "Contacts < 0.4 m\n8 s (% agents)", 100),
            ("goal_reached", -1.0, "Goal reached (%)", 100), ("frozen", -1.0, "Freezing (%)", 100),
            ("wall_ever", 20.0, "Ever inside a wall\n20 s (% agents)", 100), ("wall_steps", 20.0, "Agent-steps inside\na wall, 20 s (%)", 100),
            ("modified", 20.0, "Steps modified by\nthe constraint (%)", 100), ("speed_w1", None, "Speed W1 8 s (m/s)", 1)]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.0), gridspec_kw={"hspace": 0.75, "wspace": 0.35})
    for ax, (metric, h, title, scale) in zip(axes.ravel(), spec):
        vals, seeds = {}, {}
        if metric == "speed_w1":
            k = kin[kin.quantity == "speed"]
            for arm in B.ARMS:
                v = k[k.model == arm].w1.to_numpy()
                if len(v):
                    vals[arm], seeds[arm] = (v.mean(), np.nan, np.nan), list(v)
            bars(ax, vals, seeds, title, scale)
            continue
        f = lv[(lv.metric == metric) & (lv.horizon_s == h)]
        for arm in B.ARMS:
            r = f[f.row == arm]
            if len(r):
                vals[arm] = (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0])
                seeds[arm] = [f[f.row == f"{arm}_s{k}"].value.iloc[0] for k in B.PB.SEEDS if (f.row == f"{arm}_s{k}").any()]
        gt = f[f.row == "ground_truth"]
        bars(ax, vals, seeds, title, scale, ref=gt.value.iloc[0] if len(gt) and metric != "modified" else None)
    fig.suptitle("Held-out STEPS, closed loop (600 windows; bars: pooled over 3 training seeds x 5 rollouts, 95 % block-bootstrap CI;"
                 " dots: training seeds; dotted: replay)", fontsize=FS, color=INK)
    FF.save(fig, "f_steps_bars")


def fig_probe():
    lv = pd.read_csv(B.OUT / "probe/levels.csv")
    spec = [("enters_wall", "Enters a wall (% runs)", 100), ("reached", "Reaches goal\nin 12 s (%)", 100),
            ("detour", "Detour ratio\n(arriving runs)", 1), ("min_clearance", "Min. clearance\nto walls (m)", 1),
            ("time_sliding", "Time sliding along\nwalls (s)", 1)]
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.6), gridspec_kw={"wspace": 0.4})
    for ax, (metric, title, scale) in zip(axes, spec):
        f = lv[lv.metric == metric]
        vals = {a: (f[f.row == a]["mean"].iloc[0], f[f.row == a].lo.iloc[0], f[f.row == a].hi.iloc[0]) for a in B.ARMS if (f.row == a).any()}
        seeds = {a: [f[f.row == a][f"s{k}"].iloc[0] for k in B.PB.SEEDS if f"s{k}" in f] for a in vals}
        bars(ax, vals, seeds, title, scale)
    n = int(lv.n.max())
    fig.suptitle(f"Floor-plan obstacle probe ({n} cases: goal behind a plan wall; 95 % bootstrap CI over cases; dots: training seeds)",
                 fontsize=FS, color=INK, y=1.08)
    FF.save(fig, "g_probe_bars")


def _probe_runs(seed=1, r=0):
    out = {}
    for arm in B.ARMS:
        p = B.OUT / f"probe/trajectories/{arm}_s{seed}_r{r}.npz"
        if p.exists():
            out[arm] = np.load(p)
    return out


def fig_probe_rollouts(seed=1, r=0, n=3):
    cls, meta, geom = plan_layers()
    cases = pd.read_csv(B.OUT / "probe/cases.csv")
    per = pd.read_csv(B.OUT / "probe/per_case.csv")
    s = per[(per.seed == seed) & (per.rollout == r)].pivot_table(index="case", columns="row", values="enters_wall")
    s2 = per[(per.seed == seed) & (per.rollout == r)].pivot_table(index="case", columns="row", values="reached")
    good = s[(s.get("fp_nomap", 0) == 1) & (s.get("fp_map", 1) == 0)].index.tolist()
    rest = s[(s.get("fp_nomap", 0) == 1)].index.tolist()
    pick = (good + [c for c in rest if c not in good] + s.index.tolist())[:n]
    runs = _probe_runs(seed, r)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), gridspec_kw={"wspace": 0.05})
    for ax, case in zip(np.atleast_1d(axes), pick):
        c = cases.set_index("case").loc[case]
        i = int(c["agent"])
        st, gl = np.array([c.start_x, c.start_y]), np.array([c.goal_x, c.goal_y])
        FF.draw_plan(ax, cls, meta, geom)
        for arm, f in runs.items():
            t = np.concatenate([st[None], f[case][i]])
            ax.plot(t[:, 0], t[:, 1], color=COL[arm], lw=1.4, zorder=6, label=NAMES[arm].replace("\n", " "))
            others = np.delete(f[case], i, axis=0)
            if arm == "fp_nomap":
                for o in others:
                    ax.plot(o[:, 0], o[:, 1], color="#bbbbbb", lw=0.5, zorder=5)
        ax.plot(*np.stack([st, gl]).T, color=INK, ls=":", lw=0.8, zorder=5)
        ax.scatter(*st, s=25, color=INK, zorder=7, marker="o")
        ax.scatter(*gl, s=60, color="#2a7f62", zorder=7, marker="*")
        cen = (st + gl) / 2
        ax.set_xlim(cen[0] - 5, cen[0] + 5); ax.set_ylim(cen[1] - 5, cen[1] + 5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ex = ", ".join(f"{a.removeprefix('fp_')}: {'in wall' if s.loc[case].get(a, 0) else 'clear'}"
                       f"{'/goal' if s2.loc[case].get(a, 0) else ''}" for a in B.ARMS if a in s.columns)
        ax.set_title(f"{case} (seed {seed}, rollout {r})\n{ex}", fontsize=FS - 1.5, color=INK)
        FF.scale_bar(ax)
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=FS - 1)
    FF.save(fig, "h_probe_rollouts")


def fig_constraint(seed=1, r=0):
    """The probe case where the unconstrained no-map rollout spends most steps inside walls, next to the same rollout
    seed with the wall constraint (steps where it slid highlighted)."""
    cls, meta, geom = plan_layers()
    cases = pd.read_csv(B.OUT / "probe/cases.csv").set_index("case")
    a = np.load(B.OUT / f"probe/trajectories/fp_nomap_s{seed}_r{r}.npz")
    b = np.load(B.OUT / f"probe/trajectories/fp_nomap_wall_s{seed}_r{r}.npz")
    g = B.FP.steps_grid("wall")
    best, score = None, -1
    for case, c in cases.iterrows():
        i = int(c["agent"])
        ins = B.inside_steps(g, np.array([[c.start_x, c.start_y]]), a[case][i][None])[0].sum()
        sl = b[case + "|slid"][i].sum()
        if ins > 0 and sl > 0 and ins + sl > score:
            best, score = case, ins + sl
    if best is None:
        return
    c = cases.loc[best]
    i = int(c["agent"])
    st, gl = np.array([c.start_x, c.start_y]), np.array([c.goal_x, c.goal_y])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), gridspec_kw={"wspace": 0.05})
    for ax, (f, title, col) in zip(axes, ((a, "no wall constraint (before)", COL["fp_nomap"]),
                                          (b, "with the test-time wall constraint (after)", COL["fp_nomap_wall"]))):
        FF.draw_plan(ax, cls, meta, geom)
        t = np.concatenate([st[None], f[best][i]])
        ax.plot(t[:, 0], t[:, 1], color=col, lw=1.6, zorder=6)
        ax.scatter(t[1:, 0], t[1:, 1], s=6, color=col, zorder=6)
        if best + "|slid" in f.files:
            sl = f[best + "|slid"][i].astype(bool)
            ax.scatter(t[1:][sl, 0], t[1:][sl, 1], s=22, facecolor="none", edgecolor=INK, lw=0.8, zorder=7, label="step slid along a wall")
            ax.legend(loc="lower left", frameon=False, fontsize=FS - 1)
        ins = B.inside_steps(g, st[None], f[best][i][None])[0]
        ax.scatter(f[best][i][ins, 0], f[best][i][ins, 1], s=22, marker="x", color="#d1495b", zorder=8)
        ax.scatter(*st, s=25, color=INK, zorder=7)
        ax.scatter(*gl, s=60, color="#2a7f62", marker="*", zorder=7)
        cen = (st + gl) / 2
        ax.set_xlim(cen[0] - 4.5, cen[0] + 4.5); ax.set_ylim(cen[1] - 4.5, cen[1] + 4.5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title}\n{int(ins.sum())} steps touching a wall (red x: position after such a step)", fontsize=FS, color=INK)
        FF.scale_bar(ax)
    fig.suptitle(f"STREAM † (no map), probe case {best}, training seed {seed}, same rollout seed {r}", fontsize=FS, color=INK)
    FF.save(fig, "i_wall_constraint_example")


def main():
    FF.theme()
    for f in (fig_steps, fig_probe, fig_probe_rollouts, fig_constraint):
        try:
            f()
        except Exception as e:   # a missing input must not block the other figures
            print("figure failed:", f.__name__, repr(e))


if __name__ == "__main__":
    main()
