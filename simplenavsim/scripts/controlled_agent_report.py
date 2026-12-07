"""Tables (markdown) and figures of results/controlled_agent_2026-12-07 from the ``controlled_agent.py stats`` CSVs.

    python simplenavsim/scripts/controlled_agent_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controlled_agent as C  # noqa: E402

OUT = C.OUT
FIG = OUT / "figures"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]   # fixed categorical order
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK, MUTED = "#0b0b0b", "#52514e"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)


def cell(r, nd=3):
    return f"{r.value:+.{nd}f} [{r.ci_low:+.{nd}f}, {r.ci_high:+.{nd}f}]"


def ade_tables(a, rule="most", h=8.0):
    lines = []
    for s, sname in C.SETS.items():
        f = a[(a.set == s) & (a.rule == rule) & (a.horizon_s == h)]
        if f.empty:
            continue
        lines += [f"\n**{sname}**, rule `{rule}`, {h:g} s. ADE (m) of the other scored agents; differences are paired, pooled "
                  "over training seeds [95% block-bootstrap CI]; *claim* = CI excludes 0 with the same sign in every training "
                  "seed (deterministic methods and SocialVAE: one model).\n",
                  "| Method | slice | agents | ADE free | ADE seen | ADE blind | seen − blind | claim | seen − free | claim |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in C.ORDER:
            for sl in ("all", "near", "far"):
                g = f[(f.method == m) & (f.slice == sl)]
                if g.empty:
                    continue
                pv = lambda q: g[(g.quantity == q) & (g.model_seed == "pooled")]
                v = {q: pv(f"ade_{q}").value.iloc[0] for q in ("free", "seen", "blind")}
                out = []
                for q in ("seen-blind", "seen-free"):
                    r = pv(q).iloc[0]
                    seeds = g[(g.quantity == q) & (g.model_seed != "pooled")]
                    out += [cell(r), C.claim(list(zip(seeds.value, seeds.ci_low, seeds.ci_high)))]
                lines.append(f"| {C.LABEL[m]} | {sl} | {int(g.agents.iloc[0])} | {v['free']:.3f} | {v['seen']:.3f} | "
                             f"{v['blind']:.3f} | " + " | ".join(out) + " |")
    return "\n".join(lines)


def did_table(a, rule="most"):
    lines = ["| Set | Method | horizon (s) | DiD seen−blind (near − far) | claim | DiD seen−free (near − far) | claim |",
             "|---|---|---|---|---|---|---|"]
    for s, sname in C.SETS.items():
        for m in C.ORDER:
            for h in (4.8, 8.0, 12.0):
                g = a[(a.set == s) & (a.rule == rule) & (a.method == m) & (a.horizon_s == h) & (a.slice == "near-far")]
                if g.empty:
                    continue
                out = []
                for q in ("did_seen-blind", "did_seen-free"):
                    r = g[(g.quantity == q) & (g.model_seed == "pooled")].iloc[0]
                    seeds = g[(g.quantity == q) & (g.model_seed != "pooled")]
                    out += [cell(r), C.claim(list(zip(seeds.value, seeds.ci_low, seeds.ci_high)))]
                lines.append(f"| {s} | {C.LABEL[m]} | {h:g} | " + " | ".join(out) + " |")
    return "\n".join(lines)


def horizon_table(a, rule):
    lines = ["| Set | Method | seen − blind 4.8 s | seen − blind 8 s | seen − blind 12 s | claim (8 s) |", "|---|---|---|---|---|---|"]
    for s in C.SETS:
        for m in C.ORDER:
            g = a[(a.set == s) & (a.rule == rule) & (a.method == m) & (a.slice == "near") & (a.quantity == "seen-blind")]
            if g.empty:
                continue
            row = [cell(g[(g.horizon_s == h) & (g.model_seed == "pooled")].iloc[0]) for h in (4.8, 8.0, 12.0)]
            s8 = g[(g.horizon_s == 8.0) & (g.model_seed != "pooled")]
            lines.append(f"| {s} | {C.LABEL[m]} | " + " | ".join(row) + f" | {C.claim(list(zip(s8.value, s8.ci_low, s8.ci_high)))} |")
    return "\n".join(lines)


def fig_distance(a, rule="most", h=8.0):
    bins = list(C.BINS)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for c, s in enumerate(C.SETS):
        for r, q in enumerate(("seen-blind", "seen-free")):
            ax = axes[r, c]
            style(ax)
            ax.axhline(0, color=MUTED, lw=0.8)
            ms = [m for m in C.ORDER if m in set(a.method)]
            for k, m in enumerate(ms):
                g = a[(a.set == s) & (a.rule == rule) & (a.horizon_s == h) & (a.method == m) & (a.quantity == q) &
                      (a.model_seed == "pooled")].set_index("slice").reindex(bins)
                x = np.arange(len(bins)) + (k - (len(ms) - 1) / 2) * 0.1
                ax.errorbar(x, g.value, yerr=[g.value - g.ci_low, g.ci_high - g.value], fmt=MARKERS[k], ms=5, lw=1.2,
                            capsize=2, color=COLORS[k], label=C.LABEL[m])
            ax.set_xticks(range(len(bins)), [b.replace("d", "") + " m" for b in bins])
            ax.set_title(f"{C.SETS[s]}: ADE {q.replace('-', ' − ')} (m)", fontsize=9, color=INK, loc="left")
            if r == 1:
                ax.set_xlabel("recorded closest approach to the controlled agent", fontsize=8, color=MUTED)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle(f"Others' ADE at {h:g} s by distance to the controlled agent (negative = seeing / replaying it helps)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"ade_vs_distance_{rule}.{ext}", dpi=160)
    plt.close(fig)


def probe_table(p, ex="exposed (<1 m)"):
    cols = ["reacted", "lateral_dev", "speed_change", "clearance_gain", "contact", "contact_noreact", "onset_dist"]
    lines = []
    for s, sname in C.SETS.items():
        f = p[(p.set == s) & (p.exposure == ex) & (p.model_seed == "pooled")]
        if f.empty:
            continue
        lines += [f"\n**{sname}**, agents whose reference path comes within {ex} of the perturbed controlled agent "
                  "(pooled; 95% CI)\n", "| Perturbation | Method | agents | " + " | ".join(C.PROBE_COLS[c] for c in cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        for cond in C.PERT:
            for m in C.ORDER:
                g = f[(f.cond == cond) & (f.method == m)].set_index("metric")
                if g.empty:
                    continue
                nd = lambda c: 1 if c in ("reacted", "contact", "contact_noreact") else 2
                lines.append(f"| {cond} | {C.LABEL[m]} | {int(g.agents.iloc[0])} | " + " | ".join(
                    f"{g.loc[c].value:.{nd(c)}f} [{g.loc[c].ci_low:.{nd(c)}f}, {g.loc[c].ci_high:.{nd(c)}f}]" for c in cols) + " |")
    return "\n".join(lines)


def probe_claims(p):
    """Per-seed check: exposed-agent reaction rate / lateral deviation of STREAM vs the unexposed control."""
    lines = ["| Set | Perturbation | Method | metric | exposed (<1 m) per seed | unexposed (>5 m) per seed |", "|---|---|---|---|---|---|"]
    for s in C.SETS:
        for cond in C.PERT:
            for m in C.ORDER:
                for metric in ("reacted", "lateral_dev"):
                    g = p[(p.set == s) & (p.cond == cond) & (p.method == m) & (p.metric == metric) & (p.model_seed != "pooled")]
                    if g.empty:
                        continue
                    f = lambda ex: ", ".join(f"{r.value:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]" for r in g[g.exposure == ex].itertuples())
                    lines.append(f"| {s} | {cond} | {C.LABEL[m]} | {metric} | {f('exposed (<1 m)')} | {f('unexposed (>5 m)')} |")
    return "\n".join(lines)


def fig_probe(p):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
    for r, s in enumerate(C.SETS):
        for c, cond in enumerate(C.PERT):
            ax = axes[r, c]
            style(ax)
            ms = [m for m in C.ORDER if m in set(p.method)]
            for k, m in enumerate(ms):
                for e, ex in enumerate(C.EXPOSURE):
                    g = p[(p.set == s) & (p.cond == cond) & (p.method == m) & (p.metric == "lateral_dev") &
                          (p.exposure == ex) & (p.model_seed == "pooled")]
                    if g.empty:
                        continue
                    x = k + (e - 1) * 0.25
                    ax.bar(x, g.value.iloc[0], width=0.23, color=COLORS[k], alpha=[1.0, 0.6, 0.25][e], edgecolor="white", lw=1)
                    ax.errorbar(x, g.value.iloc[0], yerr=[[g.value.iloc[0] - g.ci_low.iloc[0]], [g.ci_high.iloc[0] - g.value.iloc[0]]],
                                color=INK, lw=0.8, capsize=1.5)
            ax.set_xticks(range(len(ms)), [C.LABEL[m].replace(" (@4)", "").replace("SocialVAE + RFT", "SVAE+RFT") for m in ms],
                          rotation=35, ha="right", fontsize=7)
            ax.set_title(f"{s}: {cond}", fontsize=9, loc="left", color=INK)
            if c == 0:
                ax.set_ylabel("lateral deviation vs. replay (m)", fontsize=8, color=MUTED)
    fig.suptitle("Perturbation probe: others' max lateral deviation from their unperturbed rollout\n"
                 "bars per method: exposed < 1 m (solid), 1–3 m (mid), unexposed > 5 m (light)", fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"probe_lateral.{ext}", dpi=160)
    plt.close(fig)


def fig_interaction(it):
    order = [str(b) for b in pd.cut(pd.Series([0.25, 0.75, 1.25, 1.75, 2.5, 4, 10]), C.CLOSE_BINS, right=False)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for c, s in enumerate(C.SETS):
        ax = axes[c]
        style(ax)
        f = it[it.set == s]
        g = f[f.method == "recorded"].set_index("bin").reindex(order)
        ax.plot(range(len(order)), g["mean"], color=INK, lw=2.4, marker="o", ms=6, label="Recorded humans")
        for k, m in enumerate(C.ORDER):
            g = f[f.method == m].set_index("bin").reindex(order)
            if g["mean"].notna().any():
                ax.plot(range(len(order)), g["mean"], color=COLORS[k], lw=1.5, marker=MARKERS[k], ms=5, label=C.LABEL[m])
        ax.set_xticks(range(len(order)), [o.replace("[", "").replace(")", "").replace(", ", "–") for o in order], fontsize=7)
        ax.set_xlabel("closest approach to the controlled agent within 8 s (m)", fontsize=8, color=MUTED)
        ax.set_title(C.SETS[s], fontsize=9, loc="left", color=INK)
    axes[0].set_ylabel("max lateral deviation from own CV path (m)", fontsize=8, color=MUTED)
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"interaction_curve.{ext}", dpi=160)
    plt.close(fig)


def fig_examples(set_name="ethucy", method="stream_goal_nofilter_s1", seed=0):
    """One qualitative example per perturbation. Fixed rule (not chosen by response size): among probe windows with
    <= 10 cohort agents, the one with the most agents whose replay path comes within 1 m of the stopped controlled
    agent; STREAM †, training seed 1, rollout 0. Agents with exposure < 3 m are drawn in colour, the rest in grey."""
    probe = pd.read_csv(OUT / set_name / "metrics" / "probe.csv.gz")
    q = probe[(probe.method == "stream_goal_nofilter") & (probe.model_seed == 1) & (probe.seed == seed)]
    wins = {w.scene_id: w for w in C.P.window_set(set_name)}
    small = [k for k, w in wins.items() if len(w.agent_ids) <= 10]
    counts = q[(q.cond == "stop") & (q.exposure < 1.0) & q.scene_id.isin(small)].groupby("scene_id").size()
    sid = counts.sort_values(kind="stable").index[-1]
    w = wins[sid]
    i = int(C.selection(set_name)[sid].most)
    d = C.tdir(set_name)
    ref = np.load(d / f"{method}__seen_most_r{seed}.npz")[sid]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    others = np.flatnonzero(w.scored(C.H8) & (np.arange(len(w.agent_ids)) != i))
    for ax, cond in zip(axes, C.PERT):
        per = np.load(d / f"{method}__{cond}_r{seed}.npz")[sid]
        exp = q[(q.cond == cond) & (q.scene_id == sid)].set_index("agent").exposure
        style(ax)
        ax.grid(False)
        for j in others:
            col = COLORS[0] if exp.get(j, np.inf) < 3.0 else "#9c9b95"
            ax.plot(*w.obs[j].T, color="#c9c8c2", lw=1)
            ax.plot(*ref[j, :C.H8].T, color=col, lw=1, ls="--", alpha=0.8)
            ax.plot(*per[j, :C.H8].T, color=col, lw=1.6)
            ax.plot(*per[j, C.H8 - 1], marker="o", color=col, ms=4)
        ax.plot(*w.obs[i].T, color="#c9c8c2", lw=1)
        ax.plot(*ref[i, :C.H8].T, color=COLORS[1], lw=1.2, ls="--")
        ax.plot(*per[i, :C.H8].T, color=COLORS[1], lw=2.2)
        ax.plot(*per[i, C.H8 - 1], marker="s", color=COLORS[1], ms=6)
        ax.set_aspect("equal", "datalim")
        ax.set_title(f"{cond}", fontsize=9, loc="left", color=INK)
    axes[0].plot([], [], color=COLORS[1], lw=2.2, label="controlled agent, perturbed (square: 8 s)")
    axes[0].plot([], [], color=COLORS[1], lw=1.2, ls="--", label="controlled agent, recorded replay")
    axes[0].plot([], [], color=COLORS[0], lw=1.6, label="others (STREAM †), perturbed run")
    axes[0].plot([], [], color=COLORS[0], lw=1, ls="--", label="others, replay run (same seed)")
    axes[0].plot([], [], color="#9c9b95", lw=1.6, label="others never within 3 m of it")
    axes[0].plot([], [], color="#c9c8c2", lw=1, label="observed 3.2 s history")
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(f"Perturbation probe, {sid}, 8 s (STREAM †, training seed 1, rollout 0)", fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"probe_example_{set_name}.{ext}", dpi=160)
    plt.close(fig)
    return sid


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(OUT / "ade_stats.csv")
    a["model_seed"] = a.model_seed.astype(str)
    p = pd.read_csv(OUT / "probe_stats.csv")
    p["model_seed"] = p.model_seed.astype(str)
    it = pd.read_csv(OUT / "interaction_stats.csv")
    fig_distance(a, "most")
    fig_distance(a, "rand")
    fig_probe(p)
    fig_interaction(it)
    ex = {s: fig_examples(s) for s in C.SETS if (OUT / s / "metrics" / "probe.csv.gz").exists()}
    sections = {"ade_most_8s": ade_tables(a, "most"), "ade_rand_8s": ade_tables(a, "rand"),
                "ade_most_4.8s": ade_tables(a, "most", 4.8), "ade_most_12s": ade_tables(a, "most", 12.0),
                "did_most": did_table(a, "most"), "did_rand": did_table(a, "rand"),
                "near_horizons_most": horizon_table(a, "most"), "near_horizons_rand": horizon_table(a, "rand"),
                "probe_exposed": probe_table(p), "probe_1to3": probe_table(p, "1-3 m"),
                "probe_unexposed": probe_table(p, "unexposed (>5 m)"), "probe_seeds": probe_claims(p)}
    tdir = OUT / "tables"
    tdir.mkdir(exist_ok=True)
    for k, v in sections.items():
        (tdir / f"{k}.md").write_text(v + "\n")
    print("examples", ex)


if __name__ == "__main__":
    main()
