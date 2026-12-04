"""SocialVAE + closed-loop rollout fine-tuning (results/socialvae_rft_2026-12-04).

    python simplenavsim/scripts/socialvae_rft.py openloop --run x4_s1    # K = 20 open-loop predictions, 5 LOSO folds
    python simplenavsim/scripts/socialvae_rft.py tables                   # closed-loop + open-loop tables, curves
    python simplenavsim/scripts/socialvae_rft.py figures                  # qualitative scene + bar chart

Open loop: the standard ETH/UCY LOSO protocol (``forecast_bench.windows`` ``ethucy_<fold>`` test windows, the
fold's checkpoint, K = 20 plain samples, seed 0, as ``predict_socialvae --method socialvae_official``), scored with
``forecast_bench.protocol``: single-sample ADE/FDE (mean over the 20 draws) and minADE20 / minFDE20, 5-fold mean.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))
E = REPO / "experiments/socialvae_rft"
OUT = REPO / "results/socialvae_rft_2026-12-04"
BENCH = REPO / "experiments/forecast_bench"
FOLDS = ("eth", "hotel", "univ", "zara1", "zara2")


def cmd_openloop(args) -> None:
    from forecast_bench.predict_socialvae import load_model, predict_windows
    from forecast_bench.windows import load

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for fold in FOLDS:
        path = E / "preds" / f"ethucy_{fold}" / f"{args.run}.npz"
        if path.exists():
            continue
        model = load_model(f"ckpt:{E / args.run / fold / 'best.pt'}", device)
        pred = predict_windows(model, load(BENCH / "windows" / f"ethucy_{fold}.npz"), 20, 0, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, pred=pred.astype(np.float32))
        print(fold, args.run, pred.shape, flush=True)


# ----------------------------------------------------------------------------- tables

ROWS = ["ground_truth", "socialvae", "socialvae_rft", "socialvae_rft_x1", "stream_nogoal_nofilter", "stream_goal_nofilter"]
PAIRS = [("socialvae_rft", "socialvae"), ("socialvae_rft_x1", "socialvae"), ("socialvae_rft_x1", "socialvae_rft"),
         ("socialvae_rft", "stream_nogoal_nofilter"), ("socialvae_rft_x1", "stream_nogoal_nofilter"),
         ("socialvae_rft", "stream_goal_nofilter"), ("socialvae_rft_x1", "stream_goal_nofilter"),
         ("stream_nogoal_nofilter", "socialvae"), ("stream_goal_nofilter", "socialvae")]
RUNS = ["x4_s1", "x4_s2", "x4_s3", "x1_s1", "x1_s2", "x1_s3"]
TARGETS = [*FOLDS, "steps"]


def _P():
    sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
    import goal_conditioned as GC
    import paper_bench as P
    import paper_revision as PRV
    return P, PRV, GC


def sanity_rft0() -> list[str]:
    """socialvae_rft0 (RFT code, 0 epochs) vs the existing socialvae row: identical trajectories."""
    lines = ["## Sanity: RFT code with 0 epochs vs the existing `socialvae` row", "",
             "| set | rollout seed | windows | max |difference| (m) |", "|---|---|---|---|"]
    for set_name in ("ethucy", "steps"):
        for p in sorted((OUT / set_name / "trajectories").glob("socialvae_rft0_r*.npz")):
            r = p.stem.rsplit("_r", 1)[1]
            a, b = np.load(p), np.load(OUT / set_name / "trajectories" / f"socialvae_r{r}.npz")
            assert set(a.files) == set(b.files)
            d = max(float(np.abs(a[k] - b[k]).max()) for k in a.files)
            lines.append(f"| {set_name} | {r} | {len(a.files)} | {d:.2e} |")
    return lines


def curves() -> pd.DataFrame:
    rows = []
    for run in ["x4_e0", *RUNS]:
        for t in TARGETS:
            f = E / run / t / "log.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    rows.append({"run": run, "target": t, **json.loads(line)})
    return pd.DataFrame(rows)


def curve_figure(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(context="paper", style="whitegrid", font="DejaVu Sans", rc={"pdf.fonttype": 42})
    df = df[df.run != "x4_e0"].assign(schedule=lambda d: d.run.str[:2].map({"x4": "execute 4", "x1": "execute 1"}),
                                       seed=lambda d: d.run.str[-1])
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(13, 4.6), sharex=True)
    pal = {"execute 4": "#D55E00", "execute 1": "#0072B2"}
    for j, t in enumerate(TARGETS):
        d = df[df.target == t]
        for (sch, seed), g in d.groupby(["schedule", "seed"]):
            g = g.sort_values("epoch")
            axes[0, j].plot(g.epoch, g.val_cl_ade, color=pal[sch], lw=1, alpha=0.9, marker="o", ms=2,
                            label=sch if seed == "1" else None)
            gt = g[g.epoch > 0]
            axes[1, j].plot(gt.epoch, gt.train_loss, color=pal[sch], lw=1, alpha=0.9)
        axes[0, j].set_title({"steps": "STEPS"}.get(t, f"ETH/UCY fold {t}"), fontsize=9)
        axes[1, j].set_xlabel("epoch")
    axes[0, 0].set_ylabel("val closed-loop ADE, 12 steps (m)")
    axes[1, 0].set_ylabel("train loss (rollout + progress\n+ open-loop)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"curves.{ext}", dpi=200)
    plt.close(fig)


def openloop_tables() -> list[str]:
    from forecast_bench.protocol import ci

    (E / "windows").exists() or (E / "windows").symlink_to(BENCH / "windows")
    for fold in FOLDS:
        link = E / "preds" / f"ethucy_{fold}" / "socialvae_official.npz"
        if link.parent.exists() and not link.exists():
            link.symlink_to(BENCH / "preds" / f"ethucy_{fold}" / "socialvae_official.npz")
    methods = ["socialvae_official", "x4_e0", *RUNS]
    pairs = [(m, "socialvae_official") for m in methods[1:]] + [(f"x1_s{k}", f"x4_s{k}") for k in (1, 2, 3)]
    table, diff = ci(methods, pairs, E)
    table.to_csv(OUT / "openloop.csv", index=False)
    diff.to_csv(OUT / "openloop_paired.csv", index=False)
    cols = [("mean_ade", "1-sample ADE"), ("mean_fde", "1-sample FDE"), ("min_ade", "minADE20"), ("min_fde", "minFDE20"),
            ("contact20", "contact < 0.2 m (%)")]
    f = lambda r, k, sc=1: f"{sc * r[k]:.3f} [{sc * r[k + '_lo']:.3f}, {sc * r[k + '_hi']:.3f}]"
    lines = ["## Open loop, ETH/UCY LOSO (5-fold mean, K = 20 samples, seed 0; 95% block-bootstrap CI)", "",
             "1-sample = expected single-sample error (mean over the 20 draws). `socialvae_official` = the official "
             "per-fold checkpoints (before RFT); `x4_e0` = the same weights through the RFT code (must match).", "",
             "| Model | " + " | ".join(n for _, n in cols) + " | per-fold 1-sample ADE (eth/hotel/univ/zara1/zara2) |",
             "|---|" + "---|" * (len(cols) + 1)]
    for _, r in table.iterrows():
        lines.append(f"| {r.method} | " + " | ".join(f(r, k, 100 if k.startswith("contact") else 1) for k, _ in cols)
                     + " | " + "/".join(f"{r[f'mean_ade@{fo}']:.3f}" for fo in FOLDS) + " |")
    for v in ("x4", "x1"):
        rs = table[table.method.str.startswith(v + "_s")]
        if len(rs) == 3:
            lines.append(f"| {v} mean of 3 seeds | " + " | ".join(f"{(100 if k.startswith('contact') else 1) * rs[k].mean():.3f}"
                                                                 f" (sd {(100 if k.startswith('contact') else 1) * rs[k].std():.3f})"
                                                                 for k, _ in cols) + " | |")
    lines += ["", "Paired differences a - b (same bootstrap draws); claim = CI excludes 0 with the same sign in all 3 seeds.", "",
              "| a | b | " + " | ".join(n for _, n in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, r in diff.iterrows():
        lines.append(f"| {r.a} | {r.b} | " + " | ".join(f(r, k, 100 if k.startswith("contact") else 1) for k, _ in cols) + " |")
    for v, b in (("x4", "socialvae_official"), ("x1", "socialvae_official"), ("x1", None)):
        rs = diff[diff.a.str.startswith(v + "_s") & (diff.b == b if b else diff.b.str.startswith("x4_s"))]
        if len(rs) == 3:
            cl = []
            for k, n in cols:
                sg = [np.sign(x[k + "_lo"]) if x[k + "_lo"] * x[k + "_hi"] > 0 else 0 for _, x in rs.iterrows()]
                cl.append(f"{n}: " + (("yes (" + ("+" if sg[0] > 0 else "-") + ")") if sg[0] != 0 and len(set(sg)) == 1 else "no"))
            lines.append(f"\nClaim {v} vs {b or 'x4'}: " + "; ".join(cl))
    return lines


def md(df: pd.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def cmd_tables(args) -> None:
    P, PRV, GC = _P()
    ns = argparse.Namespace(out=OUT)
    for set_name in ("ethucy", "steps"):
        GC._with_set(P, set_name, lambda: PRV.set_table(
            ns, set_name, ROWS, PAIRS, f"Closed loop, {set_name}: SocialVAE + closed-loop RFT vs SocialVAE and STREAM",
            f"closed_loop_{set_name}.md", realism=True))
        # realism numbers for the bar chart
        R = GC._with_set(P, set_name, lambda: PRV.Realism(OUT / set_name / "trajectories"))
        rows = []
        for v in ROWS[1:]:
            ms = [f"{v}_s{k}" for k in P.SEEDS] if P.model_of(f"{v}_s1")[1] else [v]
            if all(sorted((OUT / set_name / "trajectories").glob(f"{m}_r*.npz")) for m in ms):
                rows.append({"row": v, **{k: x for k, x in R.row(v, ms).items() if k not in ("row",)}})
        pd.DataFrame(rows).to_csv(OUT / f"realism_{set_name}.csv", index=False)
    df = curves()
    df.to_csv(OUT / "curves.csv", index=False)
    curve_figure(df)
    sel = []
    for (run, t), g in df.groupby(["run", "target"]):
        b = g.loc[g.val_cl_ade.idxmin()]
        sel.append({"run": run, "target": t, "val_cl_ade_epoch0": float(g[g.epoch == 0].val_cl_ade.iloc[0]),
                    "best_val_cl_ade": b.val_cl_ade, "best_epoch": int(b.epoch), "epochs_run": int(g.epoch.max())})
    sel = pd.DataFrame(sel)
    sel.to_csv(OUT / "selection.csv", index=False)
    lines = sanity_rft0() + ["", "## Selection (12-step closed-loop val ADE, the run's own schedule)", "",
                             md(sel.round(4)), ""] + openloop_tables()
    (OUT / "sanity_selection_openloop.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- figures

BAR_ROWS = {"socialvae": ("SocialVAE (@4)", "#9AA0A6"), "socialvae_rft": ("SocialVAE + RFT (@4)", "#D55E00"),
            "socialvae_rft_x1": ("SocialVAE + RFT (@1)", "#E69F00"),
            "stream_nogoal_nofilter": ("STREAM goal-free", "#0072B2"), "stream_goal_nofilter": ("STREAM †", "#009E73")}


def bar_figure() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(context="paper", style="whitegrid", font="DejaVu Sans", rc={"pdf.fonttype": 42, "axes.edgecolor": "#d6d6d2"})
    metrics = [("ade", 8.0, 1, "ADE 8 s (m)"), ("fde", 8.0, 1, "FDE 8 s (m)"), ("contact20", 8.0, 100, "contact < 0.2 m @ 8 s (%)"),
               ("contact40", 8.0, 100, "contact < 0.4 m @ 8 s (%)"), ("goal_reached", -1.0, 100, "goal reached (%)"),
               ("frozen", -1.0, 100, "freezing (%)"), ("w1_speed", None, 1, "W1 speed (m/s)"), ("w1_nn", None, 1, "W1 NN distance (m)")]
    sets = [("ethucy", "ETH/UCY (549 windows)"), ("steps", "STEPS (600 windows)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 3.0))
    width = 0.8 / len(BAR_ROWS)
    for ax, (metric, h, sc, name) in zip(axes, metrics):
        for i, (set_name, _) in enumerate(sets):
            st = pd.read_csv(OUT / set_name / "metrics/stats.csv")
            rl = pd.read_csv(OUT / f"realism_{set_name}.csv")
            for j, (row, (lab, col)) in enumerate(BAR_ROWS.items()):
                if h is None:
                    r = rl[rl.row == row]
                    if r.empty:
                        continue
                    v, lo, hi = r[metric].iloc[0], r[f"{metric}_lo"].iloc[0], r[f"{metric}_hi"].iloc[0]
                else:
                    r = st[(st.row == row) & (st.metric == metric) & (st.horizon_s == h) & (st.slice == "all")]
                    if r.empty:
                        continue
                    v, lo, hi = r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]
                x = i + (j - (len(BAR_ROWS) - 1) / 2) * width
                ax.bar(x, sc * v, width * 0.9, color=col, label=lab if (i == 0 and ax is axes[0]) else None)
                ax.errorbar(x, sc * v, yerr=[[sc * (v - lo)], [sc * (hi - v)]], color="#2b2d42", lw=0.8, capsize=1.5)
        ax.set_xticks(range(len(sets)), ["ETH/UCY", "STEPS"])
        ax.set_title(name, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(BAR_ROWS), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"closed_loop_bars.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def cmd_figures(args) -> None:
    sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
    import paper_figure_qual as Q

    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    bar_figure()
    Q.RUNS = OUT
    k = args.seed or 1
    Q.TITLES.update({"socialvae": "SocialVAE", f"socialvae_rft_s{k}": "SocialVAE + RFT",
                     f"stream_nogoal_nofilter_s{k}": "STREAM goal-free"})
    methods = ["socialvae", f"socialvae_rft_s{k}", f"stream_nogoal_nofilter_s{k}"]
    Q.NOTES.clear()
    for scene in args.scenes.split(","):
        Q.check(scene, 8.0, methods)
        print(Q.render(scene, 8.0, methods, OUT / "figures", "svrft"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["openloop", "tables", "figures"])
    p.add_argument("--run")
    p.add_argument("--seed", type=int, default=1, help="figures: model seed of the qualitative panels")
    p.add_argument("--scenes", default="zara2-crowds_zara02-641", help="figures: qualitative scene(s) (the paper's)")
    args = p.parse_args(argv)
    {"openloop": cmd_openloop, "tables": cmd_tables, "figures": cmd_figures}[args.stage](args)


if __name__ == "__main__":
    main()
