"""Revision eval-only analyses (results/paper_revision_2026-11-30/eval_runs).

``realism`` (experiment 11, no new simulation): distributional realism of the saved ETH/UCY closed-loop rollouts of
results/paper_runs_2026-11-27/ethucy/trajectories over the first 8 s (20 steps), agents scored at 8 s (full 3.2 s
history, recorded through 8 s, track not ending before 8 s):

* mean speed (m/s) and W1(speed, recorded speed): per-step speeds |p_t - p_{t-1}| / 0.4 s, t = 1..20, p_0 = last
  observed position (``metrics.kinematics``);
* W1(nearest-neighbour distance, recorded): distance to the nearest other scored agent of the window at every step,
  clipped at 5 m (``metrics.contacts``);
  W1 = integral |F_sim - F_rec| over 1 mm bins (speed 0-10 m/s, NN 0-5 m; equals the exact W1 up to < 1 mm);
* stall rate: % of initially moving agents (speed over the last observed step >= 0.4 m/s) whose simulated speed is
  < 0.1 m/s for >= 5 consecutive steps (2.0 s) before they first come within 0.5 m of their endpoint (the oracle
  goal = last recorded position), within 8 s;
* rollout diversity at 8 s: mean over cohort agents and rollout-seed pairs of |x_a(8 s) - x_b(8 s)| (the
  ``paper_bench.diversity`` definition: all cohort agents of windows simulated for >= 8 s), stochastic models only.
Freezing and goal reached are the existing whole-window (<= 20 s) metrics of ``paper_bench`` (stats.csv).
CIs: the paper_bench stratified block bootstrap (blocks of 50 steps of one recording, 2,000 reps, seed 0); W1 CIs
resample the simulated and recorded samples with the same block draws. Stochastic models pool their 5 rollout seeds;
STREAM rows average the 3 training seeds (per bootstrap draw).

``tables``: experiment 9 / 10 / 12 tables from eval_runs/ethucy (paper_bench metrics + stats) and the filter diagnostics,
experiment 9 probe table, experiment 13 runtime table.

    python simplenavsim/scripts/paper_revision.py realism --out results/paper_revision_2026-11-30/eval_runs
    python simplenavsim/scripts/paper_revision.py tables --out results/paper_revision_2026-11-30/eval_runs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import metrics as M  # noqa: E402

OLD = P.REPO / "results/paper_runs_2026-11-27/ethucy"
H8 = 20
BIN = 1e-3
EDGES = {"speed": np.arange(0, 10 + BIN, BIN), "nn": np.arange(0, M.NN_CLIP + 2 * BIN, BIN)}
MOVING0, STALL_SPEED, STALL_STEPS, END_DIST = 0.4, 0.1, 5, 0.5
REALISM_ROWS = [("Replay", ["ground_truth"]), ("CV", ["cv"]), ("SFM (CV goal)", ["sfm_cvgoal"]),
                ("ORCA (CV goal)", ["orca_cvgoal"]), ("SocialVAE (iter.)", ["socialvae"]),
                ("STREAM goal-free", [f"stream_nogoal_s{k}" for k in P.SEEDS]), ("SFM †", ["sfm"]), ("ORCA †", ["orca"]),
                ("STREAM †", [f"stream_goal_s{k}" for k in P.SEEDS]),
                ("STREAM goal-free, no filter", [f"stream_nogoal_nofilter_s{k}" for k in P.SEEDS]),
                ("STREAM †, no filter", [f"stream_goal_nofilter_s{k}" for k in P.SEEDS])]
STATS_ROW = {"Replay": "ground_truth", "CV": "cv", "SFM (CV goal)": "sfm_cvgoal", "ORCA (CV goal)": "orca_cvgoal",
             "SocialVAE (iter.)": "socialvae", "STREAM goal-free": "stream_nogoal", "SFM †": "sfm", "ORCA †": "orca",
             "STREAM †": "stream_goal", "STREAM goal-free, no filter": "stream_nogoal_nofilter",
             "STREAM †, no filter": "stream_goal_nofilter"}


def window_frame(wins):
    return pd.DataFrame([{"scene_id": w.scene_id, "dataset": w.dataset, "block": f"{w.recording}:{w.start // P.BLOCK}"}
                         for w in wins])


def per_window(traj, w):
    """Per-window sums / histograms over the first 8 s for one rollout."""
    s = w.scored(H8)
    out = {"n_speed": 0, "sum_speed": 0.0, "moving": 0, "stalled": 0,
           "h_speed": np.zeros(len(EDGES["speed"]) - 1), "h_nn": np.zeros(len(EDGES["nn"]) - 1)}
    if not s.any():
        return out
    pred = traj[s, :H8]
    start = w.obs[s, -1]
    speed = M.kinematics(start, pred)["speed"].reshape(len(pred), H8)
    _, nn = M.contacts(pred, w.obs[s])
    out["n_speed"], out["sum_speed"] = speed.size, float(speed.sum())
    out["h_speed"] = np.histogram(np.minimum(speed.ravel(), 10 - BIN / 2), EDGES["speed"])[0]
    if nn.size:
        out["h_nn"] = np.histogram(nn, EDGES["nn"])[0]
    v0 = np.linalg.norm(w.obs[s, -1] - w.obs[s, -2], axis=-1) / D.DT
    moving = v0 >= MOVING0
    dgoal = np.linalg.norm(pred - w.goal[s, None], axis=-1)                          # [A, 20]
    reached = dgoal < END_DIST
    first = np.where(reached.any(1), reached.argmax(1), H8)                          # steps before the endpoint
    slow = (speed < STALL_SPEED) & (np.arange(H8)[None] < first[:, None])
    run = np.zeros(len(slow), int)
    best = np.zeros(len(slow), int)
    for t in range(H8):
        run = np.where(slow[:, t], run + 1, 0)
        best = np.maximum(best, run)
    out["moving"], out["stalled"] = int(moving.sum()), int((moving & (best >= STALL_STEPS)).sum())
    return out


def diversity_window(files, w, step=H8):
    x = np.stack([f[w.scene_id][:, step - 1] for f in files])
    d = [np.linalg.norm(x[a] - x[b], axis=-1) for a in range(len(files)) for b in range(a + 1, len(files))]
    return float(np.mean(d, 0).sum()), x.shape[1]


def w1_hist(ha, hb):
    """[..., bins] histograms -> W1 via CDF difference."""
    ca = np.cumsum(ha, -1) / np.maximum(ha.sum(-1, keepdims=True), 1)
    cb = np.cumsum(hb, -1) / np.maximum(hb.sum(-1, keepdims=True), 1)
    return np.abs(ca - cb).sum(-1) * BIN


class BlockBoot(P.Boot):
    """Bootstrap sums over blocks for array-valued per-window quantities (histograms)."""

    def hist_sums(self, frame: pd.DataFrame, col: str):
        point, boot = 0, 0
        for d, idx in self.draws.items():
            names = self.blocks[self.blocks.dataset == d].block.tolist()
            f = frame[frame.dataset == d]
            arr = np.stack([np.sum(np.stack(f[f.block == b][col].tolist()), 0) if (f.block == b).any() else
                            np.zeros_like(frame[col].iloc[0]) for b in names])     # [blocks, bins]
            point = point + arr.sum(0)
            counts = np.zeros((len(idx), len(names)))
            for r in range(len(idx)):
                counts[r] = np.bincount(idx[r], minlength=len(names))
            boot = boot + counts @ arr                                                 # [REPS, bins]
        return point, boot


class Realism:
    """Per-method realism quantities (point value, [REPS] bootstrap draws) from one trajectories folder."""

    def __init__(self, tdir: Path):
        self.wins = P.window_set("ethucy")
        self.wf = window_frame(self.wins)
        self.boot = BlockBoot(self.wf.assign(method="ground_truth"))
        self.tdir, self.cache = tdir, {}
        gt = self.frame("ground_truth")[0]
        self.gsp = self.boot.hist_sums(gt, "h_speed")
        self.gnn = self.boot.hist_sums(gt, "h_nn")

    def frame(self, method):
        if method not in self.cache:
            paths = sorted(self.tdir.glob(f"{method}_r*.npz"))
            assert paths, (self.tdir, method)
            files = [dict(np.load(p)) for p in paths]
            rows = []
            for w in self.wins:
                acc = None
                for f in files:   # pool rollout seeds
                    o = per_window(f[w.scene_id], w)
                    acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
                r = {"scene_id": w.scene_id, **acc}
                r["div_sum"], r["div_n"] = diversity_window(files, w) if len(files) > 1 and w.steps >= H8 else (0.0, 0)
                rows.append(r)
            self.cache[method] = (self.wf.merge(pd.DataFrame(rows), on="scene_id"), len(files))
            print(method, len(files), flush=True)
        return self.cache[method]

    def quantities(self, method) -> dict:
        fr, nfiles = self.frame(method)
        sp, sp_b = self.boot.hist_sums(fr, "h_speed")
        nn, nn_b = self.boot.hist_sums(fr, "h_nn")
        p, b = self.boot.sums(fr, ["sum_speed", "n_speed", "stalled", "moving", "div_sum", "div_n"])
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"mean_speed": (p[0] / p[1], b[:, 0] / b[:, 1]),
                    "w1_speed": (w1_hist(sp, self.gsp[0]), w1_hist(sp_b, self.gsp[1])),
                    "w1_nn": (w1_hist(nn, self.gnn[0]), w1_hist(nn_b, self.gnn[1])),
                    "stall_pct": (100 * p[2] / p[3], 100 * b[:, 2] / b[:, 3]),
                    "diversity_8s": (p[4] / p[5], b[:, 4] / b[:, 5]) if nfiles > 1 else (np.nan, np.full(P.REPS, np.nan)),
                    "moving_agents": (p[3] / nfiles, np.full(P.REPS, np.nan))}

    def row(self, label, methods) -> dict:
        vals = {}
        for m in methods:
            for k, v in self.quantities(m).items():
                vals.setdefault(k, []).append(v)
        row = {"row": label, "methods": ",".join(methods)}
        for k, vs in vals.items():
            row[k] = float(np.mean([v[0] for v in vs]))
            row[f"{k}_lo"], row[f"{k}_hi"] = P.ci(np.mean([v[1] for v in vs], 0))
            if len(vs) > 1:
                row[f"{k}_per_seed"] = ";".join(f"{v[0]:.4f}" for v in vs)
        return row

    def paired(self, a, b) -> dict:
        """a - b (same bootstrap draws) for every quantity."""
        qa, qb = self.quantities(a), self.quantities(b)
        out = {}
        for k in qa:
            out[k] = (qa[k][0] - qb[k][0], *P.ci(qa[k][1] - qb[k][1]))
        return out


def cmd_realism(args):
    edir = args.out / "ethucy"   # the paper-run trajectories (symlinked) + the new no-filter runs
    R = Realism(edir / "trajectories")
    old = pd.read_csv(edir / "metrics/stats.csv")
    out = []
    for label, methods in REALISM_ROWS:
        if not all(sorted((edir / "trajectories").glob(f"{m}_r*.npz")) for m in methods):
            print("skip", label)
            continue
        row = R.row(label, methods)
        for metric in ("frozen", "goal_reached"):
            s = old[(old.row == STATS_ROW[label]) & (old.metric == metric) & (old.slice == "all")].iloc[0]
            row[f"{metric}_pct"], row[f"{metric}_lo"], row[f"{metric}_hi"] = 100 * s.value, 100 * s.ci_low, 100 * s.ci_high
        out.append(row)
        print(row, flush=True)
    pd.DataFrame(out).to_csv(args.out / "exp11_realism.csv", index=False)


# ----------------------------------------------------------------------------- tables


def fmt(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def filter_share(edir: Path, method: str, boot: P.Boot, wf: pd.DataFrame):
    """% agent-steps (cohort agents, the window's own steps, all 5 rollouts) whose executed step differs from STREAM's
    proposed step by > 1 mm; point and bootstrap draws."""
    paths = sorted((edir / "filter_diag").glob(f"{method}_r*.npz"))
    if not paths:
        return None
    mod, n = {}, {}
    for pth in paths:
        with np.load(pth) as f:
            for k in f.files:
                mod[k] = mod.get(k, 0) + int(f[k].sum())
                n[k] = n.get(k, 0) + int(f[k].size)
    fr = wf.assign(mod=wf.scene_id.map(mod).fillna(0), n=wf.scene_id.map(n).fillna(0))
    p, b = boot.sums(fr, ["mod", "n"])
    return 100 * p[0] / p[1], 100 * b[:, 0] / b[:, 1], len(paths)


def claim(rows):
    """Claim rule: the CI excludes 0 with the same sign in all 3 training seeds."""
    signs = [np.sign(r[1]) if r[1] * r[2] > 0 else 0 for r in rows]
    return "yes (" + ("+" if signs[0] > 0 else "-") + ")" if len(rows) == 3 and signs[0] != 0 and len(set(signs)) == 1 else "no"


def label(v):
    return P.LABEL.get(v, v)


def set_table(args, set_name, rows, pairs, title, fname, realism=False, diag_dir=None):
    """Main metrics of ``rows`` (paper_bench row names) on one window set + paired differences ``pairs`` [(a, b)] per
    training seed (b a baseline without seeds: same b for every seed). ``realism``: experiment-11 quantities (ETH/UCY)."""
    edir = args.out / set_name
    st = pd.read_csv(edir / "metrics/stats.csv")
    pr = pd.read_csv(edir / "metrics/paired.csv")
    wins = P.window_set(set_name)
    wf = window_frame(wins)
    boot = P.Boot(wf)
    n = len(wins)
    lines = [f"## {title}", "", f"{n} {set_name} windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed "
             "expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).", "",
             "| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |"
             + (" modified agent-steps (%) |" if diag_dir is not None else ""),
             "|---|---|---|---|---|---|---|---|---|" + ("---|" if diag_dir is not None else "")]
    shares = {}
    for v in rows:
        def g(metric, h, scale=1.0):
            r = st[(st.row == v) & (st.metric == metric) & (st.horizon_s == h) & (st.slice == "all")]
            if r.empty:
                return "n/a"
            r = r.iloc[0]
            return fmt(scale * r.value, scale * r.ci_low, scale * r.ci_high, 3 if scale == 1 else 1)
        cells = [g("ade", 4.8), g("ade", 8.0), g("ade", 12.0), g("fde", 8.0), g("contact20", 8.0, 100), g("contact40", 8.0, 100),
                 g("goal_reached", -1.0, 100), g("frozen", -1.0, 100)]
        if diag_dir is not None:
            per_seed = [filter_share(diag_dir.get(v, edir), f"{v}_s{k}", boot, wf) for k in P.SEEDS]
            if all(x is not None for x in per_seed):
                shares[v] = per_seed
                cells.append(fmt(np.mean([x[0] for x in per_seed]), *P.ci(np.mean([x[1] for x in per_seed], 0)), 2))
            else:
                cells.append("n/a")
        lines.append(f"| {label(v)} | " + " | ".join(cells) + " |")
    lines += ["", "Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI "
              "excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).", "",
              "| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        for metric, h, scale, name in (("ade", 4.8, 1, "ADE 4.8 s"), ("ade", 8.0, 1, "ADE 8 s"), ("ade", 12.0, 1, "ADE 12 s"),
                                       ("contact20", 8.0, 100, "contact < 0.2 m @ 8 s"), ("contact40", 8.0, 100, "contact < 0.4 m @ 8 s"),
                                       ("goal_reached", -1.0, 100, "goal reached"), ("frozen", -1.0, 100, "freezing")):
            out = []
            for k in P.SEEDS:
                r = pr[(pr.a == a) & (pr.b == b) & (pr.model_seed == k) & (pr.metric == metric) & (pr.horizon_s == h) & (pr.slice == "all")]
                if not r.empty:
                    r = r.iloc[0]
                    out.append((r.a_minus_b * scale, r.ci_low * scale, r.ci_high * scale))
            if out:
                lines.append(f"| {a} | {b} | {name} | " + " | ".join(fmt(*x, 3 if scale == 1 else 1) for x in out) + f" | {claim(out)} |")
        if a in shares and b in shares:
            out = [(shares[a][k][0] - shares[b][k][0], *P.ci(shares[a][k][1] - shares[b][k][1])) for k in range(3)]
            lines.append(f"| {a} | {b} | modified agent-steps | " + " | ".join(fmt(*x, 2) for x in out) + f" | {claim(out)} |")
    if realism:
        R = Realism(edir / "trajectories")
        seeded = lambda v: [f"{v}_s{k}" for k in P.SEEDS] if P.model_of(f"{v}_s1")[1] else [v]
        lines += ["", "Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):", "",
                  "| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |", "|---|---|---|---|---|---|"]
        for v in rows:
            r = R.row(v, seeded(v))
            lines.append(f"| {label(v)} | " + " | ".join("-" if not np.isfinite(r[q]) else fmt(r[q], r[f'{q}_lo'], r[f'{q}_hi'], 1 if q == 'stall_pct' else 3)
                                                     for q in ("mean_speed", "w1_speed", "w1_nn", "stall_pct", "diversity_8s")) + " |")
        lines += ["", "Paired realism differences a - b (same bootstrap draws, per training seed):", "",
                  "| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|---|"]
        for a, b in pairs:
            pp = [R.paired(f"{a}_s{k}", f"{b}_s{k}" if P.model_of(f"{b}_s1")[1] else b) for k in P.SEEDS]
            for q in ("mean_speed", "w1_speed", "w1_nn", "stall_pct", "diversity_8s"):
                out = [x[q] for x in pp]
                if all(np.isfinite(x[0]) for x in out):
                    lines.append(f"| {a} | {b} | {q} | " + " | ".join(fmt(*x, 1 if q == 'stall_pct' else 3) for x in out) + f" | {claim(out)} |")
    (args.out / fname).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def probe_table(args):
    ep = pd.read_csv(args.out / "probe/probe_episodes.csv")
    old = pd.read_csv(P.REPO / "results/paper_runs_2026-11-27/probe/probe_episodes.csv")
    ep["variant"] = ep.model.str.replace(r"_s\d$", "", regex=True)
    ep["seed"] = ep.model.str.extract(r"_s(\d)$")[0].astype(int)
    # reproduction check: current STREAM † episodes vs the paper run
    m = ep[ep.variant == "stream_goal"].merge(old, on=["set", "scene_id", "kind", "model", "target"], suffixes=("", "_old"))
    repro = {"episodes": len(m), "collision_equal": int((m.collision == m.collision_old).sum()),
             "max_abs_clearance_diff": float((m.clearance - m.clearance_old).abs().max()),
             "max_abs_lateral_dev_diff": float((m.lateral_dev - m.lateral_dev_old).abs().max())}
    lines = ["## Experiment 9a: TTC-gated soft ORCA, agent-perturbation probe", "",
             "100 scenes (60 ETH/UCY + 40 STEPS), STREAM † training seeds 1-3, rollout seed 0 (as the paper probe); per scene the "
             "mean over the 3 seeds; 95% CI = bootstrap over scenes (2,000 reps); paired differences resample the same scenes.", "",
             f"Reproduction of the paper probe (current soft ORCA, {repro['episodes']} episodes): collision flag identical in "
             f"{repro['collision_equal']}/{repro['episodes']}, max |clearance diff| = {repro['max_abs_clearance_diff']:.2e} m, "
             f"max |lateral dev diff| = {repro['max_abs_lateral_dev_diff']:.2e} m.", "",
             "| Script | Filter trigger | collision < 0.4 m (%) | reaction rate (%) | lateral dev. (m) | clearance (m) | modified agent-steps, perturbed run (%) | target's steps modified (%) |",
             "|---|---|---|---|---|---|---|---|"]
    name = {"stream_goal": "proposed-position gap (current)", "stream_goal_ttc10": "gap OR TTC < 1.0 s",
            "stream_goal_ttc15": "gap OR TTC < 1.5 s"}
    per = {}
    for kind in ("head_on", "crossing", "abrupt_stop"):
        for v in ("stream_goal", "stream_goal_ttc10", "stream_goal_ttc15"):
            f = ep[(ep.kind == kind) & (ep.variant == v)]
            g = f.groupby("scene_id")[["collision", "reacted", "lateral_dev", "clearance"]].mean()
            per[(kind, v)] = g
            cells = []
            for c, sc, d in (("collision", 100, 1), ("reacted", 100, 1), ("lateral_dev", 1, 3), ("clearance", 1, 3)):
                cells.append(fmt(g[c].mean() * sc, *[x * sc for x in boot_scene(g[c].to_numpy())], d))
            mod = 100 * f.modified_steps.sum() / f.agent_steps.sum()
            tmod = 100 * f.target_modified_steps.sum() / (len(f) * 30)
            lines.append(f"| {kind} | {name[v]} | " + " | ".join(cells) + f" | {mod:.2f} | {tmod:.2f} |")
    lines += ["", "Paired differences vs current trigger (scene-level, mean over seeds):", "",
              "| Script | Variant | collision (pp) | reaction rate (pp) | lateral dev. (m) | clearance (m) |", "|---|---|---|---|---|---|"]
    for kind in ("head_on", "crossing", "abrupt_stop"):
        for v in ("stream_goal_ttc10", "stream_goal_ttc15"):
            a, b = per[(kind, v)], per[(kind, "stream_goal")].reindex(per[(kind, v)].index)
            cells = []
            for c, sc, d in (("collision", 100, 1), ("reacted", 100, 1), ("lateral_dev", 1, 3), ("clearance", 1, 3)):
                diff = (a[c] - b[c]).to_numpy() * sc
                cells.append(fmt(diff.mean(), *boot_scene(diff), d))
            lines.append(f"| {kind} | {name[v]} | " + " | ".join(cells) + " |")
    (args.out / "exp9a_probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def boot_scene(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    m = x[r].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def runtime_table(args):
    rt = json.loads((args.out / "runtime/runtime.json").read_text())
    df = pd.DataFrame(rt["rows"])
    lines = ["## Experiment 13: like-for-like runtime", "",
             f"One exclusive node: GPU {rt['gpu']}; CPU {rt['cpu']} ({rt['cpus']} CPUs); torch {rt['torch']}. Single scene (batch = 1), "
             f"{rt['steps']} closed-loop steps of 0.4 s after a 5-step warm-up, best of 3, CUDA-synchronised. us per agent-step = "
             "time per 0.4 s step / N.", "",
             "| Part | device | torch threads | N = 10 | N = 20 | N = 50 |", "|---|---|---|---|---|---|"]
    for (part, dev, th), f in df.groupby(["part", "device", "threads"], sort=False):
        v = f.set_index("N").us_per_agent_step
        lines.append(f"| {part} | {dev} | {th} | " + " | ".join(f"{v.get(n, np.nan):.0f}" for n in (10, 20, 50)) + " |")
    (args.out / "exp13_runtime.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def realism_table(args):
    df = pd.read_csv(args.out / "exp11_realism.csv")
    lines = ["## Experiment 11: distributional realism from the saved ETH/UCY rollouts (horizon 8 s)", "",
             "549 ETH/UCY windows, results/paper_runs_2026-11-27/ethucy/trajectories (no new simulation). Stochastic rows pool 5 "
             "rollout seeds; STREAM rows = mean of training seeds 1-3. 95% CI = stratified block bootstrap (2,000 reps). Freezing "
             "and goal reached: the existing whole-window (<= 20 s) metrics.", "",
             "| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | freezing (%) | goal reached (%) | diversity @ 8 s (m) |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        c = lambda q, d=3: "-" if not np.isfinite(r[q]) else fmt(r[q], r[f"{q}_lo"], r[f"{q}_hi"], d)
        lines.append(f"| {r.row} | {c('mean_speed')} | {c('w1_speed')} | {c('w1_nn')} | {c('stall_pct', 1)} | "
                     f"{fmt(r.frozen_pct, r.frozen_lo, r.frozen_hi, 1)} | {fmt(r.goal_reached_pct, r.goal_reached_lo, r.goal_reached_hi, 1)} | "
                     f"{c('diversity_8s')} |")
    lines += ["", f"Initially moving agents (stall denominator): {int(df.moving_agents.iloc[0])} per rollout. Per-seed STREAM values:"]
    for _, r in df[df.row.str.startswith("STREAM")].iterrows():
        lines.append(f"- {r.row}: " + "; ".join(f"{q} = {r[f'{q}_per_seed']}" for q in ("mean_speed", "w1_speed", "w1_nn", "stall_pct", "diversity_8s")))
    (args.out / "exp11_realism.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


BASELINES = ["cv", "sfm_cvgoal", "orca_cvgoal", "socialvae", "sfm", "orca"]


def cmd_tables(args):
    parts = args.parts.split(",")
    if "nofilter" in parts:
        for set_name in ("ethucy", "steps"):
            set_table(args, set_name, ["ground_truth", *BASELINES, "stream_nogoal", "stream_nogoal_nofilter", "stream_goal",
                                       "stream_goal_nofilter"],
                      [("stream_nogoal_nofilter", "stream_nogoal"), *[("stream_nogoal_nofilter", b) for b in BASELINES],
                       ("stream_goal_nofilter", "stream_goal"), *[("stream_goal_nofilter", b) for b in ("cv", "sfm", "orca", "socialvae")]],
                      f"Experiment 1 (new): STREAM without the soft ORCA filter, {set_name}", f"exp1_nofilter_{set_name}.md",
                      realism=set_name == "ethucy")
    if "realism" in parts:
        realism_table(args)
    if "iid" in parts:
        set_table(args, "ethucy", ["stream_goal_nofilter", "stream_goal_nofilter_iid", "stream_nogoal_nofilter", "stream_nogoal_nofilter_iid"],
                  [("stream_goal_nofilter_iid", "stream_goal_nofilter"), ("stream_nogoal_nofilter_iid", "stream_nogoal_nofilter")],
                  "Experiment 10: i.i.d. latent (rho = 0) vs AR(1) rho = 0.8, no filter", "exp10_iid_nofilter.md", realism=True)
    if "probe" in parts:
        probe_table(args)
    if "ttc" in parts:
        set_table(args, "ethucy", ["stream_goal", "stream_goal_rerun", "stream_goal_ttc10", "stream_goal_ttc15"],
                  [("stream_goal_rerun", "stream_goal"), ("stream_goal_ttc10", "stream_goal_rerun"), ("stream_goal_ttc15", "stream_goal_rerun"),
                   ("stream_goal_ttc10", "stream_goal"), ("stream_goal_ttc15", "stream_goal")],
                  "Experiment 9b: TTC-gated soft ORCA on ETH/UCY", "exp9b_ttc_ethucy.md", diag_dir={})
    if "orca" in parts:
        set_table(args, "ethucy", ["stream_goal", "stream_goal_rerun", "stream_goal_orcapub", "stream_goal_orcagen"],
                  [("stream_goal_orcapub", "stream_goal_rerun"), ("stream_goal_orcagen", "stream_goal_rerun"),
                   ("stream_goal_orcapub", "stream_goal"), ("stream_goal_orcagen", "stream_goal")],
                  "Experiment 12: generic ORCA parameters in the filter", "exp12_generic_orca.md", diag_dir={})
    if "iidf" in parts:
        set_table(args, "ethucy", ["stream_goal", "stream_goal_iid"], [("stream_goal_iid", "stream_goal")],
                  "Experiment 10 (reference, with soft ORCA): i.i.d. latent vs rho = 0.8", "exp10_iid_filtered.md", diag_dir={})
    if "runtime" in parts:
        runtime_table(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["realism", "tables"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="nofilter,realism,iid,runtime")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"realism": cmd_realism, "tables": cmd_tables}[args.stage](args)


if __name__ == "__main__":
    main()
