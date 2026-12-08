"""Data-derived obstacle maps (results/obstacle_maps_2026-12-07): extraction from STEPS training recordings, tuning
against the aligned GDC floor plan, data-amount curve, per-timespan maps.

    python simplenavsim/scripts/obstmap_study.py cache      # experiments/obstmaps/steps_tracks.pkl
    python simplenavsim/scripts/obstmap_study.py tune       # knob sweep vs the plan -> results/.../tuning/
    python simplenavsim/scripts/obstmap_study.py amount     # quality vs minutes scanned
    python simplenavsim/scripts/obstmap_study.py time       # per-day / per-recording maps, held-out occupancy

Scoring region E ("camera coverage"): 0.1 m cells within 1 m of a cell with >= 5 recorded samples of the STEPS
train recordings (the probe's ``coverage_mask`` rule). Truth: the plan's ``model`` obstacle (wall or behind;
single thin lines are free). Tolerant precision / recall count a cell as matched within ``TOL`` m.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baselines import floorplan as FP  # noqa: E402
from baselines import obstmap as OM  # noqa: E402

EXP = ROOT / "experiments/obstmaps"
OUT = ROOT / "results/obstacle_maps_2026-12-07"
MAN = ROOT / "datasets/steps/split_manifests/grouped-seed42.csv"
TOL = 0.3


# ----------------------------------------------------------------------------- data


def manifest() -> pd.DataFrame:
    m = pd.read_csv(MAN)
    m = m[m.dataset == "steps"].copy()
    m["day"] = m.recording.str[7:15]
    m["start"] = pd.to_datetime(m.recording.str[7:22], format="%Y%m%d_%H%M%S")
    return m.sort_values("start").reset_index(drop=True)


def load_recording(rec: str) -> OM.Tracks:
    f = pd.read_parquet(ROOT / "datasets/steps/converted" / f"{rec}.traj.parquet", columns=["track_id", "step", "x", "y"])
    f = f.sort_values(["track_id", "step"])
    return OM.tracks_from_frame(f.track_id.to_numpy(), f.step.to_numpy(), f[["x", "y"]].to_numpy(np.float64))


def tracks() -> dict[str, OM.Tracks]:
    with open(EXP / "steps_tracks.pkl", "rb") as fh:
        return pickle.load(fh)


def cmd_cache(args) -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    m = manifest()
    out = {r: load_recording(r) for r in m.recording}
    with open(EXP / "steps_tracks.pkl", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    print({k: int(sum(len(t.pts) for r, t in out.items() if r in set(m[m.split == k].recording))) for k in ("train", "val", "test")})


class Counts:
    """Per-recording distinct-track and endpoint counts per cell size (additive over recordings)."""

    def __init__(self, tr: dict[str, OM.Tracks], cells=(0.1, 0.25, 0.5)):
        self.recs = list(tr)
        self.c, self.e = {}, {}
        for cell in cells:
            fr = OM.frame_of(cell)
            self.c[cell] = np.stack([OM.track_counts(tr[r], cell, fr) for r in self.recs]).astype(np.int32)
            self.e[cell] = np.stack([OM.end_counts(tr[r], cell, fr) for r in self.recs]).astype(np.int32)

    def sum(self, cell, recs):
        i = [self.recs.index(r) for r in recs]
        return self.c[cell][i].sum(0), self.e[cell][i].sum(0)


# ----------------------------------------------------------------------------- scoring vs the plan


class Scorer:
    def __init__(self, tr: dict[str, OM.Tracks], train: list[str], test: list[str]):
        from scipy.ndimage import distance_transform_edt
        g = FP.steps_grid("model")
        self.x0, self.y0, self.res = g.x0, g.y0, g.res
        self.truth = g.obstacle
        z = np.load(FP.STEPS_OCC)
        self.thin = z["cls"] == FP.THIN
        self.wall = z["cls"] == FP.WALL
        ny, nx = self.truth.shape
        allp = np.concatenate([tr[r].all_pts for r in train])
        idx, _ = OM.cell_index(allp, (self.x0, self.y0, nx, ny), self.res)
        cnt = np.bincount(idx, minlength=nx * ny).reshape(ny, nx)
        self.E = OM._dilate(cnt >= 5, 1.0 / self.res)
        mov = np.concatenate([tr[r].pts for r in train])
        idx, _ = OM.cell_index(mov, (self.x0, self.y0, nx, ny), self.res)
        self.hull = OM._hull(np.bincount(idx, minlength=nx * ny).reshape(ny, nx) > 0)
        self.d_truth = distance_transform_edt(~self.truth) * self.res
        self.d_thin = distance_transform_edt(~self.thin) * self.res
        gy, gx = np.mgrid[0:ny, 0:nx]
        self.centres = np.stack([self.x0 + (gx + 0.5) * self.res, self.y0 + (gy + 0.5) * self.res], -1)
        self.test_pts = np.concatenate([tr[r].pts for r in test]) if test else np.zeros((0, 2))

    def on_plan_grid(self, grid) -> np.ndarray:
        return grid.lookup(self.centres)

    def score(self, grid) -> dict:
        from scipy.ndimage import distance_transform_edt
        pred = self.on_plan_grid(grid) & self.E
        truth = self.truth & self.E
        a = self.res ** 2
        tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
        d_pred = distance_transform_edt(~pred) * self.res
        p_tol = (pred & (self.d_truth <= TOL)).sum() / max(pred.sum(), 1)
        r_tol = (truth & (d_pred <= TOL)).sum() / max(truth.sum(), 1)
        fpm = pred & ~truth
        margin = fpm & (self.d_truth <= 0.5)
        thin = fpm & ~margin & (self.d_thin <= 0.3)
        edge = fpm & ~margin & ~thin & ~self.hull
        interior = fpm & ~margin & ~thin & self.hull
        block = float(grid.lookup(self.test_pts).mean()) if len(self.test_pts) else np.nan
        wall_r = (self.wall & self.E & (d_pred <= TOL)).sum() / max((self.wall & self.E).sum(), 1)
        return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
                "precision_tol": p_tol, "recall_tol": r_tol, "f1_tol": 2 * p_tol * r_tol / max(p_tol + r_tol, 1e-9),
                "wall_recall_tol": wall_r, "test_block": block, "pred_m2": pred.sum() * a, "truth_m2": truth.sum() * a,
                "fp_margin_m2": margin.sum() * a, "fp_thin_m2": thin.sum() * a, "fp_edge_m2": edge.sum() * a,
                "fp_interior_m2": interior.sum() * a}


def splits():
    m = manifest()
    return m, list(m[m.split == "train"].recording), list(m[m.split == "test"].recording)


def grid_specs():
    for cell, k, dil, region, ma in itertools.product((0.1, 0.25, 0.5), (1, 2, 3, 5, 10), (0.0, 0.15, 0.3, 0.5),
                                                     ("hull", "band", "band_ends"), (0.0, 0.5)):
        if dil and dil < cell / 2 - 1e-9:
            continue
        if region == "band_ends":
            for ek, er in itertools.product((2, 5), (0.5, 1.0)):
                yield OM.MapSpec(cell, k, dil, region, 1.0, ek, er, ma)
        else:
            yield OM.MapSpec(cell, k, dil, region, 1.0, 3, 1.0, ma)


def cmd_tune(args) -> None:
    tr = tracks()
    m, train, test = splits()
    sc = Scorer(tr, train, test)
    C = Counts({r: tr[r] for r in train})
    tot = {cell: C.sum(cell, train) for cell in C.c}
    rows = []
    for spec in grid_specs():
        c, e = tot[spec.cell]
        g = OM.build(spec, c, e, OM.frame_of(spec.cell))
        rows.append({**spec.__dict__, **sc.score(g)})
    df = pd.DataFrame(rows)
    (OUT / "tuning").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tuning/sweep.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.sort_values("f1_tol", ascending=False).head(25).round(3).to_string())
        for reg in ("hull", "band", "band_ends"):
            print(reg)
            print(df[df.region == reg].sort_values("f1_tol", ascending=False).head(5).round(3).to_string())


def best_spec() -> OM.MapSpec:
    d = json.loads((OUT / "tuning/selected.json").read_text())
    return OM.MapSpec(**d["spec"])


def cmd_amount(args) -> None:
    """Quality vs the amount of data scanned: random subsets of n train recordings (10 min each), 5 draws; the
    selected spec and, per n, the best visit threshold k."""
    tr = tracks()
    m, train, test = splits()
    sc = Scorer(tr, train, test)
    spec = best_spec()
    C = Counts({r: tr[r] for r in train}, cells=(spec.cell,))
    rng = np.random.default_rng(0)
    rows = []
    for n in (1, 2, 3, 6, 12, 24, 48, 96, len(train)):
        for d in range(1 if n == len(train) else 5):
            recs = list(rng.choice(train, n, replace=False))
            c, e = C.sum(spec.cell, recs)
            minutes = sum(len(np.unique(tr[r].step)) for r in recs) * OM.DT / 60
            for k in (1, 2, 3, 5, 10):
                s = OM.MapSpec(**{**spec.__dict__, "k": k})
                rows.append({"n_recordings": n, "draw": d, "minutes": minutes, "k": k, "selected_k": k == spec.k,
                             **sc.score(OM.build(s, c, e, OM.frame_of(spec.cell)))})
            print(n, d, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tuning/amount.csv", index=False)


# ----------------------------------------------------------------------------- time variation


def blocked_cells(obs: np.ndarray, ref: np.ndarray, n_obs: float, n_ref: float, min_exp: float = 10.0,
                  frac: float = 0.2) -> np.ndarray:
    """Cells walked often in the reference data but (almost) never in the observed span: expected distinct tracks
    ``ref * n_obs / n_ref`` >= ``min_exp`` and observed <= ``frac`` x expected (a temporary obstacle / closure)."""
    exp = ref * (n_obs / max(n_ref, 1))
    return (exp >= min_exp) & (obs <= frac * exp)


def cmd_time(args) -> None:
    """(a) Do STEPS maps change over time (moving obstacles)? Per day, cells that the other days walk often but that
    day (almost) never walks (``blocked_cells``), against a permutation null (recordings shuffled across days, day
    sizes kept). (b) Time-local maps on held-out test recordings: share of the recording's moving samples in
    obstacle cells (block rate) and agreement with the plan for maps from (static) all train recordings,
    (day_train) the same day's train recordings, (prevK) the K recordings of the same day (any split) before it,
    (static_plus_blocked) the static map plus cells blocked in the preceding same-day recordings. Local maps use
    k = 1 (the best threshold for small amounts of data, see amount.csv)."""
    tr = tracks()
    m, train, test = splits()
    sc = Scorer(tr, train, test)
    spec = best_spec()
    cell, fr = spec.cell, OM.frame_of(spec.cell)
    C = Counts(tr, cells=(cell,))
    ntr = {r: len(np.unique(tr[r].tid)) for r in tr}
    local = OM.MapSpec(**{**spec.__dict__, "k": 1})
    build = lambda recs, s=spec: OM.build(s, *C.sum(cell, recs), fr)
    days = sorted(m.day.unique())
    by_day = {d: list(m[(m.day == d) & (m.split == "train")].recording) for d in days}
    total = C.sum(cell, train)[0]
    ntot = sum(ntr[r] for r in train)
    E = OM._dilate((total >= 1), 1.0 / cell)

    def day_blocked(groups):
        out = []
        for recs in groups:
            o = C.sum(cell, recs)[0]
            n = sum(ntr[r] for r in recs)
            out.append(blocked_cells(o, total - o, n, ntot - n) & E)
        return out

    real = day_blocked([by_day[d] for d in days])
    rng = np.random.default_rng(3)
    null = []
    for _ in range(50):
        perm = list(rng.permutation(train))
        groups, k = [], 0
        for d in days:
            groups.append(perm[k:k + len(by_day[d])]); k += len(by_day[d])
        null.append([b.sum() * cell ** 2 for b in day_blocked(groups)])
    null = np.array(null)
    rows = [{"day": d, "n_train": len(by_day[d]), "blocked_m2": b.sum() * cell ** 2} for d, b in zip(days, real)]
    dt = pd.DataFrame(rows)
    dt["null_mean_m2"] = null.mean(0)
    dt["null_p95_m2"] = np.quantile(null, 0.95, axis=0)
    (OUT / "time").mkdir(parents=True, exist_ok=True)
    dt.to_csv(OUT / "time/day_blocked.csv", index=False)
    summary = {"blocked_m2_per_day_mean": float(dt.blocked_m2.mean()), "null_m2_per_day_mean": float(null.mean()),
               "null_total_p95": float(np.quantile(null.sum(1), 0.95)), "real_total": float(dt.blocked_m2.sum()),
               "days_above_null_p95": int((dt.blocked_m2 > dt.null_p95_m2).sum()), "days": len(days)}
    (OUT / "time/day_blocked_summary.json").write_text(json.dumps(summary, indent=1))
    print(dt.round(2).to_string()); print(summary)
    np.savez_compressed(OUT / "time/day_blocked.npz", blocked=np.stack(real), days=np.array(days), x0=fr[0], y0=fr[1], cell=cell)
    # (b) held-out test recordings
    order = list(m.recording)
    static = build(train)
    hold, persist = [], []
    for r in test:
        i = order.index(r)
        day = m.day[i]
        prev = [q for q in order[:i] if m.day[order.index(q)] == day]
        cand = {"static": static, "day_train": build(by_day[day], local) if by_day[day] else None}
        for K in (1, 3):
            cand[f"prev{K}"] = build(prev[-K:], local) if prev else None
        cand["prev_day_all"] = build(prev, local) if prev else None
        if prev:
            o = C.sum(cell, prev)[0]
            n = sum(ntr[q] for q in prev)
            ref = total - C.sum(cell, [q for q in prev if q in set(train)])[0]
            g = build(train)
            g.obstacle = g.obstacle | (blocked_cells(o, ref, n, ntot) & E)
            cand["static_plus_blocked"] = g
        # persistence: do cells flagged as blocked from the preceding same-day data stay unwalked in this recording?
        o = C.sum(cell, [r])[0]
        own_blocked = np.zeros_like(E)
        if prev:
            fl = blocked_cells(C.sum(cell, prev)[0], ref, n, ntot) & E
            exp_t = ref * ntr[r] / ntot
            persist.append({"recording": r, "flagged_m2": fl.sum() * cell ** 2, "obs": int(o[fl].sum()),
                            "exp": float(exp_t[fl].sum()), "obs_all": int(o[E].sum()), "exp_all": float(exp_t[E].sum())})
        pts = tr[r].pts
        for name, g in cand.items():
            if g is None:
                continue
            s = sc.score(g)
            hold.append({"recording": r, "day": day, "n_prev": len(prev), "map": name, "block": float(g.lookup(pts).mean()),
                         "own_blocked_m2": own_blocked.sum() * cell ** 2,
                         **{k: s[k] for k in ("f1_tol", "precision_tol", "recall_tol", "iou", "pred_m2")}})
    ht = pd.DataFrame(hold)
    ht.to_csv(OUT / "time/heldout.csv", index=False)
    pt = pd.DataFrame(persist)
    pt.to_csv(OUT / "time/persistence.csv", index=False)
    print(pt.round(2).to_string())
    print("flagged cells: observed / expected tracks in the test recording", pt.obs.sum() / max(pt.exp.sum(), 1e-9),
          "; all cells", pt.obs_all.sum() / pt.exp_all.sum())
    both = ht[ht.n_prev > 0].recording.unique()
    print("test recordings with preceding same-day data:", len(both), "of", len(test))
    print(ht[ht.recording.isin(both)].groupby("map")[["block", "f1_tol", "precision_tol", "recall_tol", "pred_m2", "own_blocked_m2"]].mean().round(4))


def cmd_bank(args) -> None:
    """Map banks for training / evaluation (walkability bank format, ``train_stars_ma --walk-maps``).

    * ``static``: one map per STEPS train recording from all *other* train recordings (no window sees its own
      recording's tracks), one map from all train recordings for val / test windows (index ``steps``).
    * ``local``: the static map of the recording plus cells blocked on that day before the recording started
      (``blocked_cells`` of the preceding same-day recordings against the static reference). Training windows use
      only preceding train / val recordings; test windows (index ``test|<recording>``) use every preceding
      same-day recording (data strictly before the test window). Recordings without preceding same-day data get
      the static map."""
    import torch
    from baselines.walkmap import MapBank
    tr = tracks()
    m, train, test = splits()
    spec = best_spec()
    cell, fr = spec.cell, OM.frame_of(spec.cell)
    C = Counts(tr, cells=(cell,))
    ntr = {r: len(np.unique(tr[r].tid)) for r in tr}
    ctot, etot = C.sum(cell, train)
    ntot = sum(ntr[r] for r in train)
    E = OM._dilate(ctot >= 1, 1.0 / cell)
    order = list(m.recording)
    day = dict(zip(m.recording, m.day))
    split = dict(zip(m.recording, m.split))
    stats = []
    for kind in ("static", "local"):
        grids, index = [OM.build(spec, ctot, etot, fr)], {"steps": 0}
        for r in order:
            sp = split[r]
            if sp == "train":
                c, e = C.sum(cell, [r])
                g = OM.build(spec, ctot - c, etot - e, fr)
                ref, nref = ctot - c, ntot - ntr[r]
            else:
                g, ref, nref = OM.build(spec, ctot, etot, fr), ctot, ntot
            added = 0.0
            if kind == "local":
                i = order.index(r)
                ok = ("train", "val", "test") if sp == "test" else ("train", "val")
                prev = [q for q in order[:i] if day[q] == day[r] and split[q] in ok]
                if prev:
                    pt = [q for q in prev if split[q] == "train"]
                    ref_p = ref - (C.sum(cell, pt)[0] if pt else 0)
                    bl = blocked_cells(C.sum(cell, prev)[0], ref_p, sum(ntr[q] for q in prev), nref - sum(ntr[q] for q in pt)) & E
                    added = float((bl & ~g.obstacle).sum() * cell ** 2)
                    g.obstacle = g.obstacle | bl
            stats.append({"bank": kind, "recording": r, "split": sp, "obstacle_m2": g.obstacle.sum() * cell ** 2, "added_m2": added})
            if sp == "test":
                index[f"test|{r}"] = len(grids)
            else:
                index[f"edges|steps|{r}"] = [-1e9, 1e9, 1e9 + 1, 1e9 + 2, 1e9 + 3]
                for f in range(4):
                    index[f"steps|{r}|{f}"] = len(grids)
            grids.append(g)
        d = EXP / kind
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": MapBank(grids).state(), "index": index,
                    "rule": {"spec": spec.__dict__, "kind": kind, "doc": cmd_bank.__doc__}}, d / "bank.pt")
        print(kind, len(grids), "maps", flush=True)
    st = pd.DataFrame(stats)
    (OUT / "tuning").mkdir(parents=True, exist_ok=True)
    st.to_csv(OUT / "tuning/bank_stats.csv", index=False)
    print(st.groupby(["bank", "split"])[["obstacle_m2", "added_m2"]].describe().round(2).T)


def cmd_bank_free(args) -> None:
    """Test-time variant (coordinator follow-up, 2026-12-08): the selected static map with every obstacle cell
    outside the convex hull of the walked cells (``counts >= 1``) set free, i.e. unobserved space is walkable and
    only obstacles enclosed by observed walking remain. One map (index ``steps``) from all train recordings, for
    evaluating the om_rft_static checkpoints. Scored against the plan like the sweep (tuning/free_edge.csv)."""
    import torch
    from baselines.walkmap import MapBank
    tr = tracks()
    m, train, test = splits()
    sc = Scorer(tr, train, test)
    spec = best_spec()
    fr = OM.frame_of(spec.cell)
    C = Counts({r: tr[r] for r in train}, cells=(spec.cell,))
    c, e = C.sum(spec.cell, train)
    g = OM.build(spec, c, e, fr)
    free = OM.build(spec, c, e, fr)
    free.obstacle = free.obstacle & OM._hull(c >= 1)
    rows = [{"map": "static (selected)", **sc.score(g)}, {"map": "static, outside walked hull free", **sc.score(free)}]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tuning/free_edge.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.round(4).to_string())
    d = EXP / "static_free"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"bank": MapBank([free]).state(), "index": {"steps": 0},
                "rule": {"spec": spec.__dict__, "kind": "static_free", "doc": cmd_bank_free.__doc__}}, d / "bank.pt")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "tune", "amount", "time", "bank", "bank-free"])
    args = ap.parse_args(argv)
    {"cache": cmd_cache, "tune": cmd_tune, "amount": cmd_amount, "time": cmd_time, "bank": cmd_bank, "bank-free": cmd_bank_free}[args.stage](args)


if __name__ == "__main__":
    main()
