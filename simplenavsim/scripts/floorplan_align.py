"""Register the GDC floor plan (plan metres, X east / Y north) to the STEPS camera ground plane.

Fit on STEPS TRAIN recordings only (split manifest grouped-seed42); check on TEST.

Objective for a similarity T (STEPS -> plan), J = bad(T) + LAMBDA * chamfer(T):
* bad     - share of densified *moving* train samples that land on a ``wall`` cell or a ``behind`` cell (behind a
            door, exterior, outside the plan ROI). Moving = consecutive recorded steps (gap <= 2 steps) at
            0.3-3 m/s, joined every 0.05 m. Stationary detections are excluded because the camera projection
            smears standing / seated people radially by up to ~2 m (e.g. the 'fan' at STEPS (-1.5, 6), 96 %
            stationary), which would push the fit to rotate them out of walls. Single thin lines (``thin``) are
            ambiguous (glazing, railing, overhead or floor-edge line) and not counted.
* chamfer - mean distance (capped at CHAMFER_CAP m) from the outer edge of the visited region (0.25 m cells with
            >= 20 train samples that touch a cell with fewer) to the nearest drawn element (wall, behind or thin
            line). Edge cells on the data's own crop (x > 13.6 or y > 14.6: every recording stops exactly at
            x = 14, y = 15) are excluded. Camera field-of-view edges also enter (straight image borders project
            to straight ground lines), so this term is only a tie-breaker: LAMBDA = 0.01. With LAMBDA = 0.1 it
            outweighs ``bad`` and prefers orientations that put FOV edges on walls at the cost of 10-20x more
            moving samples inside walls (results/floorplan_2026-12-04/README.md, lambda sensitivity).

Search: every reflection x rotation (1 deg) x translation (0.2 m) by FFT correlation at 0.2 m, then the
N_RESTARTS best separated local optima are refined with Nelder-Mead over (theta, tx, ty, log scale) on the
0.05 m raster (Gaussian-smoothed, bilinear) with jittered starts.

    python simplenavsim/scripts/floorplan_align.py fit
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baselines import floorplan as FP  # noqa: E402
from baselines import walkmap as W  # noqa: E402

OUTDIR = ROOT / "experiments/floorplan"
LAMBDA, CHAMFER_CAP, COARSE = 0.01, 1.0, 0.2
N_RESTARTS = 8


def recordings(split: str) -> list[str]:
    m = pd.read_csv(ROOT / "datasets/steps/split_manifests/grouped-seed42.csv")
    return sorted(m[(m.dataset == "steps") & (m.split == split)].recording)


def samples(recs: list[str], moving: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Densified samples (walkmap.densify rule) of the recordings and their recording index; ``moving`` keeps
    only segments between consecutive recorded steps (gap <= 2) at 0.3-3 m/s."""
    pts, rid = [], []
    for k, r in enumerate(recs):
        f = pd.read_parquet(ROOT / "datasets/steps/converted" / f"{r}.traj.parquet").sort_values(["track_id", "step"])
        tid, step, xy = f.track_id.to_numpy(), f.step.to_numpy(), f[["x", "y"]].to_numpy(np.float64)
        gap = np.diff(step)
        seg = (tid[1:] == tid[:-1]) & (gap <= W.MAX_GAP) & np.isfinite(xy).all(1)[1:] & np.isfinite(xy).all(1)[:-1]
        if moving:
            v = np.linalg.norm(xy[1:] - xy[:-1], axis=1) / np.maximum(gap, 1) * 2.5
            seg &= (v >= 0.3) & (v <= 3.0)
        a, b = xy[:-1][seg], xy[1:][seg]
        n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / W.DENSIFY).astype(np.int64))
        rep = np.repeat(np.arange(len(n)), n)
        t = (np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)) / n[rep]
        p = a[rep] + t[:, None] * (b - a)[rep]
        if not moving:
            p = np.concatenate([p, xy[np.isfinite(xy).all(1)]])
        pts.append(p); rid.append(np.full(len(p), k))
    return np.concatenate(pts), np.concatenate(rid)


def boundary_points(pts: np.ndarray) -> np.ndarray:
    """Outer edge of the visited region: 0.25 m cells with >= 20 samples touching a cell with fewer, minus the
    data crop (x > 13.6 or y > 14.6)."""
    from scipy.ndimage import binary_erosion

    fr = W.grid_frame(pts, 0.25)
    vis = W.counts(pts, fr, 0.25) >= 20
    iy, ix = np.nonzero(vis & ~binary_erosion(vis))
    b = np.stack([fr[0] + (ix + 0.5) * 0.25, fr[1] + (iy + 0.5) * 0.25], 1)
    return b[(b[:, 0] < 13.6) & (b[:, 1] < 14.6)]


class Scorer:
    def __init__(self, plan: FP.PlanRaster, pts: np.ndarray, bnd: np.ndarray, smooth: float = 0.0):
        from scipy.ndimage import distance_transform_edt, gaussian_filter

        self.plan, self.pts, self.bnd = plan, pts, bnd
        bad = np.isin(plan.cls, (FP.WALL, FP.BEHIND)).astype(np.float32)
        self.bad = gaussian_filter(bad, smooth / plan.res) if smooth else bad
        self.dt = np.minimum(distance_transform_edt(plan.cls == FP.OPEN) * plan.res, CHAMFER_CAP).astype(np.float32)

    def _interp(self, img, xy, fill):
        from scipy.ndimage import map_coordinates

        c = np.stack([(xy[:, 1] - self.plan.y0) / self.plan.res - 0.5, (xy[:, 0] - self.plan.x0) / self.plan.res - 0.5])
        return map_coordinates(img, c, order=1, mode="constant", cval=fill)

    def terms(self, T: FP.Similarity, pts=None) -> tuple[float, float]:
        pts = self.pts if pts is None else pts
        return float(self._interp(self.bad, T.to_plan(pts), 1.0).mean()), float(self._interp(self.dt, T.to_plan(self.bnd), CHAMFER_CAP).mean())

    def J(self, T: FP.Similarity) -> float:
        b, c = self.terms(T)
        return b + LAMBDA * c


def coarse(plan: FP.PlanRaster, pts: np.ndarray, bnd: np.ndarray, angles_deg: np.ndarray):
    """Best J over translations for every (reflect, angle); returns landscape and best translation per cell."""
    from scipy.ndimage import distance_transform_edt, zoom
    from scipy.signal import fftconvolve

    f = int(round(COARSE / plan.res))
    ny, nx = (np.array(plan.cls.shape) // f) * f
    badf = np.isin(plan.cls, (FP.WALL, FP.BEHIND))
    bad = badf[:ny, :nx].reshape(ny // f, f, nx // f, f).mean((1, 3))
    dt = np.minimum(distance_transform_edt(plan.cls == FP.OPEN) * plan.res, CHAMFER_CAP)[:ny, :nx][::f, ::f]
    pad = 60                                                                   # 12 m of "outside" around the ROI
    bad = np.pad(bad, pad, constant_values=1.0)
    dt = np.pad(dt, pad, constant_values=CHAMFER_CAP)
    gx0, gy0 = plan.x0 - pad * COARSE, plan.y0 - pad * COARSE
    res = {}
    c0 = pts.mean(0)
    for refl in (1, -1):
        for a in angles_deg:
            T = FP.Similarity(math.radians(a), 0.0, 0.0, 1.0, refl)
            p, b = T.to_plan(pts - c0), T.to_plan(bnd - c0)
            lo = np.floor(np.minimum(p.min(0), b.min(0)) / COARSE).astype(int) - 1
            hi = np.ceil(np.maximum(p.max(0), b.max(0)) / COARSE).astype(int) + 1
            shp = (hi[1] - lo[1], hi[0] - lo[0])

            def img(q):
                ix, iy = np.floor(q[:, 0] / COARSE).astype(int) - lo[0], np.floor(q[:, 1] / COARSE).astype(int) - lo[1]
                return np.bincount(iy * shp[1] + ix, minlength=shp[0] * shp[1]).reshape(shp).astype(np.float64)

            ip, ib = img(p), img(b)
            # correlation: value at offset (oy, ox) = sum_k img[k] * map[k + o]
            cb = fftconvolve(bad, ip[::-1, ::-1], mode="valid") / len(p)
            cc = fftconvolve(dt, ib[::-1, ::-1], mode="valid") / len(b)
            J = cb + LAMBDA * cc
            k = np.unravel_index(np.argmin(J), J.shape)
            # offset -> translation: the image origin (lo) lands on map cell (k); plan = R p + t, cell centres
            tx = gx0 + (k[1] - lo[0]) * COARSE
            ty = gy0 + (k[0] - lo[1]) * COARSE
            t = np.array([tx, ty]) - T.matrix() @ c0                         # points were centred on c0
            res[(refl, float(a))] = (float(J[k]), float(cb[k]), float(cc[k]), float(t[0]), float(t[1]))
    return res


def refine(sc: Scorer, T0: FP.Similarity, rng, jitter=True, fix_scale=False) -> tuple[FP.Similarity, float]:
    """Nelder-Mead over (dtheta, dtx, dty[, log scale]); a weak prior 2 (log s)^2 keeps the scale near 1."""
    from scipy.optimize import minimize

    k = 3 if fix_scale else 4

    def unpack(v):
        return FP.Similarity(T0.theta + v[0], T0.tx + v[1], T0.ty + v[2], T0.scale * (1.0 if fix_scale else math.exp(v[3])), T0.reflect)

    v0 = np.array([rng.normal(0, math.radians(1.0)), *rng.normal(0, 0.3, 2), rng.normal(0, 0.02)])[:k] if jitter else np.zeros(k)
    simplex = v0 + np.vstack([np.zeros(k), np.diag([math.radians(1.5), 0.4, 0.4, 0.03][:k])])
    r = minimize(lambda v: sc.J(unpack(v)) + (0.0 if fix_scale else 2.0 * math.log(unpack(v).scale) ** 2), v0,
                 method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-6, maxiter=1500))
    return unpack(r.x), float(r.fun)


def cmd_fit(args) -> None:
    from scipy.ndimage import minimum_filter1d

    OUTDIR.mkdir(parents=True, exist_ok=True)
    plan = FP.build_plan_raster()
    rng = np.random.default_rng(0)
    tr = recordings("train")
    pts, rid = samples(tr)
    mov, _ = samples(tr, moving=True)
    bnd = boundary_points(pts)
    print(f"train samples {len(pts)} (moving {len(mov)}), boundary points {len(bnd)}", flush=True)
    sub = mov[rng.choice(len(mov), min(len(mov), 400_000), replace=False)]
    angles = np.arange(0, 360, 1.0)
    land = coarse(plan, sub, bnd, angles)
    rows = [dict(reflect=k[0], angle=k[1], J=v[0], bad=v[1], chamfer=v[2], tx=v[3], ty=v[4]) for k, v in land.items()]
    L = pd.DataFrame(rows)
    L.to_csv(OUTDIR / "coarse_landscape.csv", index=False)
    # separated local optima (circular in angle, per reflection)
    starts = []
    for refl, g in L.groupby("reflect"):
        Jv = g.sort_values("angle").J.to_numpy()
        lm = Jv == minimum_filter1d(Jv, 21, mode="wrap")
        starts += g.sort_values("angle")[lm].to_dict("records")
    starts = sorted(starts, key=lambda r: r["J"])[:N_RESTARTS]
    sc = Scorer(plan, sub, bnd, smooth=0.1)
    hard = Scorer(plan, sub, bnd)
    fits = []
    for s0 in starts:
        T0 = FP.Similarity(math.radians(s0["angle"]), s0["tx"], s0["ty"], 1.0, int(s0["reflect"]))
        for rep in range(5):
            fix = rep == 4                                  # last restart: scale fixed at 1
            T0r = FP.Similarity(T0.theta, T0.tx, T0.ty, 1.0, T0.reflect)
            T, j = refine(sc, T0r, rng, jitter=rep > 0, fix_scale=fix)
            T, j = refine(sc, T, rng, jitter=False, fix_scale=fix)
            b, c = hard.terms(T)
            fits.append(dict(start_reflect=s0["reflect"], start_angle=s0["angle"], start_J=s0["J"], rep=rep, fixed_scale=fix,
                             theta_deg=math.degrees(T.theta) % 360, tx=T.tx, ty=T.ty, scale=T.scale, reflect=T.reflect,
                             J_smooth=j, bad=b, chamfer=c, J=b + LAMBDA * c))
            print(fits[-1], flush=True)
    F = pd.DataFrame(fits).sort_values("J")
    F.to_csv(OUTDIR / "refine_restarts.csv", index=False)
    best = F.iloc[0]
    T = FP.Similarity(math.radians(best.theta_deg), best.tx, best.ty, best.scale, int(best.reflect))
    # final residuals on all train samples and on test samples, per recording
    out = {}
    te = recordings("test")
    sets = {"train": (pts, rid, tr), "train_moving": (mov, samples(tr, moving=True)[1], tr),
            "test": (*samples(te), te), "test_moving": (*samples(te, moving=True), te)}
    for split, (P, R, names) in sets.items():
        c = plan.lookup(T.to_plan(P))
        per = pd.DataFrame(dict(rec=np.array(names)[R], wall=c == FP.WALL, behind=c == FP.BEHIND, thin=c == FP.THIN))
        g = per.groupby("rec")[["wall", "behind", "thin"]].mean()
        g.to_csv(OUTDIR / f"residual_{split}.csv")
        out[split] = dict(samples=int(len(P)), wall=float((c == FP.WALL).mean()), behind=float((c == FP.BEHIND).mean()),
                          thin=float((c == FP.THIN).mean()),
                          per_rec_wall_median=float(g.wall.median()), per_rec_wall_max=float(g.wall.max()),
                          per_rec_behind_median=float(g.behind.median()), per_rec_behind_max=float(g.behind.max()))
    near = F[(F.reflect == best.reflect) & (np.abs(((F.theta_deg - best.theta_deg + 180) % 360) - 180) < 3)
             & (np.hypot(F.tx - best.tx, F.ty - best.ty) < 1.0)]
    out["restarts_converged"] = dict(n=int(len(near)), of=int(len(F)),
                                     theta_sd_deg=float(near.theta_deg.std()), t_sd_m=float(np.hypot(near.tx.std(), near.ty.std())),
                                     scale_sd=float(near.scale.std()))
    out["second_best_other_basin"] = F[~F.index.isin(near.index)].iloc[0][["theta_deg", "reflect", "tx", "ty", "bad", "chamfer", "J"]].to_dict() if len(F) > len(near) else None
    T.save(OUTDIR / "transform.json", objective=dict(lambda_=LAMBDA, chamfer_cap=CHAMFER_CAP), residuals={k: out[k] for k in sets})
    (OUTDIR / "fit_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("fit")
    args = ap.parse_args(argv)
    {"fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
