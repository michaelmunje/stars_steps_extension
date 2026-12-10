"""THÖR-MAGNI (Schreiter et al., IJRR 2024; Zenodo 10.5281/zenodo.10554472 v1.1, CC BY 4.0) -> the project's 0.4 s format.

Self-contained (numpy / pandas / pyarrow only) so it can run with ``python -I`` on the untrusted download:

    python -I src/datasets_preprocessing/thor_magni/convert.py <unzipped dir containing THOR_MAGNI/> datasets/thor_magni

Source: ``THOR_MAGNI/CSVs_Scenarios/Scenario_<k>/THOR-Magni_<ddmmyy>_SC<k><cond>_R<run>.csv``: Qualisys motion capture at
100 Hz (``Time`` in s, positions in mm), one rigid body per participant helmet (``Helmet_<n>``), the robot
(``DARKO_Robot``) and, in scenarios 2-3, a carried object (``LO1``, dropped). A header block gives ``BODY_NAMES`` /
``BODY_ROLES``. ``goals_positions.csv`` gives the 7 goal stations of each recording day (mm).

Positions. The rigid-body centroid equals the mean of the body's markers and is only reported when all markers are
visible (about 55% of helmet frames). Restoration: on frames with a partial marker set, the centroid is estimated as
the mean over visible markers of (marker + that marker's offset to the centroid at the nearest fully visible frame).
Markers farther than ``GHOST_M`` from the median of the visible markers are dropped first (mislabelled / ghost
markers). The 100 Hz estimates are reduced to 0.1 s bins (median), bins further than ``OUTLIER_LONG_M`` from a +-1.5 s
running median and then further than ``OUTLIER_M`` from a +-0.5 s running median are dropped (tracking glitches), a +-0.2 s running mean is applied (head sway), and the result is interpolated at the
0.4 s grid (step k = recording time 0 + 0.4 k s). Gaps up to ``MAX_BRIDGE_S`` are bridged; longer gaps leave steps
missing; a gap over ``SPLIT_GAP_S`` or a jump between consecutive samples faster than ``JUMP_SPEED`` (tracking
errors, e.g. marker labels swapped between helmets) starts a new track; pieces shorter than ``MIN_PIECE_S`` are dropped. Where two tracks are closer than ``DUP_M``
(one helmet's markers attributed to another), the shorter track's sample is dropped.

Trips. Participants stay in the room for the whole 4-min recording and walk between goal stations. The project's
oracle goal is "the track's last position", so each participant track is cut into trips: every visit to one of the
day's goal stations (a run of >= 2 steps within ``GOAL_RADIUS_M`` of it) cuts the track once, at the visit's slowest
step. Stops elsewhere (e.g. yielding to the robot) never cut a trip, so a pedestrian's response to the robot does not
define its own goal.

Output (``datasets/thor_magni``):

* ``converted/<rec>.traj.parquet``: pedestrians (helmets) only, canonical schema (track_id = trip, step, x, y, heading NaN).
* ``robot/<rec>.robot.parquet``: the robot as a separate track (``track_id`` = ``ROBOT_ID``, ``is_robot``), same
  processing, gaps up to ``MAX_BRIDGE_S`` bridged.
* ``tracks/<rec>.tracks.parquet``: per trip: helmet, role (BODY_ROLES), trip index, first / last step, end reason.
* ``splits.json``, ``conversion_report.json``, ``source.json``.

Recordings are renamed ``<scenario>_<ddmmyy>_r<run>`` (e.g. ``sc3a_120522_r1``). Scenario kinds: sc1a/sc1b/sc2 =
stationary robot (an obstacle), sc3a (differential drive) / sc3b (omnidirectional) = teleoperated moving robot among
the participants, sc4a/sc4b/sc5 = robot carrying the ARMoD that approaches and talks to participants (HRI).
No obstacle coordinates are released (only PNG maps); obstacles are not converted.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STEP_S = 0.4
BIN_S = 0.1
MAX_BRIDGE_S = 1.2
SPLIT_GAP_S = 3.0
JUMP_SPEED = 3.0           # consecutive cleaned samples implying a faster move: a tracking jump, split there
DUP_M = 0.15              # two tracks closer than this at a step: one is a duplicate (label swap)
MIN_PIECE_S = 2.0         # pieces shorter than this (between gaps / jumps) are dropped
GHOST_M = 0.4
OUTLIER_M = 0.3
OUTLIER_LONG_M = 0.5
SMOOTH_S = 0.2
GOAL_RADIUS_M = 1.5
ROBOT_ID = -1
SCHEMA = pa.schema([pa.field("track_id", pa.int32(), False), pa.field("step", pa.int32(), False),
                    pa.field("x", pa.float32(), False), pa.field("y", pa.float32(), False),
                    pa.field("heading", pa.float32(), True)])
KINDS = {"sc1a": "stationary", "sc1b": "stationary", "sc2": "stationary", "sc3a": "moving", "sc3b": "moving",
         "sc4a": "hri", "sc4b": "hri", "sc5": "hri"}
# Splits by recording day (= participant group), fixed before any evaluation. Moving-robot (sc3) and stationary
# recordings: days 120522 + 130522 train, 170522 val, 180522 test. HRI (300922, one day): test only (zero-shot).
DAY_ROLE = {"120522": "train", "130522": "train", "170522": "val", "180522": "test", "300922": "test"}
GOAL_DAY = {"120522": "1205", "130522": "1305", "170522": "1705", "180522": "1805", "300922": "3009"}


def header(path: Path) -> tuple[dict, int]:
    hdr = {}
    with open(path, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if row[0] == "Frame":
                return hdr, i
            hdr[row[0]] = [v for v in row[1:] if v != ""]
    raise ValueError(f"no data header in {path}")


def restore(d: pd.DataFrame, body: str) -> tuple[np.ndarray, dict]:
    """[T, 2] metres (NaN where no marker is visible) and restoration statistics."""
    markers = sorted({c.rsplit(" ", 1)[0] for c in d.columns if c.startswith(f"{body} - ")})
    M = np.stack([d[[f"{m} X", f"{m} Y"]].to_numpy(np.float64) for m in markers], 1) / 1000.0     # [T, K, 2]
    C = d[[f"{body} Centroid_X", f"{body} Centroid_Y"]].to_numpy(np.float64) / 1000.0
    vis = np.isfinite(M).all(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(vis[..., None], M, np.nan), 1)
    ghost = vis & (np.linalg.norm(M - med[:, None], axis=-1) > GHOST_M)
    vis &= ~ghost
    full = np.isfinite(C).all(-1)
    T = len(d)
    idx = np.flatnonzero(full)
    pos = np.where(full[:, None], C, np.nan)
    partial = ~full & vis.any(1)
    if len(idx) and partial.any():
        t = np.flatnonzero(partial)
        j = np.clip(np.searchsorted(idx, t), 1, len(idx) - 1) if len(idx) > 1 else np.zeros(len(t), int)
        near = idx[j] if len(idx) == 1 else np.where(np.abs(idx[j - 1] - t) <= np.abs(idx[j] - t), idx[j - 1], idx[j])
        off = C[near][:, None] - M[near]                                                          # [P, K, 2]
        est = M[t] + off
        v = vis[t] & np.isfinite(off).all(-1)
        with np.errstate(all="ignore"):
            pos[t] = np.nansum(np.where(v[..., None], est, 0.0), 1) / v.sum(1, keepdims=True)
        pos[t[v.sum(1) == 0]] = np.nan
        far = np.abs(near - t) / 100.0
    else:
        far = np.zeros(0)
    ok = np.isfinite(pos).all(-1)
    stats = {"frames": T, "centroid_frac": round(float(full.mean()), 3), "restored_frac": round(float((ok & ~full).mean()), 3),
             "missing_frac": round(float((~ok).mean()), 3), "ghost_marker_obs": int(ghost.sum()),
             "restored_nearest_full_s_q50_95": [round(float(q), 2) for q in np.quantile(far, [.5, .95])] if len(far) else None,
             "markers": len(markers)}
    return pos, stats


def to_bins(time_s: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median per 0.1 s bin (centred on multiples of 0.1 s): bin times [B] and positions [B, 2] (NaN = empty)."""
    b = np.round(time_s / BIN_S).astype(np.int64)
    frame = pd.DataFrame({"b": b, "x": pos[:, 0], "y": pos[:, 1]}).dropna()
    g = frame.groupby("b")[["x", "y"]].median()
    nb = int(b.max()) + 1
    out = np.full((nb, 2), np.nan)
    out[g.index.to_numpy()] = g.to_numpy()
    return np.arange(nb) * BIN_S, out


def clean(xy: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop bins far from a running median (two passes: > OUTLIER_LONG_M from the +-1.5 s median, which removes
    tracking glitches of up to ~1.5 s such as marker-label swaps, then > OUTLIER_M from the +-0.5 s median), then a
    +-SMOOTH_S running mean (NaN-aware)."""
    xy = xy.copy()
    dropped = 0
    for half, thr in ((1.5, OUTLIER_LONG_M), (0.5, OUTLIER_M)):
        w = int(round(half / BIN_S)) * 2 + 1
        med = pd.DataFrame(xy).rolling(w, center=True, min_periods=3).median().to_numpy()
        bad = np.isfinite(xy).all(1) & (np.linalg.norm(xy - med, axis=1) > thr)
        xy[bad] = np.nan
        dropped += int(bad.sum())
    bad = np.zeros(len(xy), bool)
    ws = int(round(SMOOTH_S / BIN_S)) * 2 + 1
    sm = pd.DataFrame(xy).rolling(ws, center=True, min_periods=1).mean().to_numpy().copy()
    sm[~np.isfinite(xy).all(1)] = np.nan
    return sm, dropped


def to_grid(t: np.ndarray, xy: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous segments (split at gaps > SPLIT_GAP_S and at jumps > JUMP_SPEED; pieces < MIN_PIECE_S dropped) of
    (grid steps, positions); gaps <= MAX_BRIDGE_S bridged."""
    ok = np.isfinite(xy).all(1)
    t, xy = t[ok], xy[ok]
    if len(t) < 2:
        return []
    out = []
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t) > JUMP_SPEED      # tracking jumps (label swaps)
    for seg in np.split(np.arange(len(t)), np.flatnonzero((np.diff(t) > SPLIT_GAP_S) | jump) + 1):
        ts, ps = t[seg], xy[seg]
        if len(ts) < 2 or ts[-1] - ts[0] < MIN_PIECE_S:
            continue
        k = np.arange(int(np.ceil(ts[0] / STEP_S - 1e-9)), int(np.floor(ts[-1] / STEP_S + 1e-9)) + 1)
        if not len(k):
            continue
        g = k * STEP_S
        r = np.clip(np.searchsorted(ts, g - 1e-9), 1, len(ts) - 1)
        gap = ts[r] - ts[r - 1]
        keep = gap <= MAX_BRIDGE_S + 1e-9
        pos = np.stack([np.interp(g, ts, ps[:, 0]), np.interp(g, ts, ps[:, 1])], 1)
        out.append((k[keep], pos[keep]))
    return out


def trips(k: np.ndarray, pos: np.ndarray, goals: np.ndarray) -> list[tuple[int, int, str]]:
    """Index ranges [a, b] (inclusive) of trips. Every visit to a goal station (a run of >= 2 steps within
    GOAL_RADIUS_M of one station) cuts the track once, at the visit's slowest step."""
    n = len(k)
    if n < 3:
        return [(0, n - 1, "track_end")]
    v = np.full(n, np.inf)
    cont = (k[2:] - k[:-2]) == 2
    v[1:-1] = np.where(cont, np.linalg.norm(pos[2:] - pos[:-2], axis=1) / (2 * STEP_S), np.inf)
    d = np.linalg.norm(pos[:, None] - goals[None], axis=-1)                  # [n, G]
    near = d.min(1) <= GOAL_RADIUS_M
    station = d.argmin(1)
    cuts = []
    i = 0
    while i < n:
        if not near[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and near[j + 1] and station[j + 1] == station[i] and k[j + 1] - k[j] == 1:
            j += 1
        if j > i:
            mid = i + int(np.argmin(v[i:j + 1]))
            if 0 < mid < n - 1:
                cuts.append(mid)
        i = j + 1
    out, a = [], 0
    for c in cuts:
        if c > a:
            out.append((a, c, "goal_visit"))
            a = c + 1
    out.append((a, n - 1, "track_end"))
    return out


def drop_duplicates(traj: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Steps where two tracks are within DUP_M (a helmet's markers picked up as another's after a label swap): the
    sample of the shorter track is dropped."""
    length = traj.groupby("track_id").size()
    drop = []
    for _, g in traj.groupby("step"):
        if len(g) < 2:
            continue
        xy = g[["x", "y"]].to_numpy(np.float64)
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        i, j = np.nonzero(np.triu(d < DUP_M, 1))
        for a, b in zip(i, j):
            ta, tb = g.track_id.iloc[a], g.track_id.iloc[b]
            drop.append(g.index[a] if length[ta] < length[tb] else g.index[b])
    return traj.drop(index=sorted(set(drop))).reset_index(drop=True), len(set(drop))


def write(frame: pd.DataFrame, path: Path, meta: dict, schema=None) -> None:
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def body_grid(d, body):
    pos, st = restore(d, body)
    tb, xy = to_bins(d["Time"].to_numpy(np.float64), pos)
    xy, dropped = clean(xy)
    st["outlier_bins_dropped"] = dropped
    return to_grid(tb, xy), st


def convert_recording(path: Path, goals_all: pd.DataFrame, out: Path) -> dict:
    m = re.fullmatch(r"THOR-Magni_(\d{6})_SC(\d)([AB]?)_R(\d)\.csv", path.name)
    day, sc, cond, run = m.groups()
    scen = f"sc{sc}{cond.lower()}"
    name = f"{scen}_{day}_r{run}"
    hdr, skip = header(path)
    names, roles = hdr["BODY_NAMES"], hdr["BODY_ROLES"]
    d = pd.read_csv(path, skiprows=skip, na_values=["N/A"], low_memory=False)
    dt = float(np.median(np.diff(d["Time"].to_numpy(np.float64))))
    goals = goals_all[goals_all.day.astype(str) == GOAL_DAY[day]][["x", "y"]].to_numpy(np.float64) / 1000.0
    rows, tracks, bodies, next_id = [], [], {}, 0
    for body, role in zip(names, roles):
        if not body.startswith("Helmet"):
            continue
        segs, st = body_grid(d, body)
        bodies[body] = st
        for k, pos in segs:
            for a, b, why in trips(k, pos, goals):
                if b - a + 1 < 2:
                    continue
                kk, pp = k[a:b + 1], pos[a:b + 1]
                rows.append(pd.DataFrame({"track_id": np.full(len(kk), next_id, np.int32), "step": kk.astype(np.int32),
                                          "x": pp[:, 0].astype(np.float32), "y": pp[:, 1].astype(np.float32),
                                          "heading": np.full(len(kk), np.nan, np.float32)}))
                tracks.append({"track_id": next_id, "helmet": body, "role": role.strip(), "first_step": int(kk[0]),
                               "last_step": int(kk[-1]), "end": why,
                               "goal_dist": float(np.linalg.norm(goals - pp[-1], axis=1).min())})
                next_id += 1
    traj = pd.concat(rows, ignore_index=True)
    traj, dup = drop_duplicates(traj)
    rsegs, rst = body_grid(d, "DARKO_Robot")
    rrole = roles[names.index("DARKO_Robot")]
    rk = np.concatenate([k for k, _ in rsegs])
    rp = np.concatenate([p for _, p in rsegs])
    last_step = int(max(traj.step.max(), rk.max()))
    meta = {"dataset": "thor_magni", "scene_id": f"thor_magni_{GOAL_DAY[day]}", "scene_sequence": name, "recording": name,
            "canonical_schema_version": 3, "canonical_hz": 2.5, "coordinate_frame": "metric_world_xy_m (Qualisys, mm/1000)",
            "position_representation": "helmet rigid-body centroid (restored from partial markers)", "source_file": path.name,
            "resampling": f"0.1 s median bins, outlier > {OUTLIER_M} m from 1 s running median dropped, +-{SMOOTH_S} s mean, "
            f"linear interpolation at 0.4 s; gaps <= {MAX_BRIDGE_S} s bridged; gap > {SPLIT_GAP_S} s new track; "
            f"trips cut at goal-station visits", "heading": "not provided (NaN)"}
    write(traj, out / "converted" / f"{name}.traj.parquet", meta, SCHEMA)
    write(pd.DataFrame(tracks), out / "tracks" / f"{name}.tracks.parquet", {"recording": name})
    robot = pd.DataFrame({"track_id": np.full(len(rk), ROBOT_ID, np.int32), "step": rk.astype(np.int32),
                          "x": rp[:, 0], "y": rp[:, 1], "is_robot": True})
    write(robot, out / "robot" / f"{name}.robot.parquet", {"recording": name, "robot_type": rrole, "motion": KINDS[scen]})

    def speeds(f):
        s = f.sort_values(["track_id", "step"])
        dd = s.groupby("track_id")[["x", "y", "step"]].diff()
        return (np.hypot(dd.x, dd.y) / STEP_S)[dd.step == 1].to_numpy()
    sp = speeds(traj)
    rv = np.linalg.norm(np.diff(rp, axis=0), axis=1)[np.diff(rk) == 1] / STEP_S
    # robot marker extent (footprint) from the first fully visible frame
    rm = sorted({c.rsplit(" ", 1)[0] for c in d.columns if c.startswith("DARKO_Robot - ")})
    RM = np.stack([d[[f"{x} X", f"{x} Y"]].to_numpy(np.float64) for x in rm], 1) / 1000.0
    RC = d[["DARKO_Robot Centroid_X", "DARKO_Robot Centroid_Y"]].to_numpy(np.float64) / 1000.0
    fv = np.flatnonzero(np.isfinite(RC).all(1) & np.isfinite(RM).all((1, 2)))
    extent = float(np.median(np.linalg.norm(RM[fv] - RC[fv][:, None], axis=-1).max(1))) if len(fv) else None
    ends = pd.DataFrame(tracks)
    return {"recording": name, "scenario": scen, "kind": KINDS[scen], "day": day, "run": int(run), "source": path.name,
            "source_dt_s": round(dt, 4), "duration_min": round(float(d["Time"].iloc[-1]) / 60, 2), "steps": last_step + 1,
            "helmets": len(bodies), "roles": sorted({r.strip() for b, r in zip(names, roles) if b.startswith("Helmet")}),
            "trips": int(next_id), "trips_goal_visit": int((ends.end == "goal_visit").sum()),
            "trip_len_s_q10_50_90": [round(float(q) * STEP_S, 1) for q in np.quantile(ends.last_step - ends.first_step + 1, [.1, .5, .9])],
            "ped_steps": int(len(traj)), "duplicate_steps_dropped": dup, "ped_coverage": round(len(traj) / (len(bodies) * (last_step + 1)), 3),
            "speed_q10_50_90_99": [round(float(q), 2) for q in np.quantile(sp, [.1, .5, .9, .99])],
            "moving_frac_speed_gt_0.3": round(float((sp > 0.3).mean()), 3),
            "x_range": [round(float(traj.x.min()), 1), round(float(traj.x.max()), 1)],
            "y_range": [round(float(traj.y.min()), 1), round(float(traj.y.max()), 1)],
            "robot_role": rrole, "robot_steps": int(len(rk)), "robot_missing_steps": int(last_step + 1 - len(rk)),
            "robot_speed_q10_50_90_99": [round(float(q), 2) for q in np.quantile(rv, [.1, .5, .9, .99])],
            "robot_moving_frac_speed_gt_0.1": round(float((rv > 0.1).mean()), 3),
            "robot_x_range": [round(float(rp[:, 0].min()), 1), round(float(rp[:, 0].max()), 1)],
            "robot_y_range": [round(float(rp[:, 1].min()), 1), round(float(rp[:, 1].max()), 1)],
            "robot_marker_extent_m": None if extent is None else round(extent, 2),
            "restoration": {"robot": rst, **bodies}}


def main() -> None:
    raw, out = Path(sys.argv[1]) / "THOR_MAGNI", Path(sys.argv[2])
    if (out / "converted").exists():
        raise SystemExit(f"{out} exists; remove it first (never overwrite silently)")
    goals = pd.read_csv(raw / "goals_positions.csv")
    reports = []
    for path in sorted((raw / "CSVs_Scenarios").glob("Scenario_*/THOR-Magni_*.csv")):
        reports.append(convert_recording(path, goals, out))
        r = reports[-1]
        print(json.dumps({k: v for k, v in r.items() if k != "restoration"}), flush=True)
    sp = {"strategy": "by recording day (participant group): 120522+130522 train, 170522 val, 180522 test; HRI day 300922 test",
          "recordings": {r["recording"]: DAY_ROLE[r["day"]] for r in reports},
          "kinds": {r["recording"]: r["kind"] for r in reports}}
    (out / "splits.json").write_text(json.dumps(sp, indent=1))
    (out / "conversion_report.json").write_text(json.dumps(reports, indent=1))
    (out / "source.json").write_text(json.dumps({
        "dataset": "THÖR-MAGNI (Schreiter et al., IJRR 2024), Zenodo record 10554472 (v1.1, CSVs), CC BY 4.0",
        "archive": "THOR_MAGNI.zip md5 b24a07481db6530afb8ecc4d62f7ee15",
        "converter": "src/datasets_preprocessing/thor_magni/convert.py (branch thor-magni)",
        **{k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}}, indent=1))


if __name__ == "__main__":
    main()
