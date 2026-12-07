"""PeRoI (Agrawal et al., ICRA 2026; Zenodo "dataset sample", CC BY 4.0) -> the project's 0.4 s format.

Self-contained (numpy / pandas / pyarrow only) so it can run with ``python -I`` on the untrusted download:

    python -I src/datasets_preprocessing/peroi/convert.py <unzipped dir containing data/> datasets/peroi

Source: ``data/{no_robot,stationary_robot,dynamic_robot}/<rec>/filtered_trajectories_labeled_and_robot_relabelled.csv``
(Frame_Number = epoch ms at ~15 Hz, Pedestrian_ID, X/Y_Position m, Robot_Presence, Robot_Type, Robot_Influence,
X/Y_Robot) and ``transformed_obstacles.csv`` (wall points, same frame).

Output (``datasets/peroi``):

* ``converted/<rec>.traj.parquet``: pedestrians only, canonical schema (track_id, step, x, y, heading = NaN),
  step k = recording start + 0.4 s * k. Positions are linearly interpolated from the source samples at the grid
  times (the source tracks are already filtered; their 0.4 s speed distribution matches ETH's). Source gaps up to
  ``MAX_BRIDGE_S`` are bridged; longer gaps leave the steps missing; a gap over ``SPLIT_GAP_S`` starts a new track id.
* ``robot/<rec>.robot.parquet``: the robot as a separate track (``track_id`` = ``ROBOT_ID``, ``is_robot`` = True),
  step, x, y, ``interpolated`` (bridged step). Stationary robots: their (constant) position at every step. The
  moving robot (Go1): source samples further than ``ROBOT_OUTLIER_M`` from a +-0.5 s running median are dropped
  (tracker jumps), the rest smoothed by a +-0.4 s running mean (jitter), then the same interpolation with gaps up to ``MAX_BRIDGE_S`` bridged.
* ``tracks/<rec>.tracks.parquet``: per track: source Pedestrian_ID, Robot_Influence label (avoid / neutral /
  attract / none), robot type.
* ``obstacles/<rec>.obstacles.parquet``: wall points (x, y), copied.
* ``splits.json`` (role of every recording, or of every time chunk of the moving-robot recording),
  ``conversion_report.json`` (per-recording counts and sanity statistics).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STEP_MS = 400
MAX_BRIDGE_S = 1.2           # bridge source gaps up to 3 steps
SPLIT_GAP_S = 3.0            # longer gaps: a new track id
ROBOT_OUTLIER_M = 0.5
ROBOT_SMOOTH_MS = 400        # moving robot: centred running mean +-0.4 s after outlier removal (tracker jitter)
ROBOT_ID = -1
CSV = "filtered_trajectories_labeled_and_robot_relabelled.csv"
SCHEMA = pa.schema([pa.field("track_id", pa.int32(), False), pa.field("step", pa.int32(), False),
                    pa.field("x", pa.float32(), False), pa.field("y", pa.float32(), False),
                    pa.field("heading", pa.float32(), True)])
# Splits (README "Splits"): robot recordings are held out by recording; the single moving-robot recording is cut
# into 6 equal contiguous time chunks (from the first valid robot sample) with roles CHUNK_ROLES; windows must lie
# inside one chunk. No-robot recordings: NOROBOT_TEST / NOROBOT_VAL, the rest train.
STATIONARY_ROLES = {"stationary_hsr_1737455747": "train", "stationary_go2_1737975940": "train",
                    "stationary_go1_1738146369": "val",
                    "stationary_steve_1737541545": "test", "stationary_go1_1738758438": "test"}
CHUNK_ROLES = ["train", "test", "train", "val", "train", "test"]
NOROBOT_TEST = ["norobot_1738578893", "norobot_1738746257", "norobot_1739357483"]
NOROBOT_VAL = ["norobot_1737971338", "norobot_1738662282"]


def recording_name(kind: str, folder: str) -> str:
    stamp, _, robot = folder.partition("(")
    robot = robot.rstrip(")").lower()
    return {"no_robot": f"norobot_{stamp}", "stationary_robot": f"stationary_{robot}_{stamp}",
            "dynamic_robot": f"dynamic_{robot}_{stamp}"}[kind]


def to_grid(t_ms: np.ndarray, xy: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid steps, positions and bridged-flag of one contiguous source segment (``t_ms`` sorted, unique)."""
    k = np.arange(int(np.ceil((t_ms[0] - t0) / STEP_MS)), int(np.floor((t_ms[-1] - t0) / STEP_MS)) + 1)
    if not len(k):
        return k, np.zeros((0, 2)), np.zeros(0, bool)
    grid = t0 + k * STEP_MS
    right = np.clip(np.searchsorted(t_ms, grid, side="left"), 1, len(t_ms) - 1)
    exact = t_ms[np.clip(np.searchsorted(t_ms, grid), 0, len(t_ms) - 1)] == grid
    gap = (t_ms[right] - t_ms[right - 1]) / 1000.0
    keep = exact | (gap <= MAX_BRIDGE_S)
    pos = np.stack([np.interp(grid, t_ms, xy[:, 0]), np.interp(grid, t_ms, xy[:, 1])], 1)
    bridged = ~exact & (gap > 1.0 / 7)        # interpolated across a missing source frame (15 Hz period ~0.067 s)
    return k[keep], pos[keep], bridged[keep]


def segments(t_ms: np.ndarray):
    """Index ranges of ``t_ms`` split at gaps > SPLIT_GAP_S."""
    cut = np.flatnonzero(np.diff(t_ms) / 1000.0 > SPLIT_GAP_S) + 1
    return np.split(np.arange(len(t_ms)), cut)


def clean_robot(t_ms: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop moving-robot samples > ROBOT_OUTLIER_M from the +-0.5 s running median (tracker jumps)."""
    med = np.empty_like(xy)
    lo = np.searchsorted(t_ms, t_ms - 500, side="left")
    hi = np.searchsorted(t_ms, t_ms + 500, side="right")
    for i in range(len(t_ms)):
        med[i] = np.median(xy[lo[i]:hi[i]], axis=0)
    ok = np.linalg.norm(xy - med, axis=1) <= ROBOT_OUTLIER_M
    t_ms, xy = t_ms[ok], xy[ok]
    lo = np.searchsorted(t_ms, t_ms - ROBOT_SMOOTH_MS, side="left")
    hi = np.searchsorted(t_ms, t_ms + ROBOT_SMOOTH_MS, side="right")
    smooth = np.stack([xy[a:b].mean(0) for a, b in zip(lo, hi)])
    return t_ms, smooth, int((~ok).sum())


def write(frame: pd.DataFrame, path: Path, meta: dict, schema=None) -> None:
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def convert_recording(kind: str, folder: Path, out: Path) -> dict:
    name = recording_name(kind, folder.name)
    d = pd.read_csv(folder / CSV)
    d = d.sort_values(["Pedestrian_ID", "Frame_Number"]).drop_duplicates(["Pedestrian_ID", "Frame_Number"])
    t0 = int(d.Frame_Number.min())
    rows, tracks, next_id, bridged_steps = [], [], 0, 0
    for pid, g in d.groupby("Pedestrian_ID", sort=True):
        t, xy = g.Frame_Number.to_numpy(np.int64), g[["X_Position", "Y_Position"]].to_numpy(np.float64)
        for seg in segments(t):
            if len(seg) < 2:
                continue
            k, pos, br = to_grid(t[seg], xy[seg], t0)
            if len(k) < 2:
                continue
            rows.append(pd.DataFrame({"track_id": np.full(len(k), next_id, np.int32), "step": k.astype(np.int32),
                                      "x": pos[:, 0].astype(np.float32), "y": pos[:, 1].astype(np.float32),
                                      "heading": np.full(len(k), np.nan, np.float32)}))
            tracks.append({"track_id": next_id, "pedestrian_id": int(pid), "influence": str(g.Robot_Influence.iloc[0]),
                           "robot_type": str(g.Robot_Type.iloc[0]) if g.Robot_Type.notna().any() else "none",
                           "first_step": int(k[0]), "last_step": int(k[-1])})
            bridged_steps += int(br.sum())
            next_id += 1
    traj = pd.concat(rows, ignore_index=True)
    last_step = int(traj.step.max())
    meta = {"dataset": "peroi", "scene_id": "peroi", "scene_sequence": name, "recording": name,
            "canonical_schema_version": 3, "canonical_hz": 2.5, "coordinate_frame": "metric_world_xy_m",
            "position_representation": "original_converted_coordinates", "source_folder": f"{kind}/{folder.name}",
            "time_origin_epoch_ms": t0, "resampling": f"linear interpolation at 0.4 s grid; gaps <= {MAX_BRIDGE_S} s bridged; "
            f"gap > {SPLIT_GAP_S} s starts a new track", "heading": "not provided (NaN)"}
    write(traj, out / "converted" / f"{name}.traj.parquet", meta, SCHEMA)
    write(pd.DataFrame(tracks), out / "tracks" / f"{name}.tracks.parquet", {"recording": name})
    obstacles = pd.read_csv(folder / "transformed_obstacles.csv")
    write(obstacles[["x", "y"]].astype(np.float64), out / "obstacles" / f"{name}.obstacles.parquet", {"recording": name})

    # 0.4 s speeds (consecutive steps) for the sanity report
    s = traj.sort_values(["track_id", "step"])
    dd = s.groupby("track_id")[["x", "y", "step"]].diff()
    speed = (np.hypot(dd.x, dd.y) / 0.4)[dd.step == 1]
    report = {"recording": name, "kind": kind, "source_rows": int(len(d)), "source_pedestrians": int(d.Pedestrian_ID.nunique()),
              "tracks": int(next_id), "steps": last_step + 1, "duration_min": round((last_step + 1) * 0.4 / 60, 1),
              "ped_steps": int(len(traj)), "bridged_ped_steps": bridged_steps,
              "source_frame_dt_ms_median": float(np.median(np.diff(np.unique(d.Frame_Number)))),
              "speed_q10_50_90_99": [round(float(q), 2) for q in np.quantile(speed, [.1, .5, .9, .99])],
              "x_range": [round(float(traj.x.min()), 1), round(float(traj.x.max()), 1)],
              "y_range": [round(float(traj.y.min()), 1), round(float(traj.y.max()), 1)],
              "influence_tracks": pd.DataFrame(tracks).influence.value_counts().to_dict(),
              "robot_type": tracks[0]["robot_type"] if tracks else "none"}

    if kind != "no_robot":
        frames = d.drop_duplicates("Frame_Number").sort_values("Frame_Number")
        frames = frames[frames.X_Robot.notna() & frames.Y_Robot.notna()]
        t, xy = frames.Frame_Number.to_numpy(np.int64), frames[["X_Robot", "Y_Robot"]].to_numpy(np.float64)
        dropped = 0
        if kind == "stationary_robot":
            assert np.ptp(xy, axis=0).max() < 1e-6, "stationary robot moves"
            k = np.arange(0, last_step + 1)
            pos, br = np.repeat(xy[:1], len(k), 0), np.zeros(len(k), bool)
        else:
            t, xy, dropped = clean_robot(t, xy)
            ks, ps, bs = [], [], []
            for seg in segments(t):
                if len(seg) >= 2:
                    k_, p_, b_ = to_grid(t[seg], xy[seg], t0)
                    ks.append(k_), ps.append(p_), bs.append(b_)
            k, pos, br = np.concatenate(ks), np.concatenate(ps), np.concatenate(bs)
        robot = pd.DataFrame({"track_id": np.full(len(k), ROBOT_ID, np.int32), "step": k.astype(np.int32),
                              "x": pos[:, 0], "y": pos[:, 1], "interpolated": br, "is_robot": True})
        write(robot, out / "robot" / f"{name}.robot.parquet", {"recording": name, "robot_type": report["robot_type"],
                                                              "motion": "stationary" if kind == "stationary_robot" else "moving"})
        rv = np.diff(pos, axis=0)[np.diff(k) == 1]
        rspeed = np.linalg.norm(rv, axis=1) / 0.4
        report.update(robot_steps=int(len(k)), robot_first_step=int(k[0]), robot_last_step=int(k[-1]),
                      robot_missing_steps_in_span=int(k[-1] - k[0] + 1 - len(k)), robot_bridged_steps=int(br.sum()),
                      robot_outlier_samples_dropped=dropped,
                      robot_position=[round(float(v), 3) for v in pos[0]] if kind == "stationary_robot" else None,
                      robot_speed_q10_50_90_99=[round(float(q), 2) for q in np.quantile(rspeed, [.1, .5, .9, .99])])
    return report


def splits(reports: list[dict]) -> dict:
    out = {"strategy": "by recording (moving-robot recording: contiguous time chunks)", "recordings": {}, "chunks": {}}
    for r in reports:
        name = r["recording"]
        if r["kind"] == "stationary_robot":
            out["recordings"][name] = STATIONARY_ROLES[name]
        elif r["kind"] == "no_robot":
            out["recordings"][name] = "test" if name in NOROBOT_TEST else "val" if name in NOROBOT_VAL else "train"
        else:
            out["recordings"][name] = "chunked"
            a, b = r["robot_first_step"], r["robot_last_step"] + 1
            edges = np.linspace(a, b, len(CHUNK_ROLES) + 1).round().astype(int)
            out["chunks"][name] = [{"start_step": int(s), "end_step": int(e), "role": role}
                                   for s, e, role in zip(edges[:-1], edges[1:], CHUNK_ROLES)]
    return out


def main() -> None:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    if (out / "converted").exists():
        raise SystemExit(f"{out} exists; remove it first (never overwrite silently)")
    reports = []
    for kind in ("no_robot", "stationary_robot", "dynamic_robot"):
        for folder in sorted((raw / "data" / kind).iterdir()):
            if (folder / CSV).exists():
                reports.append(convert_recording(kind, folder, out))
                print(json.dumps(reports[-1]), flush=True)
    names = {r["recording"] for r in reports}
    assert set(STATIONARY_ROLES) <= names and set(NOROBOT_TEST + NOROBOT_VAL) <= names, "split names do not match"
    (out / "splits.json").write_text(json.dumps(splits(reports), indent=1))
    (out / "conversion_report.json").write_text(json.dumps(reports, indent=1))
    (out / "source.json").write_text(json.dumps({
        "dataset": "PeRoI (Agrawal et al., ICRA 2026), Zenodo 'Dataset Sample of the PeRoI Dataset', CC BY 4.0",
        "archive": "dataset-PeRoI.zip", "converter": "src/datasets_preprocessing/peroi/convert.py (branch peroi)",
        "step_s": STEP_MS / 1000, "max_bridge_s": MAX_BRIDGE_S, "split_gap_s": SPLIT_GAP_S,
        "robot_track_id": ROBOT_ID, "robot_outlier_m": ROBOT_OUTLIER_M, "robot_smooth_ms": ROBOT_SMOOTH_MS}, indent=1))


if __name__ == "__main__":
    main()
