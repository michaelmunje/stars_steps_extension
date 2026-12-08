"""Closed-loop STEPS benchmark of the data-derived obstacle-map models (results/obstacle_maps_2026-12-07).

Thin wrapper around ``floorplan_bench`` (same 600 held-out STEPS windows, 5 rollouts, wall violations against the
real plan, the same 100-case obstacle probe) with output in this study's results directory and two more arms:

* ``om_static_s<k>``: experiments/stars_ma/runs/om_rft_static_s<k>, map = the data-derived static map from all
  STEPS train recordings (bank experiments/obstmaps/static/bank.pt, index ``steps``);
* ``om_staticfree_s<k>``: the om_rft_static_s<k> checkpoints with a test-time-only map
  (experiments/obstmaps/static_free/bank.pt): the static map with every obstacle cell outside the convex hull of
  the walked cells set free (unobserved = walkable; drops the camera-view-edge obstacles, and doorways out of view
  are no longer closed);
* ``om_local_s<k>``: om_rft_local_s<k>, map = static map + cells blocked earlier on the test recording's day
  (experiments/obstmaps/local/bank.pt, index ``test|<recording>``).

``fp_nomap`` / ``fp_map`` trajectories are reused from results/floorplan_2026-12-04 (symlinked; ``link`` stage).

    python simplenavsim/scripts/obstmap_bench.py link
    python simplenavsim/scripts/obstmap_bench.py sim --methods om_static_s1
    python simplenavsim/scripts/obstmap_bench.py probe-sim --methods om_static_s1
    python simplenavsim/scripts/obstmap_bench.py metrics
    python simplenavsim/scripts/obstmap_bench.py probe-metrics
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("FP_OUT", str(REPO / "results/obstacle_maps_2026-12-07"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import floorplan_bench as FB  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

FP_RESULTS = REPO / "results/floorplan_2026-12-04"
FP_RESULTS_SRC = Path("/scratch/09865/mmunje/stars-final/results/floorplan_2026-12-04")
BANKS = REPO / "experiments/obstmaps"
FB.ARMS = ("fp_nomap", "fp_map", "om_static", "om_local", "om_staticfree")
FB.PAIRS = (("om_static", "fp_nomap"), ("om_static", "fp_map"), ("om_local", "om_static"), ("om_local", "fp_nomap"),
            ("fp_map", "fp_nomap"), ("om_staticfree", "om_static"), ("om_staticfree", "fp_map"),
            ("om_staticfree", "fp_nomap"))
_parse_fp, _make_fp = FB.parse, FB.make_fn


def make_fn(method: str, device: str):
    m = re.fullmatch(r"om_(static|local|staticfree)_s(\d)", method)
    if not m:
        return _make_fp(method, device)
    kind, k = m.group(1), int(m.group(2))
    ckpt = "static" if kind == "staticfree" else kind   # staticfree: the static checkpoints, test-time map only
    from simplenavsim.realism import sim as S
    from baselines.walkmap import MapBank
    fn = S.Stars(FB.RUNS / f"om_rft_{ckpt}_s{k}" / "checkpoints/best.pt", device=device).with_oversample(1)
    payload = torch.load(BANKS / {"staticfree": "static_free"}.get(kind, kind) / "bank.pt", map_location="cpu", weights_only=False)
    fn.model.map_bank = MapBank.from_state(payload["bank"], device)
    index = payload["index"]
    if kind in ("static", "staticfree"):
        fn.map_of = lambda w: index["steps"]
    else:
        fn.map_of = lambda w: index[f"test|{w.recording}"]
    return fn


FB.make_fn = make_fn


def model_of(method: str):
    m = re.fullmatch(r"((?:fp|om)_[a-z_]+)_s(\d)", method)
    return (m.group(1), int(m.group(2))) if m else (method, None)


FB.model_of = model_of
_pb_metrics = FB.PB.cmd_metrics


def _metrics_with_reuse(ns):
    """Methods already scored in the floor-plan study (same windows, same trajectories) are copied, not re-scored."""
    own = FB.OUT / "steps/metrics"
    src = own if (own / "kinematics.npz").exists() else (FP_RESULTS_SRC if FP_RESULTS_SRC.exists() else FP_RESULTS) / "steps/metrics"
    if (src / "kinematics.npz").exists():
        ns.reuse = src
    return _pb_metrics(ns)


FB.PB.cmd_metrics = _metrics_with_reuse


def probe_sim(args) -> None:
    """floorplan_bench.cmd_probe_sim with per-case map ids from ``fn.map_of`` (the case's recording)."""
    import pandas as pd
    import walkability_probe as WP
    pdir = FB.OUT / "probe"
    cases = pd.read_csv(pdir / "cases.csv")
    wins = WP.case_windows(cases)
    tdir = pdir / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        fn = None
        for seed in range(FB.PROBE_ROLLOUTS):
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            fn = fn or make_fn(method, args.device)
            res = {}
            for lo in range(0, len(cases), 32):
                part = cases.iloc[lo:lo + 32]
                x = WP.case_inputs(part, wins)
                if getattr(fn, "map_of", None) is None:
                    x.pop("map_id", None)
                else:
                    x["map_id"] = np.array([fn.map_of(wins[s]) for s in part["scene_id"]])
                traj, _ = FB.run_batch(fn, x, FB.PROBE_STEPS, seed)
                for b, (_, c) in enumerate(part.iterrows()):
                    n = len(wins[c["scene_id"]].agent_ids)
                    res[c["case"]] = np.asarray(traj[b, :n], np.float32)
            np.savez_compressed(path, **res)
            print(f"{method} r{seed}: done", flush=True)


def link() -> None:
    """Symlink the floor-plan study's fp_nomap / fp_map / ground-truth trajectories and the probe cases."""
    import shutil
    src = FP_RESULTS_SRC if FP_RESULTS_SRC.exists() else FP_RESULTS
    for sub in ("steps/trajectories", "probe/trajectories"):
        (FB.OUT / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((src / sub).glob("*.npz")):
            if re.fullmatch(r"(fp_(nomap|map)_s\d|ground_truth)_r\d", p.stem):
                dst = FB.OUT / sub / p.name
                if not dst.exists():
                    dst.symlink_to(p)
    for f in ("cases.csv", "selection.json"):
        shutil.copy(src / "probe" / f, FB.OUT / "probe" / f)


if __name__ == "__main__":
    if sys.argv[1:2] == ["link"]:
        link()
    elif sys.argv[1:2] == ["probe-sim"]:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("stage")
        ap.add_argument("--methods", default="")
        ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        probe_sim(ap.parse_args())
    else:
        FB.main()
