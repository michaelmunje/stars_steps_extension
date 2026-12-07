"""Robot-free crowd runs are unchanged by the robot-aware entry: compare re-simulated runs (runs/long_episodes/
out_check, current code) with the committed benchmark runs (runs/long_episodes/out)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
new, old = ROOT / "runs/long_episodes/out_check", ROOT / "runs/long_episodes/out"
for f in sorted(new.glob("recorded__*__s0.npz")):
    a, b = np.load(f), np.load(old / f.name)
    same = np.array_equal(a["active"], b["active"]) and np.array_equal(a["pos"], b["pos"])
    diff = float(np.abs(a["pos"] - b["pos"]).max())
    print(f"{f.stem}: identical={same} max|dpos|={diff:.3g} m")
