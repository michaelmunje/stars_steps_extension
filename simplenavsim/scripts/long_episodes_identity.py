"""Robot-free crowd runs are unchanged by the robot-aware entry.

Compares re-simulated runs with the committed benchmark runs (runs/long_episodes/out), and, for STREAM, the
entry rule off vs. on and a plain repeat on the same GPU (run-to-run GPU nondeterminism)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "runs/long_episodes"


def cmp(a_path, b_path, label):
    if not (a_path.exists() and b_path.exists()):
        return
    a, b = np.load(a_path), np.load(b_path)
    same = np.array_equal(a["active"], b["active"]) and np.array_equal(a["pos"], b["pos"])
    both = a["active"] & b["active"]
    d = np.linalg.norm(a["pos"] - b["pos"], axis=-1)[both]
    print(f"{label}: identical={same} max|dpos|={d.max():.3g} m median={np.median(d):.3g} m "
          f"presence agree={float((a['active'] == b['active']).mean()):.5f}")


for f in sorted((R / "out_check").glob("recorded__*__s0.npz")):
    cmp(f, R / "out" / f.name, f"benchmark vs re-run (entry rule on)   {f.stem}")
for name in ("recorded__stream_s1__s0.npz",):
    cmp(R / "out_check_off" / name, R / "out_check" / name, f"entry rule off vs on (same node)      {name[:-4]}")
    cmp(R / "out_check_rep" / name, R / "out_check" / name, f"repeat vs run, rule on (same node)    {name[:-4]}")
    cmp(R / "out_check_off" / name, R / "out_check_rep" / name, f"entry rule off vs repeat (same node)  {name[:-4]}")
