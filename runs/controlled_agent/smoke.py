import sys, time; sys.path.insert(0,'simplenavsim/scripts')
import numpy as np, controlled_agent as C, paper_bench as P
set_name = sys.argv[1]; methods = sys.argv[2].split(","); dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
wins = P.window_set(set_name); sel = C.selection(set_name, wins)
g = C.groups(wins)
sub = [w for grp in g[:int(sys.argv[4]) if len(sys.argv) > 4 else 2] for w in grp]
GC = P.REPO / f"results/goal_conditioned_2026-12-03/{set_name}/trajectories"
for m in methods:
    run = C.Runner(m, set_name, dev)
    out = {}
    for cond in ("free", "seen_most", "blind_most", "stop", "veer", "fast"):
        t = time.time(); out[cond] = C.simulate(run, sub, sel, cond, 0); print(m, cond, f"{time.time()-t:.1f}s", flush=True)
    ref = np.load(GC / f"{m}_r0.npz") if (GC / f"{m}_r0.npz").exists() else None
    if ref is not None:
        print(m, "free vs bench max diff", max(np.nanmax(np.abs(out["free"][w.scene_id] - ref[w.scene_id])) for w in sub))
    for w in sub:
        i = int(sel[w.scene_id].most)
        if i < 0: continue
        sc = w.scored(20); sc[i] = False
        if not sc.any(): continue
        rp, _ = C.script(w, i, "replay")
        d = lambda a, b: float(np.abs(out[a][w.scene_id][sc] - out[b][w.scene_id][sc]).max())
        print(w.scene_id, "ctrl==rec", np.allclose(out["seen_most"][w.scene_id][i], rp[:w.steps], atol=1e-4),
              "others seen-free", round(d("seen_most","free"),3), "seen-blind", round(d("seen_most","blind_most"),3),
              "stop-seen", round(d("stop","seen_most"),3), "veer-seen", round(d("veer","seen_most"),3))
        break
# determinism check: free twice
if dev != "cpu" or True:
    a = C.simulate(run, sub, sel, "free", 0); b = C.simulate(run, sub, sel, "free", 0)
    print(m, "free twice max diff", max(np.abs(a[k] - b[k]).max() for k in a))
