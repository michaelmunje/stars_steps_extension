"""Code checks of the walkability study (GPU): (1) the modified simulator reproduces a saved STREAM † rollout,
(2) zero-initialised map inputs leave STREAM † unchanged, (3) ray features sanity."""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
import paper_bench as PB  # noqa: E402
from baselines import walkmap as W  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
wins = PB.window_set("ethucy")
# (1) reproduction of a saved row
fn = PB.make_sim("stream_goal_nofilter_s1", "ethucy", dev)
new = PB.simulate(fn, wins, 0)
old = np.load(REPO / "results/goal_conditioned_2026-12-03/ethucy/trajectories/stream_goal_nofilter_s1_r0.npz")
def compare(a, b, tag):
    first = max(float(np.max(np.abs(a[k][:, 0] - b[k][:, 0]))) for k in b)
    mean = float(np.mean(np.concatenate([np.linalg.norm(a[k] - b[k], axis=-1).ravel() for k in b])))
    big = max(float(np.max(np.abs(a[k] - b[k]))) for k in b)
    # ADE at 8 s over scored agents (the metric), both runs
    ade = []
    for r in (a, b):
        num = den = 0.0
        for w in wins:
            if w.scene_id not in r or not w.scored(20).any():
                continue
            sc = w.scored(20)
            num += np.linalg.norm(r[w.scene_id][sc, :20] - w.future[sc, :20], axis=-1).mean(1).sum(); den += sc.sum()
        ade.append(num / den)
    print(f"{tag}: first step max |diff| {first:.2e} m; mean position diff {mean:.4f} m; max {big:.3f} m; "
          f"ADE 8 s {ade[0]:.5f} vs {ade[1]:.5f}")


compare(new, {k: old[k] for k in old.files}, "(1) stream_goal_nofilter_s1 r0 re-simulated vs saved")
new2 = PB.simulate(fn, wins, 0)
compare(new2, new, "(1b) two re-simulations in this process (GPU run-to-run noise)")
# (2) zero-init map inputs
payload = torch.load(PB.RUNS / "ep_rft_tsg_s1/checkpoints/best.pt", map_location="cpu", weights_only=False)
rec = dict(payload["decoder_recipe"])
old_context = payload["state_dict"]["decoder.input.weight"].shape[1] - int(rec["latent_dim"])
tmp = Path("/tmp/wm_check.pt")
torch.save({**payload, "decoder_recipe": {**rec, "map": True},
            "state_dict": W.expand_state_for_map(payload["state_dict"], old_context)}, tmp)
model = S.Stars(tmp, device=dev).with_oversample(1)
bank = torch.load(PB.WALK_BANK, map_location="cpu", weights_only=False)
model.model.map_bank = W.MapBank.from_state(bank["bank"], dev)
model.map_of = lambda w: bank["index"][w.scene_id]
sub = wins[:96]
a = PB.simulate(fn, sub, 0)
b = PB.simulate(model, sub, 0)
compare(b, a, "(2) zero-initialised map model vs STREAM † (96 windows)")
# (3) rays: an agent at a hull-interior obstacle cell has flag 1; rays shrink near obstacles
grids = __import__("walkability").load_grids(REPO / "experiments/walkability/eval_bank_grids.npz")
g = grids[bank["index"]["preview:zara1"]]
iy, ix = np.nonzero(g.obstacle)
p = np.array([[g.x0 + (ix[0] + 0.37) * g.res, g.y0 + (iy[0] + 0.61) * g.res]])   # off the cell centre (no edge ties)
mb = W.MapBank([g])
f = W.ray_features(mb, torch.tensor(p), torch.zeros(1), torch.tensor([[0.0, 0, 0, 0]]))
print("(3) at an obstacle cell: flag", float(f[0, -1]), "min ray", float(f[0, :-1].min() * W.RAY_MAX))
# rotation/translation invariance of the frame transform: same world point expressed in a rotated/shifted frame
rot, c = 0.7, torch.tensor([1.5, -2.0], dtype=torch.float64)
pw = torch.tensor(p, dtype=torch.float64)
local = torch.stack([np.cos(rot) * (pw[:, 0] - c[0]) - np.sin(rot) * (pw[:, 1] - c[1]),
                     np.sin(rot) * (pw[:, 0] - c[0]) + np.cos(rot) * (pw[:, 1] - c[1])], -1)   # theta_rotation convention
f2 = W.ray_features(mb, local, torch.tensor([rot]), torch.tensor([[0.0, float(c[0]), float(c[1]), rot]]))
print("(3) frame transform: max |rays(world) - rays(rotated frame)| =", float((f - f2).abs().max()))
