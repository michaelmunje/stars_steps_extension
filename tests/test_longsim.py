"""Long atrium episodes (simplenavsim.longsim): walls, spawning, lifecycle, floor-plan STREAM wiring, statistics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from simplenavsim.core.geometry import block_wall_crossings
from simplenavsim.core.rollout import rollout
from simplenavsim.core.scenarios import PED_RADIUS, Scenario, collate, make_scenario
from simplenavsim.environments.lightweight.env import LightweightEnv
from simplenavsim.longsim import atrium as A
from simplenavsim.longsim import crowds as C
from simplenavsim.longsim import stats as S

ROOT = Path(__file__).resolve().parents[1]
HAS_PLAN = A.GEOMETRY.exists() and A.OCCUPANCY.exists()
HAS_STEPS = (A.STEPS_DIR / "converted").exists()
MAP_CKPT = ROOT / C.RUNS.format(run="fp_rft_map_s1")


def toy_scene(refs, valids, duration=12.0, dt=0.1, segments=None):
    ref, valid = np.stack(refs).astype(np.float32), np.stack(valids)
    return Scenario("toy", "atrium", 0, dt, duration, np.array([-50, -50, 0], np.float32), np.array([-40, -50], np.float32),
                    ref, valid, np.full(len(ref), PED_RADIUS, np.float32), np.ones(len(ref), np.float32),
                    np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32) if segments is None else segments,
                    {"pedestrian_walls": True})


def line(a, b, t0, t1, steps, dt=0.1):
    t = np.arange(steps) * dt
    s = np.clip((t - t0) / (t1 - t0), 0, 1)
    xy = np.asarray(a) + s[:, None] * (np.asarray(b) - np.asarray(a))
    return xy, (t >= t0) & (t <= t1)


# ----------------------------------------------------------------------------- geometry

@pytest.mark.skipif(not HAS_PLAN, reason="floor-plan geometry not available")
def test_wall_segments_block_the_elevator_core():
    seg = A.wall_segments()
    assert 200 < len(seg) < 3000
    # a straight walk from the atrium (8, 1.5) south into the elevator core (8, -3) crosses a wall
    old = torch.tensor([[[8.0, 1.5]]])
    new = torch.tensor([[[8.0, -3.0]]])
    t = torch.as_tensor(seg)[None]
    out = block_wall_crossings(old, new, t, torch.ones(1, len(seg), dtype=torch.bool))
    assert out[0, 0, 1] > -0.5
    # the open atrium has no walls: (3, 8) -> (11, 8) is free
    free = block_wall_crossings(torch.tensor([[[3.0, 8.0]]]), torch.tensor([[[11.0, 8.0]]]), t,
                                torch.ones(1, len(seg), dtype=torch.bool))
    assert torch.allclose(free, torch.tensor([[[11.0, 8.0]]]))


def test_rdp_and_chains():
    pts = np.array([[0, 0], [1, 0.001], [2, 0], [2, 1]], float)
    assert len(A._rdp(pts, 0.01)) == 3
    seg = np.array([[0, 0, 1, 0], [1, 0, 2, 0], [2, 0, 2, 1]], float)
    chains = A._chains(seg)
    assert len(chains) == 1 and len(chains[0]) == 4


# ----------------------------------------------------------------------------- scenes

@pytest.mark.skipif(not (HAS_PLAN and HAS_STEPS), reason="STEPS / floor plan not available")
def test_recorded_atrium_scene_and_map_id():
    rec, t0 = A.recording_windows("test", 60.0)[0]
    sc = A.atrium_scenario(np.random.default_rng(0), name="a", seed=0, duration=60.0, mode="recorded",
                           recording=rec, t0=t0)
    refs, valids = A.recorded_pedestrians(rec, "test", t0, 60.0, 0.1)
    assert sc.ped_ref.shape == (len(refs), 601, 2) and sc.meta["map_id"] == 0
    clear, grid = A.clearance_map("model")
    assert (A.lookup(grid, clear, np.stack([sc.robot_start[:2], sc.robot_goal])) >= 0.8).all()
    batch = collate([sc, make_scenario("crossing", 0)])
    assert batch.map_id.tolist() == [0, -1]


@pytest.mark.skipif(not (HAS_PLAN and HAS_STEPS), reason="STEPS / floor plan not available")
def test_synthetic_spawning_rate():
    bank = A.track_bank("train")
    counts = []
    for s in range(4):
        refs, valids, rate = A.synthetic_pedestrians(np.random.default_rng(s), 120.0, 0.1, rate=0.2, burn_in=0.0,
                                                     bank=bank)
        first = np.array([np.argmax(v) for v in valids])
        counts.append(((first > 0) | ~np.array([v[0] for v in valids])).sum())
        assert all(v.sum() >= A.MIN_STEPS for v in valids)
    assert 0.5 * 0.2 * 120 < np.mean(counts) < 1.5 * 0.2 * 120


# ----------------------------------------------------------------------------- lifecycle

@pytest.mark.parametrize("name", ["sfm", "orca"])
def test_warmup_and_exits(name):
    steps = 121
    walk, wv = line([0, 0], [6, 0], 0.0, 6.0, steps)
    stand = np.repeat(np.array([[0.0, 5.0]]), steps, 0) + np.random.default_rng(0).normal(0, 0.01, (steps, 2))
    sv = np.arange(steps) * 0.1 <= 4.0
    batch = collate([toy_scene([walk, stand], [wv, sv])])
    model = C.make_crowd(name)
    run = rollout(LightweightEnv(model), batch, None, None, robot_present=False)
    pos, act = run.ped_pos[0], run.ped_active[0]
    # warm-up: the first 3.2 s are the reference
    assert torch.allclose(pos[0, :30], batch.ped_ref[0, 0, :30], atol=1e-5)
    # the standing pedestrian leaves when its reference ends (stationary overrun 0)
    assert act[1, 40] and not act[1, 42:].any()
    # the walker arrives and leaves
    assert act[0, 10] and not act[0, -1]


def test_walker_times_out_when_blocked():
    steps = 301
    walk, wv = line([0, 0], [6, 0], 0.0, 6.0, steps)
    wall = np.array([[4.0, -3.0, 4.0, 3.0]], np.float32)
    batch = collate([toy_scene([walk], [wv], duration=30.0, segments=wall)])
    run = rollout(LightweightEnv(C.make_crowd("sfm")), batch, None, None, robot_present=False)
    act = run.ped_active[0, 0]
    last = int(torch.nonzero(act).max())
    assert abs(last * 0.1 - (6.0 + C.MAX_OVERRUN)) < 0.3


def test_orca_nearest_segments_match_full_set():
    from simplenavsim.pedestrians.orca import OrcaModel, OrcaParams
    steps = 61
    a, av = line([0, 0.4], [6, 0.4], 0.0, 6.0, steps)
    walls = np.array([[1, 0, 5, 0], [1, 1, 5, 1], [8, -1, 8, 1]], np.float32)
    batch = collate([toy_scene([a], [av], duration=6.0, segments=walls)])
    many = C.LongOrca(OrcaParams(mode="goal"))
    many.near_segments = 2               # 2 nearest of 3 (the far wall is out of range anyway)
    full = C.LongOrca(OrcaParams(mode="goal"))
    r1 = rollout(LightweightEnv(many), batch, None, None, robot_present=False)
    r2 = rollout(LightweightEnv(full), batch, None, None, robot_present=False)
    assert torch.allclose(r1.ped_pos, r2.ped_pos, atol=1e-5)
    assert isinstance(full, OrcaModel)


# ----------------------------------------------------------------------------- floor-plan STREAM

@pytest.mark.skipif(not (HAS_PLAN and MAP_CKPT.exists()), reason="fp_rft_map_s1 checkpoint not available")
def test_map_stream_reads_the_plan():
    model = C.make_crowd("stream_map_s1", "cpu", slots=64)
    assert model.map_input and model.model.map_bank is not None
    steps = 81
    # walking south toward the elevator core
    walk, wv = line([8.0, 4.0], [8.0, -2.0], 0.0, 6.0, steps)
    other, ov = line([3.0, 9.0], [10.0, 9.0], 0.0, 7.0, steps)
    sc = toy_scene([walk, other], [wv, ov], duration=8.0)
    with_map = collate([sc])
    with_map.map_id = torch.tensor([0])
    no_map = collate([sc])
    out = []
    for batch in (with_map, no_map):
        run = rollout(LightweightEnv(C.make_crowd("stream_map_s1", "cpu", slots=64)), batch, None, None,
                      robot_present=False)
        out.append(run.ped_pos[0])
    assert not torch.allclose(out[0][:, 40:], out[1][:, 40:])
    # the patch seen at (8, 1.5) heading south has wall cells ahead
    from baselines.walkmap import map_patches
    patch = map_patches(model.model.map_bank, torch.tensor([[8.0, 1.5]]), torch.tensor([-np.pi / 2]),
                        torch.tensor([[0.0, 0, 0, 0]], dtype=torch.float64))
    assert patch[0, 0, 16:, :].sum() > 0 and patch[0, 0, :16, :].sum() < patch[0, 0, 16:, :].sum()


# ----------------------------------------------------------------------------- statistics

def test_stationary_bouts_and_presence():
    T = 50
    pos = np.zeros((2, T, 2))
    pos[0, :, 0] = np.arange(T) * 0.5                 # walker, 1.25 m/s
    pos[1, :25, 0] = 0.0                              # stands 10 s, then walks
    pos[1, 25:, 0] = np.arange(T - 25) * 0.5
    active = np.ones((2, T), bool)
    st = S.stationary_mask(pos, active)
    assert not st[0].any() and st[1, 3:20].all() and not st[1, 30:].any()
    b = S.bouts(st)
    assert len(b) == 1 and 8.0 <= b[0] <= 10.0
    v = np.array([[False, True, False, False, True, False]])
    assert S.fill_presence(v).tolist() == [[False, True, True, True, True, False]]


def test_episode_stats_against_itself():
    rng = np.random.default_rng(0)
    T, P = 200, 6
    pos = np.cumsum(rng.normal(0, 0.3, (P, T, 2)), 1)
    active = np.ones((P, T), bool)
    active[0, :50] = False
    goal, start = pos[:, -1], pos[:, 0]
    st = S.episode_stats(pos, active, goal, start, real_pos=pos, real_active=active)
    m = st["minutes"][0]
    assert S.w1(m["speed"], m["speed"]) == 0 and S.js_distance(m["occupancy"], m["occupancy"]) == 0
    assert abs(m["density"] - active[:, :150].sum() / 150) < 1e-9
    assert len(st["minutes"]) == int(np.ceil(T * S.DT / S.BIN))
    assert S.js_distance(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(1.0)
