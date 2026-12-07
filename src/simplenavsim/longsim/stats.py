"""Long-horizon crowd statistics for atrium episodes (simulated or recorded), at the STEPS rate (0.4 s).

Per-agent ADE is meaningless over minutes, so a simulated episode is compared with its recording through
distributions and rates, per minute (``BIN`` s bins from t = 0):

* ``density``: mean number of pedestrians present; ``density_cov`` only those inside the camera coverage.
* ``speed`` samples: |p(t) - p(t - 0.4 s)| / 0.4 s for pedestrians present at both times (W1 to the recording).
* ``nn`` samples: distance to the nearest other pedestrian, capped at ``NN_CAP`` (W1 to the recording).
* ``overlap_050`` / ``overlap_030``: pairs closer than 0.5 m (two 0.25 m discs touch) / 0.3 m, per agent-step.
* ``wall``: share of agent-steps inside a plan wall cell (``floorplan.steps_grid('wall')``); ``offfloor``: inside a
  wall or a non-floor area (``steps_grid('model')``: rooms behind doors, shafts, exterior).
* ``stationary``: share of agent-steps whose centred 2.4 s displacement is below 0.15 m/s x 2.4 s.
* ``standing_group``: share of agent-steps stationary within ``GROUP_R`` of another stationary pedestrian.
* ``stalled``: share of agent-steps of a *walker* (goal >= 0.3 m from its start) that is past its warm-up, >= 1 m
  from its goal, and has moved < 0.2 m in the last 4 s. Recorded people do this too (they pause).
* ``occupancy``: 1 m histogram of positions (for the Jensen-Shannon distance to the recording, i.e. drift).

Per episode (whole horizon): stationary bouts (``dwell`` samples, s), stalled bouts of walkers (``stall``, s, incl.
the 4 s look-back) and ``frozen`` walkers (a stalled bout >= 30 s), exits (by arrival / time-out), and for
recorded-mode pairs the fate of recorded standing pedestrians (``standing_kept``, ``standing_drift``).
"""
from __future__ import annotations

import numpy as np

DT = 0.4
BIN = 60.0
NN_CAP = 10.0
STAT_HALF = 3            # 2 x 3 steps = 2.4 s centred window
STAT_SPEED = 0.15
GROUP_R = 1.5
STALL_STEPS, STALL_MOVE = 10, 0.2
HIST = (-4.0, 16.0, -5.0, 17.0)
WARM_STEPS = 8           # 3.2 s
FROZEN = 30.0            # s: a walker stalled this long counts as frozen


def fill_presence(valid: np.ndarray) -> np.ndarray:
    """Present from the first to the last valid step (gaps inside a track count as present)."""
    T = valid.shape[1]
    idx = np.arange(T)
    first = np.where(valid.any(1), np.argmax(valid, 1), T)
    last = np.where(valid.any(1), T - 1 - np.argmax(valid[:, ::-1], 1), -1)
    return (idx[None] >= first[:, None]) & (idx[None] <= last[:, None])


def _span(active):
    T = active.shape[1]
    first = np.where(active.any(1), np.argmax(active, 1), T)
    last = np.where(active.any(1), T - 1 - np.argmax(active[:, ::-1], 1), -1)
    return first, last


def stationary_mask(pos, active):
    """[P, T] stationary flags (False where the centred window is not fully present)."""
    P, T = active.shape
    h = STAT_HALF
    out = np.zeros((P, T), bool)
    if T > 2 * h:
        d = np.linalg.norm(pos[:, 2 * h:] - pos[:, :-2 * h], axis=-1) / (2 * h * DT)
        ok = active[:, 2 * h:] & active[:, :-2 * h]
        out[:, h:T - h] = ok & (d < STAT_SPEED)
    return out


def bouts(mask: np.ndarray) -> np.ndarray:
    """Lengths (s) of runs of True per row."""
    out = []
    for row in mask:
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        out.append((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * DT)
    return np.concatenate(out) if out else np.zeros(0)


def episode_stats(pos: np.ndarray, active: np.ndarray, goal: np.ndarray, start: np.ndarray, *,
                  grids=None, real_pos=None, real_active=None) -> dict:
    """Statistics of one episode. ``pos [P, T, 2]``, ``active [P, T]`` at 0.4 s; ``goal`` / ``start [P, 2]`` (the
    reference's end / start). ``grids``: (wall grid, model grid) from ``atrium.obstacle_grid``. With
    ``real_pos`` / ``real_active`` (the same pedestrians as recorded), paired standing-pedestrian statistics."""
    from simplenavsim.longsim.atrium import COVERAGE, lookup
    P, T = active.shape
    pos = np.where(active[..., None], pos, np.nan)
    first, last = _span(active)
    walker = np.linalg.norm(goal - start, axis=-1) >= 0.3
    stat = stationary_mask(pos, active)
    # stalled walkers
    stalled = np.zeros((P, T), bool)
    if T > STALL_STEPS:
        moved = np.linalg.norm(pos[:, STALL_STEPS:] - pos[:, :-STALL_STEPS], axis=-1)
        ok = active[:, STALL_STEPS:] & active[:, :-STALL_STEPS]
        far = np.linalg.norm(pos[:, STALL_STEPS:] - goal[:, None], axis=-1) >= 1.0
        age = np.arange(STALL_STEPS, T)[None] - first[:, None]
        stalled[:, STALL_STEPS:] = ok & (moved < STALL_MOVE) & far & walker[:, None] & (age >= WARM_STEPS)
    in_wall = np.zeros((P, T), bool)
    off = np.zeros((P, T), bool)
    if grids is not None:
        wall_g, model_g = grids
        safe = np.nan_to_num(pos, nan=-1e3)
        in_wall = lookup(wall_g, wall_g.obstacle, safe, False) & active
        off = lookup(model_g, model_g.obstacle, safe, False) & active
    x0, x1, y0, y1 = COVERAGE
    cov = active & (pos[..., 0] >= x0) & (pos[..., 0] <= x1) & (pos[..., 1] >= y0) & (pos[..., 1] <= y1)
    nbins = int(np.ceil(T * DT / BIN - 1e-9))
    minutes = []
    for m in range(nbins):
        lo, hi = int(round(m * BIN / DT)), min(T, int(round((m + 1) * BIN / DT)))
        sl = slice(lo, hi)
        a = active[:, sl]
        p = pos[:, sl]
        n_agent = a.sum()
        # speeds
        lo1 = max(lo, 1)
        sp_ok = active[:, lo1:hi] & active[:, lo1 - 1:hi - 1]
        speed = (np.linalg.norm(pos[:, lo1:hi] - pos[:, lo1 - 1:hi - 1], axis=-1) / DT)[sp_ok]
        # pairwise
        nn, o50, o30, grp = [], 0, 0, 0
        st = stat[:, sl]
        for t in range(hi - lo):
            idx = np.flatnonzero(a[:, t])
            if len(idx) < 2:
                continue
            q = p[idx, t]
            d = np.linalg.norm(q[:, None] - q[None], axis=-1)
            np.fill_diagonal(d, np.inf)
            nn.append(np.minimum(d.min(1), NN_CAP))
            iu = np.triu_indices(len(idx), 1)
            o50 += int((d[iu] < 0.5).sum())
            o30 += int((d[iu] < 0.3).sum())
            s = st[idx, t]
            if s.sum() >= 2:
                ds = d[np.ix_(s, s)]
                grp += int((ds.min(1) < GROUP_R).sum())
        occ = np.histogram2d(p[..., 0][a], p[..., 1][a], bins=(int(HIST[1] - HIST[0]), int(HIST[3] - HIST[2])),
                             range=((HIST[0], HIST[1]), (HIST[2], HIST[3])))[0]
        steps = hi - lo
        denom = max(int(n_agent), 1)
        minutes.append({
            "minute": m, "steps": steps, "agent_steps": int(n_agent),
            "density": n_agent / steps, "density_cov": cov[:, sl].sum() / steps,
            "speed": speed.astype(np.float32), "nn": (np.concatenate(nn) if nn else np.zeros(0)).astype(np.float32),
            "overlap_050": o50 / denom, "overlap_030": o30 / denom,
            "wall": in_wall[:, sl].sum() / denom, "offfloor": off[:, sl].sum() / denom,
            "stationary": st.sum() / max(1, (a & _window_ok(active)[:, sl]).sum()),
            "standing_group": grp / denom,
            "stalled": stalled[:, sl].sum() / max(1, (a & walker[:, None]).sum()),
            "occupancy": occ.astype(np.float32),
        })
    # frozen walkers: a stalled bout of >= FROZEN s (the stall rule counts the 4 s look-back, so add it)
    stall_b = [bouts(stalled[i:i + 1]) + STALL_STEPS * DT for i in range(P)]
    frozen = np.array([len(b) > 0 and b.max() >= FROZEN for b in stall_b], bool)
    sb = np.concatenate(stall_b) if stall_b else np.zeros(0)
    out = {"minutes": minutes, "dwell": bouts(stat).astype(np.float32), "stall": sb.astype(np.float32),
           "agents": int(active.any(1).sum()), "walkers": int((walker & active.any(1)).sum()),
           "frozen": int((frozen & walker).sum())}
    if real_pos is not None:
        out.update(paired_stats(pos, active, stat, real_pos, real_active, goal, start))
    return out


def _window_ok(active):
    P, T = active.shape
    h = STAT_HALF
    ok = np.zeros((P, T), bool)
    if T > 2 * h:
        ok[:, h:T - h] = active[:, 2 * h:] & active[:, :-2 * h]
    return ok


def paired_stats(pos, active, stat, real_pos, real_active, goal, start) -> dict:
    """Recorded mode: the same pedestrians in simulation and in the recording.

    * exits: for walkers whose recorded track ends > 10.4 s before the horizon, the share that left by arrival
      (sim exit <= recorded end + 2 s) vs. time-out (left >= 9.6 s after the recorded end), and lifetime ratio.
    * standing pedestrians: recorded >= 20 s present and >= 80 % stationary. ``standing_kept``: share of their
      post-warm-up recorded standing steps on which the simulated person is stationary and within 1 m of the
      recorded position; ``standing_drift``: median distance to the recorded position at 30 s / 60 s / 120 s
      after take-over (where both are present)."""
    P, T = active.shape
    rfirst, rlast = _span(real_active)
    sfirst, slast = _span(active)
    walker = np.linalg.norm(goal - start, axis=-1) >= 0.3
    ended = (rlast >= 0) & (rlast < T - 1 - int(round(10.4 / DT)))
    w = walker & ended & (slast >= 0)
    timeout = w & (slast >= rlast + int(round(9.6 / DT)))
    arrived = w & (slast <= rlast + int(round(2.0 / DT)))
    life = (slast[w] - sfirst[w] + 1) / np.maximum(1, rlast[w] - rfirst[w] + 1)
    rstat = stationary_mask(np.where(real_active[..., None], real_pos, np.nan), real_active)
    dur = real_active.sum(1) * DT
    share = rstat.sum(1) / np.maximum(1, _window_ok(real_active).sum(1))
    standing = (dur >= 20.0) & (share >= 0.8)
    kept_num = kept_den = 0
    drift = {30: [], 60: [], 120: []}
    for i in np.flatnonzero(standing):
        take = rfirst[i] + WARM_STEPS
        m = rstat[i].copy()
        m[:take] = False
        both = m & active[i]
        dist = np.linalg.norm(pos[i] - real_pos[i], axis=-1)
        kept_num += int((both & stat[i] & (dist < 1.0)).sum())
        kept_den += int(m.sum())
        for s in drift:
            t = take + int(round(s / DT))
            if t < T and active[i, t] and real_active[i, t]:
                drift[s].append(float(dist[t]))
    return {"exit_walkers": int(w.sum()), "exit_timeout": int(timeout.sum()), "exit_arrived": int(arrived.sum()),
            "lifetime_ratio": life.astype(np.float32), "standing_agents": int(standing.sum()),
            "standing_kept_num": kept_num, "standing_kept_den": kept_den,
            **{f"standing_drift_{s}": np.asarray(v, np.float32) for s, v in drift.items()}}


def js_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Jensen-Shannon distance (base 2, in [0, 1]) between two histograms."""
    p, q = a.ravel() / max(a.sum(), 1e-12), b.ravel() / max(b.sum(), 1e-12)
    m = (p + q) / 2
    kl = lambda x, y: float(np.sum(np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1)), 0)))
    return float(np.sqrt(max(0.0, (kl(p, m) + kl(q, m)) / 2)))


def w1(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(wasserstein_distance(a, b))
