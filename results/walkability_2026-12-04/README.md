# Walkability maps for STREAM † (2026-12-04)

**Status:** see "Status and scope" below. Claim rule (as in `goal_conditioned_2026-12-03`): the paired 95%
block-bootstrap CI excludes 0 with the same sign in all 3 training seeds.

Question: does an approximate static-obstacle map, built from "places pedestrians never walk", improve STREAM †
(goal-conditioned STREAM, no soft-ORCA filter) in closed-loop crowd simulation?

Paths relative to `/scratch/09865/mmunje/stars-final/`.

## Map rule (`src/baselines/walkmap.py`)

1. Source tracks are densified: consecutive recorded steps at most 2 steps (0.8 s) apart are joined by straight
   segments sampled every 0.05 m.
2. Rasterised on a **0.25 m** grid: a cell is *visited* if any sample falls in it.
3. *Walkable* = visited cells dilated by **0.3 m** (one body radius; disk of cell centres).
4. *Non-walkable (approximate obstacle)* = a cell **inside the convex hull of the map's source samples** that is not
   walkable. Cells outside the hull were never observed: they are *unknown* and treated as walkable, so the edge of
   the observed area is not a wall.

Only 0.25 m was built (the 0.5 m variant was cut for time).

## Leakage-safe map sources (`simplenavsim/scripts/walkability.py`)

| Windows | Map source |
|---|---|
| ETH/UCY evaluation (549 windows, zero-shot) | **One map per window**: the window's own recording with every sample in `[start − 50, t0 + steps + 50]` removed (the evaluated period ± 20 s) **and every track of the window's cohort removed entirely**, plus every other recording of the same physical scene in the same world frame (univ: students001 / students003 / uni_examples; zara1 and zara2: crowds_zara01 / 02 / 03; eth, hotel: their single recording). Frames checked by extents and by the overlaid previews. |
| STEPS held-out test (600 windows) | One atrium map from the **157 STEPS train recordings** (test recordings never used). |
| Training (RFT train + val windows of STEPS, PTDPES, MADRAS, Grand Central) | Per recording, 4 contiguous time folds of its usable span (Grand Central: its temporal **train** span only); the map for a window in fold *f* = the recording's samples outside fold *f* ± 50 steps (20 s), plus, for STEPS, all other STEPS train recordings. So a training window, like an evaluation window, never sees a map built from its own period. PTDPES / MADRAS maps are per recording (other recordings of the same square were not merged, to avoid assuming a shared world frame). 2,048 maps. |

Window → map references for training are `(map id, cx, cy, rot)` per window (the graph frame of the
target-centric SE(2) preprocessing maps to the recording's world frame by `world = R(−rot) p + c`). Sanity check: the
share of training targets whose current position lies in a non-walkable cell is 0 % (STEPS, Grand Central), 1.5 %
(MADRAS train), 3.2–3.8 % (PTDPES), i.e. at the false-positive level; a wrong transform would give ≈ 25 % (the
non-walkable share of all map cells).

Previews: `figures/maps_overview.{png,pdf}` (each ETH/UCY scene with all its recordings, and the STEPS atrium from the
train recordings, trajectories overlaid, non-walkable cells grey, outside-hull cells hatched, hull dashed) and
`figures/map_leaveout_example.{png,pdf}` (one window's evaluation map next to the full preview). Non-walkable share of
the hull: ETH 25 %, Hotel 9 %, Univ 1 %, Zara 23 %, STEPS 4 %. Univ is almost entirely walkable (dense crossing
traffic), so the map carries almost no information there.

RESULTS_PLACEHOLDER
