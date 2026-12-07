"""Nested, recording-level training subsets of the 4 pretraining datasets (data-scaling study D4).

For model seed k, each dataset's sampling units are put in one seeded random order (seed 1000 + k) and a fraction f
keeps the shortest prefix whose window count is closest to f x the dataset's training windows (at least one unit),
so every dataset is subsampled by the same fraction (stratified) and smaller fractions are prefixes of larger ones
(nested). Units: whole recordings for STEPS (152 train recordings) and PTDPES (222); contiguous 50-step (20 s) time
chunks for MADRAS (10 recordings) and Grand Central (one recording, temporal split). "steps_only" keeps all STEPS
train recordings and nothing else (diversity variant).

Hours = sum over datasets of the dataset's hours (PTDPES 184.9, STEPS train 31.9, Grand Central 1.33, MADRAS 0.44)
x the kept fraction of its training windows.

    python scripts/data_scaling/subsets.py --out results/data_scaling_2026-12-07/subsets
"""
import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import baselines.train_stars_ma as T
from config import Config, DatasetSpec, SeedConfig
from data import SceneDataset

HOURS = {"ptdpes": 184.9, "steps": 31.9, "grand_central": 1.33, "madras": 0.44}
WHOLE = {"steps", "ptdpes"}
CHUNK = 50
N_ALL = 175538
# tag -> fraction of every dataset's training windows; h15 = the hours of STEPS-only (31.9 / 218.6),
# w44 = the window count of STEPS-only (76,675 / 175,538)
FRACTIONS = {"p01": 0.01, "p05": 0.05, "p10": 0.10, "h15": 31.9 / 218.6, "p25": 0.25, "w44": 76675 / N_ALL, "p50": 0.50}
SEEDS = (1, 2, 3)
REPEAT_CAP = 20
# STEPS windows hold fewer agents (~19 nodes) than the 4-dataset mix (~31), so 2 passes over STEPS-only gave 718
# optimizer steps per epoch against 1,358 for the full data: STEPS-only uses 4 passes (~1,436 steps per epoch).
REPEAT_OVERRIDE = {"steps_only": 4}


def windows() -> pd.DataFrame:
    args = T.parse_args(["--phase", "forecast", "--config", "configs/stars_ma/four_no_ethucy.yaml", "--goal",
                         "--encoder-mode", "scratch", "--run-dir", "/tmp/x"])
    fc = T.resolve_forecasting_config(preset=T.DEFAULT_PRESET)
    out = []
    for e in args.train_entries:
        cfg = Config(seeds=SeedConfig(args.data_seed, args.seed), forecasting=fc)
        if e.get("split_strategy"):
            cfg = replace(cfg, split_strategy=e["split_strategy"])
        src = SceneDataset(DatasetSpec(e["name"], T.ROOT / e["path"]), "train", cfg)
        df = pd.DataFrame({"recording": [r["recording"] for r in src.rows], "start": [r["start_step"] for r in src.rows]})
        out.append(df.drop_duplicates().assign(dataset=e["name"]))   # = the trainer's unique windows
    return pd.concat(out, ignore_index=True)


def units(w: pd.DataFrame, name: str) -> pd.DataFrame:
    d = w[w.dataset == name]
    if name in WHOLE:
        u = d.groupby("recording").size().rename("windows").reset_index().assign(lo=0, hi=10 ** 9)
    else:
        d = d.assign(lo=d.start // CHUNK * CHUNK)
        u = d.groupby(["recording", "lo"]).size().rename("windows").reset_index().assign(hi=lambda x: x.lo + CHUNK)
    return u.sort_values(["recording", "lo"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    w = windows()
    total = w.groupby("dataset").size()
    assert int(total.sum()) == N_ALL, total
    rows = []

    def write(tag, k, chunks, kept):
        n = sum(kept.values())
        hours = sum(HOURS[d] * kept.get(d, 0) / total[d] for d in HOURS)
        rec = {"tag": tag, "seed": k, "windows": n, "fraction_windows": n / N_ALL, "hours": hours,
               "repeat": REPEAT_OVERRIDE.get(tag, int(min(REPEAT_CAP, max(1, round(N_ALL / n))))),
               **{f"windows_{d}": kept.get(d, 0) for d in HOURS}, **{f"units_{d}": len(chunks.get(d, [])) for d in HOURS}}
        (a.out / f"{tag}_k{k}.json").write_text(json.dumps({**rec, "chunks": chunks}, indent=0))
        rows.append(rec)

    for k in SEEDS:
        order = {d: units(w, d).sample(frac=1.0, random_state=1000 + k).reset_index(drop=True) for d in HOURS}
        for tag, f in FRACTIONS.items():
            chunks, kept = {}, {}
            for d, u in order.items():
                cum = u.windows.cumsum().to_numpy()
                n = max(1, int(np.argmin(np.abs(cum - f * total[d]))) + 1)
                chunks[d] = [[r, int(lo), int(hi)] for r, lo, hi in u[["recording", "lo", "hi"]].iloc[:n].itertuples(index=False)]
                kept[d] = int(cum[n - 1])
            write(tag, k, chunks, kept)
        s = units(w, "steps")
        write("steps_only", k, {"steps": [[r, 0, 10 ** 9] for r in s.recording]}, {"steps": int(total["steps"])})
    # nesting check
    for k in SEEDS:
        prev = None
        for tag in sorted(FRACTIONS, key=FRACTIONS.get):
            c = json.loads((a.out / f"{tag}_k{k}.json").read_text())["chunks"]
            cur = {(d, *x) for d, xs in c.items() for x in xs}
            assert prev is None or prev <= cur, (k, tag)
            prev = cur
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "summary.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
