"""Per-dataset train-split recordings as the trainer sees them (SceneDataset rows, configs/stars_ma/four_no_ethucy.yaml)."""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import baselines.train_stars_ma as T
from data import SceneDataset
from config import Config, DatasetSpec, SeedConfig
args = T.parse_args(["--phase", "forecast", "--config", "configs/stars_ma/four_no_ethucy.yaml", "--goal", "--encoder-mode", "scratch", "--run-dir", "/tmp/x"])
fc = T.resolve_forecasting_config(preset=T.DEFAULT_PRESET)
out = []
for e in args.train_entries:
    cfg = Config(seeds=SeedConfig(args.data_seed, args.seed), forecasting=fc)
    if e.get("split_strategy"): cfg = replace(cfg, split_strategy=e["split_strategy"])
    src = SceneDataset(DatasetSpec(e["name"], T.ROOT / e["path"]), "train", cfg)
    df = pd.DataFrame({"recording": [r["recording"] for r in src.rows], "start": [r["start_step"] for r in src.rows]})
    df["dataset"] = e["name"]; out.append(df)
    g = df.groupby("recording").start.agg(["count", "min", "max"])
    print(e["name"], "stride", src.canonical_stride, "rows", len(df), "recordings", len(g))
    print(g.describe().round(1).to_string())
pd.concat(out).to_parquet(sys.argv[1])
