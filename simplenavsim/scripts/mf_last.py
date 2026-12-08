"""Last-epoch checkpoints (results/model_fixes_2026-12-07): ``experiments/stars_ma/runs/<out>_s<k>/checkpoints/best.pt``
= the run's best.pt payload with the last epoch's weights from latest.pt. The closed-loop-ADE selection of train_stars_ma
picks the initial checkpoint (epoch 0) whenever a change raises the validation ADE at all (mf_es, mf_spd1 in all
seeds), so candidates and the control are compared at the same, last epoch (matched protocol, no selection).

    python simplenavsim/scripts/mf_last.py wm_ft_nomap:mf_ctl_last mf_es:mf_es_last ...
"""
import json
import sys
from pathlib import Path

import torch

RUNS = Path(__file__).resolve().parents[2] / "experiments/stars_ma/runs"

for spec in sys.argv[1:]:
    src, out, *ks = spec.split(":")   # optional ":<seed>"
    for k in ([int(x) for x in ks] or (1, 2, 3)):
        d = RUNS / f"{out}_s{k}" / "checkpoints"
        if (d / "best.pt").exists():
            continue
        best = torch.load(RUNS / f"{src}_s{k}/checkpoints/best.pt", map_location="cpu", weights_only=False)
        latest = torch.load(RUNS / f"{src}_s{k}/checkpoints/latest.pt", map_location="cpu", weights_only=False)
        assert latest["epoch"] >= 1, (src, k, latest["epoch"])
        best["state_dict"] = latest["state_dict"]
        d.mkdir(parents=True)
        torch.save(best, d / "best.pt")
        (d.parent / "SOURCE.json").write_text(json.dumps({"from": f"{src}_s{k}", "epoch": latest["epoch"],
                                                           "selected_epoch_of_source": latest["best_epoch"]}))
        print(out, k, "from epoch", latest["epoch"], "(source selected", latest["best_epoch"], ")")
