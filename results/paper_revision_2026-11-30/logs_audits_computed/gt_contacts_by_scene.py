"""Ground-truth (replay) contact rates per scene in the closed-loop ETH/UCY windows, micro vs 5-scene macro mean."""
import pandas as pd
p = pd.read_csv("results/paper_runs_2026-11-27/ethucy/metrics/per_window.csv.gz")
g = p[(p.method == "ground_truth") & (p.horizon_s.isin([4.8, 8.0]))]
t = g.groupby(["horizon_s", "dataset"])[["agents", "contact20_agents", "contact40_agents"]].sum()
t["c20_pct"], t["c40_pct"] = 100 * t.contact20_agents / t.agents, 100 * t.contact40_agents / t.agents
t.to_csv("results/paper_revision_2026-11-30/logs_audits_computed/gt_contacts_by_scene.csv")
print(t.round(2)); print("macro", t.groupby(level=0)[["c20_pct", "c40_pct"]].mean().round(2))
