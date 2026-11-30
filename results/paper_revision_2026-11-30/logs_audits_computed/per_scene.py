import sys, numpy as np, pandas as pd
sys.path.insert(0, "simplenavsim/scripts")
import paper_bench as P
per = pd.read_csv("results/paper_runs_2026-11-27/ethucy/metrics/per_window.csv.gz")
rows_m = {"ORCA†": ["orca"], "SFM†": ["sfm"], "SocialVAE (iter.)": ["socialvae"], "CV": ["cv"],
          "STREAM†": [f"stream_goal_s{k}" for k in (1,2,3)], "STREAM goal-free": [f"stream_nogoal_s{k}" for k in (1,2,3)]}
out=[]
for ds in ["eth","hotel","univ","zara1","zara2"]:
    f = per[per.dataset == ds]
    boot = P.Boot(f[f.method == "ground_truth"])
    for h in (8.0, 12.0):
        n_agents = f[(f.method=="ground_truth")&(f.horizon_s==h)].agents.sum()
        nwin = f[(f.method=="ground_truth")&(f.horizon_s==-1)].scene_id.nunique()
        for lab, ms in rows_m.items():
            e = P.expected(f[f.method.isin(ms) & (f.horizon_s == h)])
            p, b = P.ratio_stats(e, boot, "ade"); lo, hi = P.ci(b)
            out.append(dict(scene=ds, windows=nwin, horizon=h, agents=n_agents, row=lab, ade=p, lo=lo, hi=hi))
        for base in ("orca","sfm","socialvae"):
            d, lo, hi = P.paired(f, rows_m["STREAM†"], [base], "ade", h)
            ps = [P.paired(f, [f"stream_goal_s{k}"], [base], "ade", h) for k in (1,2,3)]
            out.append(dict(scene=ds, horizon=h, row=f"PAIRED STREAM†-{base}", ade=d, lo=lo, hi=hi,
                            perseed=";".join(f"{x[0]:+.3f}[{x[1]:+.3f},{x[2]:+.3f}]" for x in ps)))
pd.DataFrame(out).to_csv(sys.argv[1], index=False)
print(pd.DataFrame(out).round(3).to_string())
