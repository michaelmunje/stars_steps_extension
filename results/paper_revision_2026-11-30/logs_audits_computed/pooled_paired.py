import sys, pandas as pd
sys.path.insert(0, "simplenavsim/scripts")
import paper_bench as P
S=lambda v:[f"{v}_s{k}" for k in (1,2,3)]
out=[]
for st in ("ethucy","steps"):
    per = pd.read_csv(f"results/paper_runs_2026-11-27/{st}/metrics/per_window.csv.gz")
    pairs=[("stream_goal","stream_goal_norft"),("stream_goal_nofilter","stream_goal"),("stream_goal","orca"),("stream_goal","sfm"),("stream_goal","socialvae"),("stream_goal","cv"),("stream_goal","ground_truth")]
    for a,b in pairs:
        am=S(a); bm=S(b) if b.startswith("stream") else [b]
        for h,m in [(4.8,"ade"),(8.0,"ade"),(12.0,"ade"),(8.0,"contact20"),(8.0,"contact40")]:
            if st=="ethucy" and b in("orca","sfm","socialvae","cv","ground_truth") and m=="ade": pass
            d,lo,hi=P.paired(per,am,bm,m,h)
            f=100 if m.startswith("contact") else 1
            out.append(dict(set=st,a=a,b=b,metric=f"{m}@{h}",diff=d*f,lo=lo*f,hi=hi*f))
df=pd.DataFrame(out); df.to_csv(sys.argv[1],index=False); print(df.round(4).to_string())
