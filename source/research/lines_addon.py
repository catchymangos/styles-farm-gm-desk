"""Linemate, power-play unit and coach change tests behind reports/linemates-coach-2026-12-22.md (2026-12-22).

Working copy of the add-to-breakout-watch test. Run from the fantasy-model folder after
`python -m fmodel.lines --table`: python research/lines_addon.py  (about 1 min, needs scikit-learn)"""
import sys; sys.path.insert(0,"."); import numpy as np,pandas as pd,os
from fmodel import breakout as b, pickup
if os.path.exists("data/breakout_rows.parquet"): d=pd.read_parquet("data/breakout_rows.parquet")
else: d=b.training_rows(); d.to_parquet("data/breakout_rows.parquet")
w=pd.read_csv("data/lines/weekly.csv.gz"); w["d_ppq"]=(w.ppq_new-w.ppq_old); w["d_evq"]=(w.evq_new-w.evq_old); w["newc"]=(w.coach_days<=28).astype(float)
d=d.merge(w,left_on=["playerId","year","week"],right_on=["playerId","season","week"],suffixes=("","_w"),how="left"); d["pp_promoted"]=d.pp_promoted.fillna(0)
d["pp_x"]=d.d_ppq.fillna(0)*d.pps_new.fillna(0); base=list(b.COLS)
V={"watch":[],"+flag":["pp_promoted"],"+PP mates":["d_ppq","pp_x","pp_promoted"],"+linemates":["d_evq"],"+all":["d_ppq","pp_x","pp_promoted","d_evq"],"+coach":["newc"]}
def go(a,x,ex): b.COLS=base+ex; return b.chance(x.assign(**{c:x[c].fillna(0) for c in ex}),b.fit(a.assign(**{c:a[c].fillna(0) for c in ex}))).to_numpy()
rng=np.random.default_rng(0)
for lab,ys in(("tuning seasons 23-24,24-25",(20232024,20242025)),("HELD OUT 25-26,26-27",(20252026,20262027))):
    P=[]
    for y in ys:
        a,x=d[d.year<y],d[d.year==y].copy()
        for k,e in V.items(): x[k]=go(a,x,e)
        P.append(x)
    y=pd.concat(P,ignore_index=True); y=y[y.season.between(.9,1.9)].reset_index(drop=True)
    _,i=np.unique(y.playerId.astype(str)+y.year.astype(str),return_inverse=True); W=rng.multinomial(i.max()+1,np.full(i.max()+1,1/(i.max()+1)),1000)[:,i]; br=y.broke.to_numpy()
    top={k:(y.groupby(["year","week"])[k].rank(ascending=False,method="first")<=20).to_numpy() for k in V}
    ll={k:-(br*np.log(y[k])+(1-br)*np.log(1-y[k])).to_numpy() for k in V}
    h=lambda k:(W[:,top[k]]*br[top[k]]).sum(1)/W[:,top[k]].sum(1)*100
    print("==",lab,len(y))
    for k in V:
        q=np.percentile(h(k)-h("watch"),[2.5,97.5]); l=(ll["watch"]-ll[k]); lb=np.percentile((W*l).sum(1)/W.sum(1)/ll["watch"].mean()*100,[2.5,97.5])
        print(f"{k:11s} top20 broke {br[top[k]].mean()*100:5.1f}  vs watch {br[top[k]].mean()*100-br[top['watch']].mean()*100:+.1f} ({q[0]:+.1f},{q[1]:+.1f})   log-loss gain % {l.mean()/ll['watch'].mean()*100:+.2f} ({lb[0]:+.2f},{lb[1]:+.2f})")
    f=(y.pp_promoted==1).to_numpy(); e=(br-y.watch.to_numpy()); eb=np.percentile((W[:,f]*e[f]).sum(1)/W[:,f].sum(1)*100,[2.5,97.5])
    print(f"promoted: n={f.sum()} players={y.playerId[f].nunique()} broke {br[f].mean()*100:.1f} watch said {y.watch[f].mean()*100:.1f} extra ({eb[0]:+.1f},{eb[1]:+.1f}); not promoted broke {br[~f].mean()*100:.1f}")
