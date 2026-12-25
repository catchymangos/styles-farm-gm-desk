"""Does sitting a goalie to protect a lead win more matchups? No (12-22): reports/planner-2026-12-22.md.

  python research/goalie_bench_test.py     about 20 seconds; compact research code on planner_replay.py
"""
from planner_replay import *
from math import erf
Phi=np.vectorize(lambda z:.5*(1+erf(z/2**.5)))
def weeks(a):
    s,sd=a;x=S[s];o=[]
    for seat in range(6):
        me,ot=deal(s,seat);mg,og=dealg(s,seat);r=run(1,np.array(T(2),float),*[x[c] for c in ARGS],*[Q[s][c] for c in GA],me,ot,mg,og,sd*10+seat)
        W=x['wd'].max()+1;m=np.full((W,7,12),0.);m[x['wd'],x['dow']]=r;o.append(m[1:-1])
    return s,np.array(o)
with ProcessPoolExecutor(4) as ex:R=list(ex.map(weeks,[(s,sd) for s in SE for sd in range(4)]))
def pairs(R):
    for s,o in R:
        for i in range(6):
            for j in range(6):
                if i!=j:yield s,o[i],o[j]
tot=lambda m:m[...,0]+m[...,5]
# sd of the margin still to come after leaving out my goalies tonight, by day of week (first three seasons)
rest={d:[] for d in range(7)}
for s,a,b in pairs(R):
    if s<=20242025:
        for d in range(7):rest[d].append(tot(a)[:,d+1:].sum(1)+a[:,d,0]-tot(b)[:,d:].sum(1))
sd={d:np.concatenate(v).std() for d,v in rest.items()};mu={d:np.concatenate(v).mean() for d,v in rest.items()}
vsd={}
print('sd to come',{k:round(v,1) for k,v in sd.items()},'mean',{k:round(v,1) for k,v in mu.items()})
rng=np.random.default_rng(0)
for first in(6,5,3):
  for gap in(0.,.02):
    rows=[]
    for s,a,b in pairs(R):
        w=a.shape[0];lead=np.zeros(w);ben=np.zeros(w);pt=np.zeros(w)
        for d in range(7):
            g=np.zeros(w);ns=np.zeros(w)
            for z in(8,10):   # better goalie first
                v,y=a[:,d,z],a[:,d,z+1];on=v>0
                if d>=first:
                    m=lead+mu[d]+ns;p1=Phi((m+v)/np.sqrt(sd[d]**2+26));p0=Phi(m/sd[d]);sit=on&(p0>p1+gap)
                else:sit=np.zeros(w,bool)
                pl=on&~sit;g+=np.where(pl,y,0);ns+=np.where(pl,v,0);ben+=sit;pt-=np.where(sit,y,0)
            lead=lead+a[:,d,0]+g-tot(b)[:,d]
        m0=(tot(a)-tot(b)).sum(1);W=lambda m:(m>0)+.5*(np.abs(m)<1e-9)
        rows+=[(s,k,W(lead)[k]-W(m0)[k],ben[k],pt[k],W(m0)[k]) for k in range(w)]
    d_=pd.DataFrame(rows,columns=['s','k','dw','ben','pt','w0'])
    q=d_[d_.ben>0]
    for nm,f in(('tune',d_.s<=20242025),('FINAL',d_.s>=20252026)):
        u=d_[f].groupby(['s','k']).dw.mean().to_numpy();B=100*u[rng.integers(0,len(u),(4000,len(u)))].mean(1);c=q[f.loc[q.index]]
        print(f'from day {first} gap {gap} {nm}: win% {100*u.mean():+.2f} ({np.percentile(B,2.5):.2f} to {np.percentile(B,97.5):.2f}); a goalie sits in {100*(d_[f].ben>0).mean():.0f}% of weeks; in those weeks win% {100*c.dw.mean():+.1f}, pts {c.pt.mean():+.1f}',(100*d_[f].groupby('s').dw.mean()).round(2).to_dict())
