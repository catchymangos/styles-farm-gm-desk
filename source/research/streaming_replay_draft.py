"""EXPLORATORY draft (2026-12-22), paths point at one-off files. Replays 2022-23 to 2026-27 day by day to size what weekly adds are worth.
Method, results, limits: reports/improvement-options-2026-12-22.md. Rewrite before using it to switch anything on."""
# replay: what would unused adds be worth? 6-team league, 9F/5D/1UTIL, realised points, weekly rosters from pre-week ranks
import numpy as np,pandas as pd,sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/tmp/m')
from fmodel.backtest import week_starts
sk=pd.concat([pd.read_csv(f'/tmp/m/data/tables/skaters_{y}{y+1}.csv.gz',parse_dates=['date']) for y in range(2022,2027)],ignore_index=True)
d=pd.read_pickle('/tmp/a/sk0.pkl');last=d.s1_fpts.fillna(.8*d.s0_fpts);d['prior']=(d.s0_fpts*d.gp+20*last)/(d.gp+20)
d['true']=np.where(d.n_ros>=10,d.pts_ros/d.n_ros.clip(lower=1),d.rate)
NF,ND=66,42
def lineup(F,D):   # values of those playing, sorted; returns total
    F=np.sort(F)[::-1];D=np.sort(D)[::-1];rest=np.r_[F[9:],D[5:]];return F[:9].sum()+D[:5].sum()+(rest.max() if len(rest) else 0)
def chosen(ids,val,grp):   # who starts
    o=sorted(ids,key=lambda i:-val[i]);f=[i for i in o if grp[i]=='F'];q=[i for i in o if grp[i]=='D'];r=sorted(f[9:]+q[5:],key=lambda i:-val[i]);return f[:9]+q[:5]+r[:1]
def week(a):
    s,wi,ws=a;x=d[(d.season==s)&(d.week==wi)&(d.missed==0)].set_index('playerId');
    if len(x)<300:return []
    now=sk[(sk.season==s)&(sk.date>=ws)&(sk.date<ws+pd.Timedelta(days=7))];days=sorted(now.date.unique())
    if len(days)<5:return []
    pts={(p,t):v for p,t,v in zip(now.playerId,now.date,now.fpts)};tg={t:set(g.team) for t,g in now.groupby('date')}
    grp=x.grp.to_dict();team=x.team.to_dict();o=x.sort_values('prior',ascending=False);f=o.index[o.grp=='F'];q=o.index[o.grp=='D']
    fa=[*f[NF:NF+150],*q[ND:ND+80]];out=[]
    for seat in range(6):
        sn=lambda n:[r*6+(seat if r%2==0 else 5-seat) for r in range(n)]
        ros=[f[i] for i in sn(11)]+[q[i] for i in sn(7)];r={'season':s,'week':wi,'seat':seat}
        def play(ids,val):return sum(pts.get((i,t),0) for t in days for i in chosen([j for j in ids if team[j] in tg[t] and (j,t) in pts],val,grp))
        rate=x.rate.to_dict();r['hold']=play(ros,rate)
        r['games']=sum(len(chosen([j for j in ros if team[j] in tg[t] and (j,t) in pts],rate,grp)) for t in days)
        for name,k,cap,col in(('live k2 cap3',2,3,'rate'),('live k2 cap7',2,7,'rate'),('live k3 cap7',3,7,'rate'),('season avg k3 cap7',3,7,'s0_fpts'),('perfect rate k3 cap7',3,7,'true'),('live k3 cap7 knows scratches',3,7,'rate')):
            val=x[col].to_dict();hold=sorted(ros,key=lambda i:-rate[i])[:18-k];sp=[];adds=0;tot=0;ng=0;spare=sorted(ros,key=lambda i:-rate[i])[18-k:]
            sp=list(spare)   # stream spots start with the players already there
            for di,t in enumerate(days):
                left=days[di:]
                H={u:lineup(np.array([val[j] for j in hold+sp if team[j] in tg[u] and grp[j]=='F']),np.array([val[j] for j in hold+sp if team[j] in tg[u] and grp[j]=='D'])) for u in left}
                def worth(ids):
                    return sum((.9**n)*lineup(np.array([val[j] for j in ids if team[j] in tg[u] and grp[j]=='F']),np.array([val[j] for j in ids if team[j] in tg[u] and grp[j]=='D'])) for n,u in enumerate(left[:4]))
                while adds<cap:
                    b=worth(hold+sp);best=(0,None,None)
                    cand=sorted([i for i in fa if i not in sp and team[i] in tg[t] and ('scr' not in name or (i,t) in pts)],key=lambda i:-val[i])
                    cand=[i for i in cand if grp[i]=='F'][:12]+[i for i in cand if grp[i]=='D'][:8]
                    for out_ in sp:
                        rest=[j for j in sp if j!=out_]
                        for c in cand:
                            g=worth(hold+rest+[c])-b
                            if g>best[0]:best=(g,out_,c)
                    if best[0]<1.2:break
                    sp=[j for j in sp if j!=best[1]]+[best[2]];adds+=1
                on=chosen([j for j in hold+sp if team[j] in tg[t] and (j,t) in pts],val,grp);tot+=sum(pts[(j,t)] for j in on);ng+=len(on)
            r[name]=tot;r[name+'|n']=adds;r[name+'|g']=ng
        out.append(r)
    return out
if __name__=='__main__':
    J=[(s,wi,ws) for s in(20222023,20232024,20242025,20252026,20262027) for wi,ws in list(enumerate(week_starts(sk,s)))[1:]]
    if len(sys.argv)>1:J=J[::int(sys.argv[1])]
    with ProcessPoolExecutor(4) as ex:R=pd.DataFrame([r for q in ex.map(week,J) for r in q])
    R.to_pickle('/tmp/a/stream.pkl');w=R.groupby(['season','week']).mean().drop(columns='seat');print(len(w),'weeks; hold',w['hold'].mean().round(1),'pts, games',w.games.mean().round(1))
    rng=np.random.default_rng(0)
    for c in [c for c in w if '|' not in c and c not in('hold','games')]:
        e=(w[c]-w.hold).to_numpy();b=[e[rng.integers(0,len(e),len(e))].mean() for _ in range(1000)];print(f'{c:32s} +{e.mean():.1f}/wk ({np.percentile(b,2.5):.1f} to {np.percentile(b,97.5):.1f}) adds {w[c+"|n"].mean():.1f} games {w[c+"|g"].mean():.1f}',(w[c]-w.hold).groupby('season').mean().round(1).to_dict())
    for a,bb in(('live k3 cap7','season avg k3 cap7'),('perfect rate k3 cap7','live k3 cap7'),('live k3 cap7 knows scratches','live k3 cap7')):
        e=(w[a]-w[bb]).to_numpy();b=[e[rng.integers(0,len(e),len(e))].mean() for _ in range(1000)];print(a,'minus',bb,round(e.mean(),2),np.percentile(b,[2.5,97.5]).round(2))
