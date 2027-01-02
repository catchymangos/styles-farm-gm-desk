"""R&D first step (2027-01-02): reproduce the GM plan replay and size where the room is. See ../LOG.md.

  python research/rd/sizing_2027_01_02.py seeds     the headline comparison with seeds 4-15 (simulation noise)
  python research/rd/sizing_2027_01_02.py goalie    ceilings: starters known before the first puck, starts known all week
  python research/rd/sizing_2027_01_02.py injury    ceiling: keep value of a hurt skater set by his TRUE healthy share
  python research/rd/sizing_2027_01_02.py core      the fixed core, more visits, more moves

Runs without numba (pure Python, about 2 to 5 minutes each on 4 cores) using the stand-in in _nonumba/.
These runs looked at 2025-26 and 2026-27, so none of them is an exam.
"""
import sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;RES=HERE.parent
try:import numba  # noqa
except ImportError:sys.path.insert(0,str(HERE/'_nonumba'))
src=(RES/'gm_plan_replay.py').read_text()
old="ko=max(0.,V[o]-rep[grp[o]])*G*(uu if HURT<0 or ok[o,t] else HURT)";assert old in src
src=src.replace(old,"ko=max(0.,V[o]-rep[grp[o]])*G*(uu if HURT<0 or ok[o,t] else (HURT if ORC is None else ORCS*ORC[o,t]))")
src=src.replace("import numpy as np,pandas as pd","import numpy as np,pandas as pd\nORC=None;ORCS=1.",1)
import os
if os.environ.get('RD_DATA'):   # replay inputs from another folder, e.g. data/replay_rd (rebuilt by replay_build.py)
    src=src.replace("DATA=Path(__file__).resolve().parent.parent/'data'/'replay'","DATA=Path(os.environ['RD_DATA']).resolve()")
g=types.ModuleType('gm_plan_replay_rd');g.__file__=str(RES/'gm_plan_replay.py');sys.modules['gm_plan_replay_rd']=g
exec(compile(src,g.__file__,'exec'),g.__dict__)
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def job(a):
    s,mode,P,how,k,known,seeds,off,oracle_starts,inj=a;x=g.S[s];q=dict(g.Q[s]);out=[]
    if oracle_starts:q['gh']=(q['gv']>0).astype(float)
    g.ORC=None
    if inj is not None:
        ok=x['ok'].astype(float);D=ok.shape[1];c=np.cumsum(ok[:,::-1],1)[:,::-1]
        g.ORC=np.concatenate([c[:,1:],np.zeros((ok.shape[0],1))],1)/np.maximum(np.arange(D,0,-1)-1,1);g.ORCS=inj
    for seat in range(6):
        me,ot=g.deal(s,seat);mg,og=g.dealg(s,seat)
        for sd in range(off,off+seeds):
            rng=np.random.default_rng([s,seat,sd]);act=g.days(x,how,k,rng);kn=rng.random(q['gv'].shape)<known
            r=g.run(mode,np.array(P,float),*[x[c] for c in g.ARGS],*[q[c] for c in g.GA],me,ot,mg,og,sd*10+seat,act,kn)
            d=pd.DataFrame(r[:,:8],columns=['sk','sadds','games','qual','gadds','gpts','gst','gx']);d['wk']=x['wd']
            w=d.groupby('wk').sum();w['seat']=seat;w['sd']=sd;out.append(w.iloc[1:-1].reset_index())
    w=pd.concat(out);w['pts']=w.sk+w.gpts;w['adds']=w.sadds+w.gadds;w['season']=s;return w
J={j[0]:j for j in g.JOBS};GM=J['GM plan (core of 15 kept)'];TODAY=J['today, 3 visits']
B=dict(tau=.3,g2=.2,uu=.03,hurt=g.HURT,glow=4)
def spec(j,known=g.KNOWN,seeds=4,off=0,oracle=0,inj=None):return (j[1],j[2],j[3],j[4],known,seeds,off,oracle,inj)
def run_all(variants,seasons):
    L=[(s,)+v for _,v in variants for s in seasons]
    with ProcessPoolExecutor(4) as ex:R=list(ex.map(job,L))
    n=len(seasons);return {variants[i][0]:pd.concat(R[i*n:(i+1)*n]) for i in range(len(variants))}
def show(res,base,split=True):
    b=res[base]
    for nm,r in res.items():
        if nm==base:continue
        e=g.weekly(r)-g.weekly(b);w=100*(g.wins(r,b)-g.wins(b,b))
        parts=(('2022-25',e[e.index.get_level_values(0)<20252026]),('2025-27',e[e.index.get_level_values(0)>=20252026])) if split else (('',e),)
        for p,sub in parts:
            if len(sub)==0:continue
            c=g.ci(sub);print(f'{nm:34s} {p:7s} {sub.mean():+.2f} ({c[0]:.1f} to {c[1]:.1f}) adds {r.adds.mean():.1f} win {w.mean():+.1f}',sub.groupby(level=0).mean().round(2).to_dict())
FINAL=[20252026,20262027]
if __name__=='__main__':
    what=sys.argv[1] if len(sys.argv)>1 else 'seeds'
    if what=='seeds':
        for off in (0,4,8,12):
            r=run_all([('today, 3 visits',spec(TODAY,off=off)),(f'GM plan, seeds {off}-{off+3}',spec(GM,off=off))],FINAL);show(r,'today, 3 visits',split=False)
    elif what=='goalie':
        r=run_all([('GM plan',spec(GM)),('100% of starters known today',spec(GM,known=1.)),('starts known all week',spec(GM,known=1.,oracle=1)),('35% known',spec(GM,known=.35))],g.SE);show(r,'GM plan')
    elif what=='injury':
        r=run_all([('GM plan',spec(GM))]+[(f'true healthy share x {v}',spec(GM,inj=v)) for v in (.3,.6,1.2)],g.SE);show(r,'GM plan')
    elif what=='core':
        V=[('GM plan',spec(GM)),('core 12',spec((0,2,g.PL(core=12,**B),'fixed',3))),('core 9',spec((0,2,g.PL(core=9,**B),'fixed',3))),
           ('no core (skaters or goalies)',spec((0,2,g.PL(core=0,**B),'fixed',3))),('core 15, every day',spec((0,2,g.PL(core=15,**B),'fixed',7))),
           ('core 15, 5 moves a visit',spec((0,2,g.PL(core=15,maxd=5,**B),'fixed',3)))]
        show(run_all(V,g.SE),'GM plan')
