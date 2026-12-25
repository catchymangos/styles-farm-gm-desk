"""Season-long replay of weekly add rules, skaters and goalies sharing seven adds (12-22). Compact research code.

  python research/planner_replay.py     about a minute

Six teams are dealt from early-season numbers. Yours follows one rule all season; drops are permanent and five rivals
claim free agents. Every number a rule sees comes from before that day (weekly walk-forward model rates, goalie values
fitted on earlier seasons), except who starts in net that night, which is taken as known (as after warmups).
Modes: 1 = the current advice, 2 = the planner. P = (days ahead, decay, bar, bar exponent, keep share, skater drop rule,
moves a day, rival claims a day, rule size, goalie mode 0 none / 1 planner / 2 game-day alerts, goalies that may be
dropped, must match, bar factor, rival goalie claims a day). Inputs: data/replay/<season>.npz. Settings were picked on
2022-23 to 2024-25. Results: reports/planner-2026-12-22.md.
"""
import os;os.environ['NUMBA_NUM_THREADS']='1'
import numpy as np,pandas as pd
from pathlib import Path
from numba import njit
from concurrent.futures import ProcessPoolExecutor
@njit(cache=True)
def lp(v,g,n):   # best lineup value from n values, 9F 5D 1U
    # insertion sort descending
    for i in range(1,n):
        a=v[i];b=g[i];j=i-1
        while j>=0 and v[j]<a:v[j+1]=v[j];g[j+1]=g[j];j-=1
        v[j+1]=a;g[j+1]=b
    f=q=u=0;t=0.
    for i in range(n):
        if v[i]<=0:break
        if g[i]==0 and f<9:f+=1;t+=v[i]
        elif g[i]==1 and q<5:q+=1;t+=v[i]
        elif u==0:u=1;t+=v[i]
    return t
@njit(cache=True)
def horizon(ro,n,val,grp,w):
    s=0.;v=np.empty(20);g=np.empty(20,np.int64)
    for u in range(len(w)):
        m=0
        for j in range(n):
            i=ro[j]
            if val[i,u]>0:v[m]=val[i,u];g[m]=grp[i];m+=1
        s+=w[u]*lp(v,g,m)
    return s
@njit(cache=True)
def gh(mg,vals,w):   # expected points of two goalie slots; vals[j,u] value if starting, prob in vals[j,u+8]
    s=0.
    for u in range(len(w)):
        o=np.argsort(-vals[:,u]);p1=1.;p2=0.   # p1 = no better goalie of mine starts, p2 = exactly one does
        for j in o:
            v=vals[j,u];p=vals[j,u+8]
            if v<=0 or p<=0:continue
            s+=w[u]*v*p*(p1+p2);p2=p2*(1-p)+p1*p;p1=p1*(1-p)
    return s
@njit(cache=True)
def fillg(vals,j,i,t,L,D,gv,gb,gh_,gl):
    for u in range(L):
        vals[j,u]=0.;vals[j,u+8]=0.
        if t+u>=D:continue
        if u==0:
            if gv[i,t]>0:vals[j,u]=gv[i,t];vals[j,8]=1.
        elif gl[i,t+u]>0 or (gl[i,t]==0 and False):vals[j,u]=max(gb[i,t],0.);vals[j,u+8]=min(gh_[i,t],.95)
@njit(cache=True)
def run(mode,P,rate,seas,av,gp,grp,pts,dr,plays,ok,wd,dow,gv,gpt,gb,gs,gn,gh_,gl,roster,rivals,myg,rg,seed):
    np.random.seed(seed);n,D=pts.shape;W=wd.max()+1;own=np.zeros(n,np.int8)
    for i in roster:own[i]=1
    for i in rivals:own[i]=2
    NG=gv.shape[0];go=np.zeros(NG,np.int8);mg=myg.copy();og=rg.copy()
    for i in mg:go[i]=1
    for i in og:go[i]=2
    gmode=int(P[9]);glow=int(P[10]);gmust=P[11];vals=np.zeros((4,16));gk_on=P[12]
    ro=roster.copy();ri=rivals.copy();R=len(ro);res=np.zeros((D,12));left=7
    L=int(P[0]);gam=P[1];tau=P[2];kap=P[3];uu=P[4];guard=P[5];maxd=int(P[6]);val=np.zeros((n,L));w=np.array([gam**k for k in range(L)]);one=np.ones(1)
    for t in range(D):
        k=wd[t]
        if dow[t]==0:left=7
        dl=7-dow[t]
        # rivals claim
        m=np.random.poisson(P[7])
        for _ in range(m):
            sc=np.where((own==0)&ok[:,t]&(gp[:,k]>=5),(np.nan_to_num(rate[:,k])+np.nan_to_num(seas[:,k]))/2,-1.);top=np.argsort(-sc)[:12];a=top[np.random.randint(12)]
            rv=np.array([np.nan_to_num(rate[i,k])*(1. if ok[i,t] else .7) if grp[i]==grp[a] else 9. for i in ri]);o=np.argsort(rv)[np.random.randint(8)]
            own[ri[o]]=0;own[a]=2;ri[o]=a
        r=np.nan_to_num(rate[:,k]);avk=np.where(np.isnan(av[:,k]),.8,av[:,k]);se=np.nan_to_num(seas[:,k])
        G=(D-t)*.45;V=r*avk
        for u in range(L):
            for i in range(n):val[i,u]=0. if t+u>=D or not plays[i,t+u] else r[i]*(.95 if ok[i,t] else (0. if u<2 else .3))
        fa=np.where((own==0)&ok[:,t]&(gp[:,k]>=10))[0]
        rep=np.zeros(2)
        for g in range(2):
            x=np.sort(V[fa[grp[fa]==g]])[::-1];rep[g]=x[2]
        moves=0;gm=0
        glv=np.empty(NG)
        for i in range(NG):glv[i]=max(gb[i,t],0.)*gh_[i,t]
        if np.random.random()<P[13]:   # rivals pick up a goalie now and then
            q=np.argsort(-np.where(go==0,glv,-1.))[:5];a=q[np.random.randint(5)];o=np.argmin(glv[og]);
            if glv[a]>glv[og[o]]:go[og[o]]=0;go[a]=2;og[o]=a
        gf=np.where((go==0)&(gn[:,t]>=5))[0];q=np.sort(glv[gf])[::-1];grep=q[2] if len(q)>2 else 0.
        # every version: replace a goalie for good when the rest-of-season gain is 10+ points
        if left>0 and len(gf):
            a=gf[np.argmax(glv[gf])];o=np.argmin(glv[mg])
            if (glv[a]-glv[mg[o]])*G*.7>=10 and gs[a,t]>=gs[mg[o],t]-.25:go[mg[o]]=0;go[a]=1;mg[o]=a;left-=1;gm+=1
        if gmode==2 and left>0:   # today's game-day alert: fill an empty goalie slot with a confirmed 2.0+ pts/start goalie
            c=0
            for i in mg:c+=gv[i,t]>0
            if c<2:
                b=0.;ba=-1
                for a in np.where((go==0)&(gn[:,t]>=3))[0]:
                    if gv[a,t]>0 and gs[a,t]>=2. and gs[a,t]>b:b=gs[a,t];ba=a
                if ba>=0:
                    o=-1;x=9.
                    for j in range(4):
                        if gv[mg[j],t]==0 and glv[mg[j]]<x:x=glv[mg[j]];o=j
                    if o>=0:go[mg[o]]=0;go[ba]=1;mg[o]=ba;left-=1;gm+=1
        if mode==1 or mode==3:
            for _ in range(3):   # today's plan: rest-of-season upgrades of 10+ points
                if left==0:break
                bg=0.;ba=-1;bo=-1
                for a in fa:
                    if own[a]!=0:continue
                    for j in range(R):
                        o=ro[j]
                        if se[a]<se[o]-.25:continue
                        if grp[a]!=grp[o]:continue
                        g=(V[a]-V[o])*G*.7
                        if g>bg:bg=g;ba=a;bo=j
                if bg<10:break
                own[ro[bo]]=0;own[ba]=1;ro[bo]=ba;left-=1;moves+=1
            if left>0 and mode==1:   # nightly stream pick, one spot
                h=0
                for j in range(R):
                    if V[ro[j]]<V[ro[h]]:h=j
                occ=ro[h];hold=horizon(ro,R,val,grp,one);bg=0.;ba=-1
                for a in fa:
                    if own[a]!=0 or val[a,0]<=0 or se[a]<se[occ] or r[a]<r[occ]:continue
                    ro[h]=a;g=horizon(ro,R,val,grp,one)-hold
                    if g>bg:bg=g;ba=a
                ro[h]=occ
                if bg>=1.:own[occ]=0;own[ba]=1;ro[h]=ba;left-=1;moves+=1
        if mode>=2:
            while left>0 and moves<maxd+(3 if mode==3 else 0):
                base=horizon(ro,R,val,grp,w);need=tau*(max(1.,dl/left))**kap
                # shortlist: best by value on each of the days ahead
                mark=np.zeros(n,np.bool_)
                for g in range(2):
                    q=fa[(grp[fa]==g)&(own[fa]==0)]
                    for u in range(min(L,3)):
                        z=np.argsort(-val[q,u])[:5]
                        for c in z:
                            if val[q[c],u]>0:mark[q[c]]=True
                    z=np.argsort(-V[q])[:4]
                    for c in z:mark[q[c]]=True
                rk=np.zeros(R)   # 0 = my most valuable skater (rate x availability, averaged with season pts/gm)
                for j in range(R):
                    for z in range(R):
                        if V[ro[z]]+se[ro[z]]*.5>V[ro[j]]+se[ro[j]]*.5:rk[j]+=1
                asgood=np.zeros(R)
                for j in range(R):
                    o=ro[j]
                    for a in fa:
                        if own[a]==0 and grp[a]==grp[o] and se[a]>=se[o] and r[a]>=r[o]:asgood[j]+=1
                bg=0.;ba=-1;bo=-1
                for a in np.where(mark)[0]:
                    ka=max(0.,V[a]-rep[grp[a]])*G*uu
                    for j in range(R):
                        o=ro[j]
                        if guard==5.:
                            if (se[a]<se[o] or r[a]<r[o]) and asgood[j]<P[8]:continue
                        elif guard==6.:
                            if rk[j]<P[8] and (se[a]<se[o] or r[a]<r[o]):continue
                        elif guard==7.:   # only the lowest spots, and the add must still be as good
                            if rk[j]<P[8] or se[a]<se[o] or r[a]<r[o]:continue
                        elif guard==8.:   # only the lowest spots, freely
                            if rk[j]<P[8]:continue
                        elif guard<9 and (se[a]<se[o]-guard or r[a]<r[o]-guard):continue
                        ko=max(0.,V[o]-rep[grp[o]])*G*uu
                        if ko-ka>12:continue
                        ro[j]=a;g=horizon(ro,R,val,grp,w)-base+ka-ko;ro[j]=o
                        if g>bg:bg=g;ba=a;bo=j
                hg=0.;ha=-1;ho=-1
                if gmode==1:
                    for j in range(4):fillg(vals,j,mg[j],t,L,D,gv,gb,gh_,gl)
                    b0=gh(mg,vals,w);sv=np.empty(16);oo=np.argsort(glv[mg])
                    for a in np.where((go==0)&(gn[:,t]>=5))[0]:
                        if gv[a,t]<=0:continue
                        ka=max(0.,glv[a]-grep)*G*uu
                        for z in range(glow):
                            j=oo[z];o=mg[j]
                            if gmust>0 and (gs[a,t]<gs[o,t] or gb[a,t]<gb[o,t]):continue
                            ko=max(0.,glv[o]-grep)*G*uu
                            if ko-ka>12:continue
                            sv[:]=vals[j];fillg(vals,j,a,t,L,D,gv,gb,gh_,gl);g=gh(mg,vals,w)-b0+ka-ko;vals[j]=sv
                            if g>hg:hg=g;ha=a;ho=j
                if hg>bg and hg>=need*gk_on:
                    go[mg[ho]]=0;go[ha]=1;mg[ho]=ha;left-=1;gm+=1;moves+=1;continue
                if bg<need or ba<0:break
                own[ro[bo]]=0;own[ba]=1;ro[bo]=ba;left-=1;moves+=1
        # play
        v=np.zeros(20);g=np.zeros(20,np.int64);m=0;ids=np.empty(20,np.int64)
        for i in ro:
            if plays[i,t] and dr[i,t]:ids[m]=i;m+=1
        o=np.argsort(-r[ids[:m]]);f=q=ut=0;s=0.
        for c in o:
            i=ids[c]
            if grp[i]==0 and f<9:f+=1
            elif grp[i]==1 and q<5:q+=1
            elif ut==0:ut=1
            else:continue
            s+=pts[i,t]
        vv=np.array([gv[i,t] for i in mg]);o=np.argsort(-vv)[:2]
        for z_ in range(2):
            j=o[z_]
            if vv[j]>0:res[t,8+2*z_]=vv[j];res[t,9+2*z_]=gpt[mg[j],t]
        for j in o:
            if vv[j]>0:res[t,5]+=gpt[mg[j],t];res[t,7]+=gv[mg[j],t];res[t,6]+=1
        res[t,4]=gm
        res[t,0]=s;res[t,1]=moves-(gm if mode>=2 and gmode==1 else 0);res[t,2]=f+q+ut;x=0.
        for i in ro:x+=V[i]
        res[t,3]=x/R
    return res
DATA=Path(__file__).resolve().parent.parent/'data'/'replay'
Z={int(p.stem):dict(np.load(p)) for p in sorted(DATA.glob('*.npz'))}
S={s:{k:(v.astype(float) if v.dtype=='float32' else v) for k,v in z.items() if not k.startswith('g_')} for s,z in Z.items()}
Q={s:{k[2:]:v.astype(float) for k,v in z.items() if k.startswith('g_')} for s,z in Z.items()};GA=('gv','gp','gb','gs','gn','gh','gl')
def dealg(s,seat):
    q=Q[s];t=10;o=np.argsort(-(np.maximum(q['gb'][:,t],0)*q['gh'][:,t]));me=[o[seat],o[11-seat],o[12+seat//2],o[16+seat//2]];return np.array(me),np.array([i for i in o[:20] if i not in me][:12])
def deal(s,seat):
    x=S[s];g=x['gp'][:,0];la=np.where(np.isnan(x['last'][:,0]),.8*np.nan_to_num(x['seas'][:,0]),x['last'][:,0]);pr=np.where(x['ok'][:,0],(np.nan_to_num(x['seas'][:,0])*g+20*la)/(g+20),-1)
    me=[];ot=[]
    for gr,n in((0,11),(1,7)):
        o=[i for i in np.argsort(-pr) if x['grp'][i]==gr]
        for r in range(n):
            row=o[r*6:r*6+6];c=seat if r%2==0 else 5-seat;me.append(row[c]);ot+=[row[z] for z in range(6) if z!=c]
    return np.array(me),np.array(ot)
ARGS=('rate','seas','av','gp','grp','pts','dr','plays','ok','wd','dow')
def run_(*a):return run(*a)[:,:8]
def job(a):
    s,mode,P,seeds=a;x=S[s];acc=0
    for seat in range(6):
        me,ot=deal(s,seat);mg,og=dealg(s,seat)
        for sd in range(seeds):acc=acc+run_(mode,np.array(P,float),*[x[c] for c in ARGS],*[Q[s][c] for c in GA],me,ot,mg,og,sd*10+seat)
    acc=acc/(6*seeds);d=pd.DataFrame(acc,columns=['sk','sadds','games','qual','gadds','gpts','gst','gx']);d['wk']=x['wd'];w=d.groupby('wk').agg(sk=('sk','sum'),sadds=('sadds','sum'),games=('games','sum'),qual=('qual','mean'),gadds=('gadds','sum'),gpts=('gpts','sum'),gst=('gst','sum'),gx=('gx','sum'));w['pts']=w.sk+w.gpts;w['adds']=w.sadds+w.gadds;w=w[1:-1] if len(w)>3 else w;w['season']=s;return w.reset_index()
SE=list(S)
def table(jobs,seasons,seeds=2):
    J=[(s,m,P,seeds) for (n,m,P) in jobs for s in seasons]
    with ProcessPoolExecutor(4) as ex:R=list(ex.map(job,J))
    return {n:pd.concat(R[i*len(seasons):(i+1)*len(seasons)],ignore_index=True) for i,(n,_,_) in enumerate(jobs)}
BASE=(1,1,1,0,0,0,3,.65,0,0,0,0,1,.08)
sk={'strict':(0,0),'low3':(8,15)}
def P(r_,gm,gl=0,kap=0,riv=.65,rg=.08):return (5,.9,.8,kap,.1,sk[r_][0],3,riv,sk[r_][1],gm,gl,0,1,rg)
T=lambda gm,riv=.65,rg=.08:(1,1,1,0,0,0,3,riv,0,gm,0,0,1,rg)
J=[('today, all alerts followed',1,T(2)),('today, no goalie streams',1,T(0)),('joint',2,P('strict',1,2)),('joint, 3 skater spots free',2,P('low3',1,2)),('skaters only strict',2,P('strict',0)),
 ('today, all alerts followed, busy',1,T(2,2.,.5)),('joint, busy',2,P('strict',1,2,0,2.,.5))]
if __name__=='__main__':
    r=table(J,SE,3);rng=np.random.default_rng(0)
    def ci(e,B=4000):
        n=len(e);k=int(np.ceil(n/3));i=(rng.integers(0,n,(B,k))[:,:,None]+np.arange(3))%n;return np.percentile(e[i.reshape(B,-1)[:,:n]].mean(1),[2.5,97.5])
    for v in r.values():v['x']=v.sk+v.gx
    for a,b in(('joint','today, all alerts followed'),('joint','today, no goalie streams'),('joint','skaters only strict'),('joint, 3 skater spots free','joint'),('today, all alerts followed','today, no goalie streams'),('joint, busy','today, all alerts followed, busy')):
        s=r[a].season;print(f'{a} vs {b}')
        for nm,m in(('tune',s<=20242025),('FINAL',s>=20252026),('all',s>0)):
            e=(r[a].pts-r[b].pts)[m].to_numpy();x=(r[a].x-r[b].x)[m].to_numpy();c=ci(e);q=ci(x)
            print(f'   {nm:5s} {e.mean():+.1f} ({c[0]:.1f} to {c[1]:.1f}) | goalies at expected pts {x.mean():+.1f} ({q[0]:.1f} to {q[1]:.1f})',((r[a].pts-r[b].pts)[m]).groupby(s[m]).mean().round(1).to_dict(),((r[a].x-r[b].x)[m]).groupby(s[m]).mean().round(1).to_dict())
    print(pd.DataFrame({k:v[v.season>=20252026][['pts','sk','gpts','gx','gst','games','sadds','gadds']].mean().round(1) for k,v in r.items()}).T.to_string())
