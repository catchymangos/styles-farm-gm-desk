import sys;sys.path.insert(0,'/tmp/w')
import numpy as np,pandas as pd
from props_build import sc
d=pd.read_pickle('daily.pkl');mo,mc=pd.read_pickle('mk_open.pkl'),pd.read_pickle('mk_close.pkl')
k=set(zip(d.key,d.date));h=mo[mo.P.notna()];print('rows with points line matched to a dressed skater',np.mean([(a,b) in k for a,b in zip(h.key,h.date)]))
x=sc(d,mo);c=sc(d,mc)[['playerId','date','mk']].rename(columns={'mk':'mkc'});x=x.merge(c,on=['playerId','date'],how='left').dropna(subset=['rate','mk']);x['mkc']=x.mkc.fillna(x.mk)
print(x.groupby('season').agg(n=('mk','size'),fpts=('fpts','mean'),rate=('rate','mean'),mk=('mk','mean'),days=('date','nunique')).round(2))
print('stat checks corr with actual: goals',np.corrcoef(x.G,x.goals)[0,1].round(3),'model',np.corrcoef(x.p_goals,x.goals)[0,1].round(3),'assists',np.corrcoef(x.A,x.assists)[0,1].round(3),'model',np.corrcoef(x.p_assists,x.assists)[0,1].round(3))
s=x[x.S.notna()];print('shots',np.corrcoef(s.S,s.shots)[0,1].round(3),'model',np.corrcoef(s.p_shots,s.shots)[0,1].round(3),len(s))
tr,te=x[x.season<=20242025],x[x.season>=20252026].copy()
def fit(cs):
    o=np.zeros(len(te))
    for g in 'FD':
        a,b=tr[tr.grp==g],(te.grp==g).to_numpy();w=np.linalg.lstsq(np.c_[np.ones(len(a)),a[cs]],a.fpts,rcond=None)[0];print(g,cs,w.round(2));o[b]=np.c_[np.ones(b.sum()),te.loc[b,cs]]@w
    return o
te['live']=te.rate;te['season avg']=te.s0_fpts;te['market open']=te.mk;te['blend open']=fit(['rate','mk']);te['blend close']=fit(['rate','mkc']);te['model refit']=fit(['rate'])
M=['season avg','live','model refit','market open','blend open','blend close']
def ev(t,lab,f=None):
    N=[]
    for _,q in t.groupby(['date']):
        r=np.zeros(1+len(M))
        for g in 'FD':
            z=q[q.grp==g];y=z.fpts.to_numpy();i,j=np.triu_indices(len(z),1);L=z.live.to_numpy();u=y[i]!=y[j]
            if f:u&=np.abs(L[i]-L[j])<f
            i,j=i[u],j[u];r+=[len(i)]+[((v[i]-v[j])*(y[i]-y[j])>0).sum()+.5*(v[i]==v[j]).sum() for v in (z[m].to_numpy() for m in M)]
        N.append(r)
    N=np.array(N,float);S=N.sum(0);rng=np.random.default_rng(0);B=np.array([(lambda s:100*s[1:]/s[0])(N[rng.integers(0,len(N),len(N))].sum(0)) for _ in range(1000)])
    o=pd.DataFrame({'right%':100*S[1:]/S[0],'vs live':100*(S[1:]-S[2])/S[0]},index=M);o['lo'],o['hi']=np.percentile(B-B[:,[1]],[2.5,97.5],axis=0)
    o['corr']=[np.corrcoef(t[m],t.fpts)[0,1] for m in M];o['MAE']=[(t[m]-t.fpts).abs().mean() for m in M];print('\n',lab,len(t),t.date.nunique(),'nights');print(o.round(3))
ev(te,'SAME NIGHT all');ev(te,'close calls: live gap <0.3',.3)
for s,z in te.groupby('season'):ev(z,s)
# longer horizon: does the recent market view add to the live forecast?
cp=pd.read_pickle('cp.pkl');cp=cp[cp.season>=20232024]
from fmodel import pickup
from fmodel.backtest import week_starts
from props_build import SK
al=pd.read_pickle('cp.pkl');P=[]
for s in sorted(cp.season.unique()):
    z=cp[(cp.season==s)&cp.pool];P.append(z.join(pickup.predict(z,pickup.fit(al[al.season<s]))))
z=pd.concat(P);ws={(s,i):w for s in cp.season.unique() for i,w in enumerate(week_starts(SK,s))};z['ws']=[ws[a,b] for a,b in zip(z.season,z.week)]
x['gap']=x.mk-x.rate
r=[]
for w,q in z.groupby('ws'):
    v=x[(x.date<w)&(x.date>=w-pd.Timedelta(days=14))].groupby('playerId').agg(gap=('gap','mean'),nm=('gap','size'));r.append(q.merge(v,left_on='playerId',right_index=True))
z=pd.concat(r);print('\nweekly rows with recent lines',z.groupby('season').size().to_dict())
from fmodel.picktest import pair_scores
for sfx,least in (('week',1),('ros',10)):
    y=z[z[f'n_{sfx}']>0].copy();y=y[y[f'g_{sfx}']>=least];y['res']=y[f'pts_{sfx}']/y[f'n_{sfx}']-y.rate;y['gg']=y.gap*y.nm/(y.nm+3)
    a=y[y.season<=20242025];co={g:np.linalg.lstsq(np.c_[np.ones((a.grp==g).sum()),a.loc[a.grp==g,'gg']],a.loc[a.grp==g,'res'],rcond=None)[0] for g in 'FD'};print(sfx,{g:v.round(2) for g,v in co.items()})
    t=z[(z.season>=20252026)&(z[f'g_{sfx}']>=least)].copy();t['gg']=t.gap*t.nm/(t.nm+3);G=t[f'g_{sfx}']*t[f'avail_{sfx}']
    t['live']=t.rate*G;t['with lines']=(t.rate+[co[g][0]+co[g][1]*v for g,v in zip(t.grp,t.gg)])*G;t['season avg']=t.s0_fpts*G
    print(pair_scores(t,['season avg','live','with lines'],f'pts_{sfx}','live').round(2).to_string())
