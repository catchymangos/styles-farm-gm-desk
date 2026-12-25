import sys;sys.path.insert(0,'/tmp/m')
import numpy as np,pandas as pd,json,glob,unicodedata,re,warnings;warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from fmodel import pickup
from fmodel.cli import load_params
from fmodel.config import prev_season
P=load_params();SK=pickup._history()
def nn(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower();return re.sub('[^a-z]','',s)
def q(x):
    v=pd.to_numeric(x.astype(str).str.replace('EVEN','100').str.replace('+',''),errors='coerce');return np.where(v<0,-v/(100-v),100/(v+100))*np.where(v.isna(),np.nan,1)
def lam(p,line):   # Poisson mean with P(X>line)=p
    from math import exp
    k=np.floor(line).astype(int);lo,hi=np.full(len(p),1e-4),np.full(len(p),12.)
    for _ in range(40):
        m=(lo+hi)/2;t=np.exp(-m);c=t.copy()
        for i in range(1,int(k.max())+1): t=t*m/i;c=c+np.where(i<=k,t,0)
        up=(1-c)<p;lo=np.where(up,m,lo);hi=np.where(up,hi,m)
    return (lo+hi)/2
def market(col):
    p=pd.concat([pd.read_csv(f,dtype={'aid':str}) for f in glob.glob('/tmp/w/props_*.csv.gz')]);nm=json.load(open('/tmp/w/names.json'))
    p['pr']=q(p[col]);p=p[p.pr.notna()]
    T={'Total Points':'P','Total Assists':'A','Total Goals':'G','Total Shots on Goal':'S','Total Power Play Points':'PP','Total Blocked Shots':'B','Total Hits':'H'}
    M={'Points Milestones':'P','Assists Milestones':'A','Goals Milestones':'G','Shots on Goal Milestones':'S','Powerplay Points Milestones':'PP'}
    lc='line_open' if col=='open' else 'line'
    a=p[p.type.isin(T)].copy();a['s']=a.type.map(T);a['L']=pd.to_numeric(a[lc],errors='coerce');a=a[a.L.notna()&(a.L%1==.5)]
    a=a.sort_values(['prov','k']);dk=a.prov==100
    o=a.groupby(['prov','event','aid','s','L']).cumcount();a['side']=a.side.where(~dk,np.where(o==0,'over','under'))
    a=a[(~dk)|(o<2)];w=a.pivot_table(index=['date','event','aid','s','L'],columns='side',values='pr',aggfunc='median').reset_index()
    w['p']=w['over']/(w['over']+w['under'])
    b=p[p.type.isin(M)].copy();b['s']=b.type.map(M);b['L']=pd.to_numeric(b[lc].astype(str).str.rstrip('+'),errors='coerce')-.5
    b=b[b.L.notna()].groupby(['date','event','aid','s','L']).pr.median().reset_index();b['p']=b.pr/1.07
    z=pd.concat([w[w.p.notna()].assign(o=0),b.assign(o=1)]);z['d']=(z.p-.5).abs()
    z=z.sort_values(['o','d']).drop_duplicates(['event','aid','s']);z['lam']=lam(z.p.to_numpy(),z.L.to_numpy())
    m=z.pivot_table(index=['date','event','aid'],columns='s',values='lam').reset_index();m['key']=m.aid.map(lambda i:nn((nm.get(i) or [''])[0]));m['date']=pd.to_datetime(m.date.astype(str));return m
def sc(d,m):
    x=d.merge(m,on=['key','date'],how='inner')
    x['G']=x.G.fillna((x.P-x.A).clip(lower=0));x['A']=x.A.fillna((x.P-x.G).clip(lower=0));x=x[x.G.notna()&x.A.notna()].copy()
    pm=x.p_goals+x.p_assists;x['PPx']=x.p_ppPoints*((x.G+x.A)/pm.clip(lower=.05)).clip(.4,2.5);x['PPu']=x.get('PP').fillna(x.PPx) if 'PP' in x else x.PPx
    x['mk']=2*x.G+x.A+.5*x.PPu+.1*x.S.fillna(x.p_shots)+.1*x.p_hits+.5*x.p_blockedShots
    x['mdl_same']=2*x.p_goals+x.p_assists+.5*x.p_ppPoints+.1*x.p_shots+.1*x.p_hits+.5*x.p_blockedShots;return x
COEF=None
def one(a):
    d,s,c=a
    f=pickup.features(SK[(SK.season<=s)&(SK.season>=prev_season(s,4))],d,P);f=f.join(pickup.predict(f,c))
    g=SK[SK.date==d][['playerId','name','fpts','goals','assists','shots','ppPoints','hits','blockedShots','gameId']].set_index('playerId')
    return f[['grp','team','rate','avail_week','avail_ros','s0_fpts','gp','p_goals','p_assists','p_ppPoints','p_shots','p_hits','p_blockedShots']].join(g,how='inner').assign(date=d,season=s).reset_index(names='playerId')
if __name__=='__main__':
    import os;cp=pd.read_pickle('/tmp/w/cp.pkl')
    mk=market('open');mk.to_pickle('/tmp/w/mk_open.pkl');market('price').to_pickle('/tmp/w/mk_close.pkl')
    jobs=[]
    C={s:pickup.fit(cp[cp.season<s]) for s in (20232024,20242025,20252026,20262027)}
    for d in sorted(mk.date.unique()):
        d=pd.Timestamp(d);s=(d.year if d.month>8 else d.year-1);s=s*10000+s+1
        if (SK.date==d).any() and ((SK.season==s)&(SK.date<d)).sum()>400: jobs.append((d,s,C[s]))
    with ProcessPoolExecutor(4) as ex:d=pd.concat(ex.map(one,jobs,chunksize=6),ignore_index=True)
    d['key']=d.name.map(nn);d.to_pickle('/tmp/w/daily.pkl')
    print(len(jobs),len(d),'market rows',len(mk),'matched',len(sc(d,mk)))
