import sys;sys.path.insert(0,'/tmp/m')
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from fmodel.model import project_goalies,Params,log5
from fmodel.cli import load_params
T='/tmp/m/data/tables/';Y=(2023,2024,2025,2026)
rd=lambda k:pd.concat([pd.read_csv(T+f'{k}_{y}{y+1}.csv.gz',parse_dates=['date']) for y in Y],ignore_index=True)
gk,tm=rd('goalies'),rd('teams');P=load_params()
imp=lambda m:np.where(m<0,-m/(100-m),100/(m+100))
o=pd.read_csv('/tmp/w/game_odds_2023_2026.csv',parse_dates=['date'])
fix={'TB':'TBL','LA':'LAK','NJ':'NJD','SJ':'SJS','UTAH':'UTA'}
for c in ('home','away'):o[c]=o[c].replace(fix)
for a,h,v in (('close','home_ml','away_ml'),('open','home_ml_open','away_ml_open')):
    x,y=[pd.to_numeric(o[q].astype(str).str.replace('EVEN','100').str.replace('+','')if o[q].dtype==object else o[q],errors='coerce') for q in(h,v)]
    x,y=imp(x),imp(y);o['p_'+a]=x/(x+y)
o['p_open']=o.p_open.fillna(o.p_close)
lg=lambda p:np.log(p/(1-p))
teams=sorted(set(o.home)|set(o.away));ix={t:i for i,t in enumerate(teams)}
def day(d):
    pr=project_goalies(gk[gk.date>=d-pd.Timedelta(days=900)],tm,d,P)
    s=o[(o.date<d)&(o.date>=d-pd.Timedelta(days=45))]
    r=np.zeros(len(teams));home=.15
    if len(s)>40:
        A=np.zeros((len(s),len(teams)+1));k=np.arange(len(s));A[k,s.home.map(ix)]=1;A[k,s.away.map(ix)]=-1;A[:,-1]=1
        w=.5**((d-s.date).dt.days.to_numpy()/20);b=lg(s.p_close.to_numpy())
        R=np.eye(len(teams)+1)*.5;c=np.linalg.solve(A.T*w@A+R,A.T*w@b);r,home=c[:-1],c[-1]
    n=gk[(gk.date==d)&(gk.gamesStarted==1)][['playerId','team','opp','fpts','wins','season','date','gameId']]
    n=n.merge(pr[['playerId','proj_fp_start','fp_per_start_season','gs','sv_proj']],on='playerId',how='left')
    n['rt']=n.team.map(ix).map(lambda i:r[int(i)] if i==i else 0);n['ro']=n.opp.map(ix).map(lambda i:r[int(i)] if i==i else 0);n['hm_c']=home
    return n
if __name__=='__main__':
    ds=sorted(gk[gk.gamesStarted==1].date.unique());ds=[pd.Timestamp(d) for d in ds if (gk.date<d).sum()>300]
    with ProcessPoolExecutor(4) as ex: d=pd.concat(ex.map(day,ds,chunksize=8),ignore_index=True)
    a=o.assign(team=o.home,h=1,p=o.p_close,po=o.p_open);b=o.assign(team=o.away,h=0,p=1-o.p_close,po=1-o.p_open)
    d=d.merge(pd.concat([a,b])[['date','team','h','p','po','total']],on=['date','team'])
    d=d[d.proj_fp_start.notna()];d['mk']=1/(1+np.exp(-(d.rt-d.ro+np.where(d.h==1,1,-1)*d.hm_c)))
    d['season_avg']=d.fp_per_start_season.where(d.gs>0,d.fpts.mean())
    d.to_pickle('/tmp/w/g2.pkl')
    tr,te=d[d.season<=20242025],d[d.season>=20252026].copy()
    def fit(c):
        A=np.c_[np.ones(len(tr)),tr[c]];w=np.linalg.lstsq(A,tr.fpts,rcond=None)[0];print(c,w.round(2));return np.c_[np.ones(len(te)),te[c]]@w
    te['live']=te.proj_fp_start
    te['live+close']=fit(['proj_fp_start','p']);te['live+open']=fit(['proj_fp_start','po']);te['open only']=fit(['po'])
    te['live+market rating']=fit(['proj_fp_start','mk'])
    M=['season_avg','live','live+close','live+open','open only','live+market rating']
    for nm,x in (('both',te),('2025-26',te[te.season==20252026]),('2026-27',te[te.season==20262027])):
        N=[]
        for _,q in x.groupby('date'):
            f=q.fpts.to_numpy();i,j=np.triu_indices(len(q),1);k=f[i]!=f[j];i,j=i[k],j[k]
            N.append([len(i)]+[((v[i]-v[j])*(f[i]-f[j])>0).sum()+.5*(v[i]==v[j]).sum() for v in (q[m].to_numpy() for m in M)])
        N=np.array(N,float);S=N.sum(0);rng=np.random.default_rng(0)
        B=np.array([(lambda s:100*s[1:]/s[0])(N[rng.integers(0,len(N),len(N))].sum(0)) for _ in range(2000)])
        t=pd.DataFrame({'right%':100*S[1:]/S[0],'vs live':100*(S[1:]-S[2])/S[0]},index=M)
        t['lo'],t['hi']=np.percentile(B-B[:,[1]],[2.5,97.5],axis=0);t['corr']=[np.corrcoef(x[m],x.fpts)[0,1] for m in M]
        t['MAE']=[(x[m]-x.fpts).abs().mean() for m in M];print(nm,len(x));print(t.round(3))
    te['e']=te['live+open'];hi=te[(te.live-te.e).abs()>=0]
    print(te.groupby(pd.cut(te.e,[-9,0,.5,1,1.5,2,2.5,9])).agg(n=('fpts','size'),pred=('e','mean'),got=('fpts','mean'),live=('live','mean')).round(2))
