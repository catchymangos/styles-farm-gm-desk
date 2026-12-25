import warnings;warnings.filterwarnings('ignore')
import sys;sys.path.insert(0,'/tmp/w')
import numpy as np,pandas as pd,feats as FE,os
from fmodel import pickup
from fmodel.backtest import week_starts
sk=FE.sk[FE.sk.season>=20232024].copy()
o=[]
for y in (2023,2024,2025,2026):
    d=pd.read_csv(f'/tmp/mp/z{y}/shots_{y}.csv',usecols=['game_id','shooterPlayerId','xGoal','goal','isPlayoffGame','shotWasOnGoal'])
    d=d[d.isPlayoffGame==0].dropna(subset=['shooterPlayerId']);d['gameId']=y*1000000+d.game_id;d['playerId']=d.shooterPlayerId.astype(int)
    d['HDC']=(d.xGoal>=.2)*1.;d['HDxG']=d.xGoal*d.HDC;d['MDC']=((d.xGoal>=.08)&(d.xGoal<.2))*1.;d['HDG']=d.goal*d.HDC
    o.append(d.groupby(['playerId','gameId']).agg(ixG=('xGoal','sum'),uSh=('xGoal','size'),HDC=('HDC','sum'),HDxG=('HDxG','sum'),MDC=('MDC','sum'),HDG=('HDG','sum'),mpG=('goal','sum')).reset_index())
S=pd.concat(o);n0=len(sk);sk=sk.merge(S,on=['playerId','gameId'],how='left')
for c in ['ixG','uSh','HDC','HDxG','MDC','HDG','mpG']: sk[c]=sk[c].fillna(0)
print('goals check (NHL vs shot file)',sk.groupby('season')[['goals','mpG']].sum())
P=[]
for s in (20232024,20242025,20252026,20262027):
    f=f'raw/puckPossessions_{s}.pkl'
    if os.path.exists(f) and s>=20252026: P.append(pd.read_pickle(f)[['playerId','gameId','satPct','onIceShootingPct','goalsPct']])
sk=sk.merge(pd.concat(P),on=['playerId','gameId'],how='left')
D=pd.read_pickle('CK.pkl');out=[]
for s,wks in ((20232024,(8,12,16,20)),(20242025,(8,12,16,20)),(20252026,(8,12,16,20)),(20262027,(4,6,8))):
    c=pickup.fit(D[D.season<s]);ws=week_starts(FE.sk,s)
    for w in wks:
        a=sk[(sk.season==s)&(sk.date<ws[w])];b=sk[(sk.season==s)&(sk.date>=ws[w])]
        m=a.groupby('playerId')[['fpts','toi','evTimeOnIce','ppTimeOnIce','goals','assists','ppPoints','shots','hits','blockedShots','ixG','uSh','HDC','HDxG','MDC','satPct','onIceShootingPct']].mean()
        m['gp']=a.groupby('playerId').size();m['fin']=m.goals-m.ixG
        q=b.groupby('playerId').fpts.agg(['mean','count']);m['fut']=q['mean'];m['nf']=q['count']
        x=D[(D.season==s)&(D.week==w)].set_index('playerId');m['rate']=pickup.predict(x,c).rate;m['grp']=x.grp;m['pool']=x.pool
        m=m[(m.gp>=8)&(m.nf>=(20 if s<20262027 else 12))&m.rate.notna()&m.pool.fillna(False).astype(bool)];m['season']=s;m['week']=w;out.append(m.reset_index())
L=pd.concat(out,ignore_index=True)
for k in ('ixG','uSh','HDC','fpts'): L[k+'60']=L[k]/L.toi*3600
L['toi']/=60;L['ppTimeOnIce']/=60;L.to_pickle('L.pkl')
