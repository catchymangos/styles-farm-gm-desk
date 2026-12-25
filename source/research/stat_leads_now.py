import warnings;warnings.filterwarnings('ignore')
import sys;sys.path.insert(0,'dashboard')
import numpy as np,pandas as pd,json,feats as FE
from fmodel.players import norm
exec(open('buy.py').read().split('r=[]')[0])
sk=FE.sk[FE.sk.season==20262027].copy()
d=pd.read_csv('/tmp/mp/z2026/shots_2026.csv',usecols=['game_id','shooterPlayerId','xGoal','isPlayoffGame']).dropna(subset=['shooterPlayerId']);d['gameId']=2026000000+d.game_id;d['playerId']=d.shooterPlayerId.astype(int)
g=d.groupby(['playerId','gameId']).agg(ixG=('xGoal','sum'),uSh=('xGoal','size')).reset_index()
sk=sk.merge(g,on=['playerId','gameId'],how='left').fillna({'ixG':0,'uSh':0});print(sk.date.max(),d.game_id.max())
m=sk.groupby('playerId')[['fpts','toi','ppTimeOnIce','uSh','ixG','goals','shots','hits','blockedShots']].mean();m['gp']=sk.groupby('playerId').size();m['G']=sk.groupby('playerId').goals.sum();m['xG']=sk.groupby('playerId').ixG.sum()
l=sk.sort_values('date').groupby('playerId').tail(10).groupby('playerId')[['fpts','toi','ppTimeOnIce']].mean();m['l10']=l.fpts;m['toi10']=l.toi/60;m['pp10']=l.ppTimeOnIce/60
m['toi']/=60;m['ppTimeOnIce']/=60;m['grp']=sk.groupby('playerId').grp.last();m['name']=sk.groupby('playerId')['name'].last();m['team']=sk.groupby('playerId').team.last()
for gg in 'FD':
    a=L[L.grp==gg];k=m.grp==gg;m.loc[k,'exp']=Z(m[k])@np.linalg.lstsq(Z(a),a.fpts,rcond=None)[0]
m['gap']=m.exp-m.fpts
J=json.load(open('dashboard/data.json'));st={}
for r in J['free_agents']: st[norm(r['name'])]=('FA '+(r.get('state') or ''),r)
for r in J['search']['league']: st[norm(r['name'])]=('other '+str(r.get('owner') or r.get('fteam') or ''),r)
for r in J['mine']: st[norm(r['name'])]=('MINE',r)
m['st']=[st.get(norm(n),('?',{}))[0] for n in m.name];rr=[st.get(norm(n),('?',{}))[1] for n in m.name]
m['rate']=[r.get('rate') for r in rr];m['espn']=[r.get('espn_ppg') for r in rr];m['inj']=[r.get('injury') for r in rr];m['call']=[(J['search']['recs'].get(r.get('name')) or {}).get('verdict') if r else '' for r in rr]
print(list(J['search']['league'][0].keys()));pd.options.display.width=250
q=m[m.gp>=15].drop(columns=['hits','blockedShots','goals','shots']).round(2)
print('FA buys');print(q[q.st.str.startswith('FA')&(q.gap>=.2)].sort_values('rate',ascending=False).head(14).to_string())
print('other buys');print(q[q.st.str.startswith('other')&(q.gap>=.25)].sort_values('rate',ascending=False).head(12).to_string())
print('mine');print(q[q.st=='MINE'].sort_values('gap').to_string())
print(q[q.name.isin(['Zach Benson','Adrian Kempe','J.T. Miller','Adam Fantilli','Dylan Guenther'])].to_string())
