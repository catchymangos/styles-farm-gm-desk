"""Points the real lineup left on the table, Dec 5 to 21 2026: reports/planner-2026-12-22.md. One-off.

hist.pkl holds each published page's roster and slots, read from the git history of index.html.
"""
import pickle,sys,numpy as np,pandas as pd
from datetime import datetime,date,timedelta
from zoneinfo import ZoneInfo
et=ZoneInfo('America/Toronto')
H=pickle.load(open('/tmp/w/hist.pkl','rb'))
T='/tmp/m/data/tables/%s_20262027.csv.gz'
sk=pd.read_csv(T%'skaters');g=pd.read_csv(T%'goalies');g=g[g.gamesStarted>0]
P={(r.date[:10],int(r.playerId)):r.fpts for r in pd.concat([sk[['date','playerId','fpts']],pd.read_csv(T%'goalies')[['date','playerId','fpts']]]).itertuples()}
ST={(r.date[:10],int(r.playerId)) for r in g.itertuples()}
team={(r.date[:10],r.team) for r in sk.itertuples()}
espn=dict(zip([date(2026,11,30)+timedelta(i) for i in range(21)],[5.1,20.4,5.9,26,5.4,26.4,17,3.6,16.4,4.3,15.4,13.3,42.1,5,12.9,26.8,5.5,18.3,21.3,14.8,23.1]))
last={}
for o in H:
    t=datetime.fromtimestamp(o['ct'],et);r=o['roster']
    if r and datetime.fromisoformat(r).astimezone(et).date()!=t.date():continue
    if not r and t.hour<19:continue
    if t.hour<17:continue
    last[t.date()]=o
import unicodedata
nm=lambda x:''.join(c for c in unicodedata.normalize('NFKD',x) if c.isascii()).lower().replace('.','')
ID={nm(n):int(i) for f in(sk,pd.read_csv(T%'goalies')) for n,i in zip(f.name,f.playerId)}
rows=[];ev=[];miss=set()
for d,o in sorted(last.items()):
    k=str(d)
    if k>g.date.max()[:10]:continue
    M=o['mine']
    for r in M:
        r['pid']=ID.get(nm(r['name']))
        if not r['pid']:miss.add(r['name'])
        r['pts']=P.get((k,r['pid']),0.) if r['pid'] else 0.
        r['pl']=(k,r['pid']) in P if r['kind']!='G' else (k,r['pid']) in ST
        r['v']=(r['proj_fp_start'] if r['kind']=='G' else r['rate']) or 0.
    act=[r for r in M if r['slot'] not in('Bench','IR')];ben=[r for r in M if r['slot']=='Bench']
    got=sum(r['pts'] for r in act)
    def best(pool,key):
        s=sorted([r for r in pool if r['pl']],key=lambda r:-r[key]);G=[r for r in s if r['kind']=='G'][:2];S=[r for r in s if r['kind']!='G']
        F=[r for r in S if r['kind']=='F'][:9];D=[r for r in S if r['kind']=='D'][:5];u=[r for r in S if r not in F and r not in D][:1]
        return F+D+u,G
    bS,bG=best(act+ben,'v')
    aS=[r for r in act if r['kind']!='G' and r['pl']];aG=[r for r in act if r['kind']=='G' and r['pl']]
    e=lambda x:sum(r['v'] for r in x);a=lambda x:sum(r['pts'] for r in x)
    hS,hG=best(act+ben,'pts');hG=[r for r in hG if r['pts']>0]
    inn=[r for r in bS+bG if r['slot']=='Bench']
    idle=[r for r in act if not r['pl']]
    rows.append(dict(day=k,espn=espn.get(d),got=got,played=len(aS),could=len(bS),g=len(aG),gcould=len(bG),lostS=e(bS)-e(aS),lostG=e(bG)-e(aG),realS=a(bS)-a(aS),realG=a(bG)-a(aG),hind=a(hS)+a(hG)-got,
       scratched=sum((k,r['team']) in team for r in idle if r['kind']!='G'),fa=sum((k,r['team']) in team for r in idle if r['kind']=='G')))
    if inn:ev.append((k,'should have played: '+', '.join(f"{r['name']} {r['kind']} exp {r['v']:.1f} got {r['pts']:.1f}" for r in inn)+' | idle/less: '+', '.join(r['name'] for r in act if r not in bS+bG and (r['pl'] or r['kind']=='G' or (k,r['team']) in team))))
d=pd.DataFrame(rows);pd.set_option('display.width',220);print(d.round(1).to_string());print(d.drop(columns='day').sum().round(1).to_string())
for x in ev:print(x)
d.to_csv('/tmp/w/audit.csv',index=False)
print(miss)
