import json,requests,sys,csv,gzip
from concurrent.futures import ThreadPoolExecutor as T
C='https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl'
s=requests.Session(); s.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=8,max_retries=2))
KEEP={'Total Points','Total Assists','Total Goals','Total Shots on Goal','Total Power Play Points','Total Saves','Total Blocked Shots','Total Hits','Anytime Goalscorer','Points Milestones','Assists Milestones','Goals Milestones','Shots on Goal Milestones','Powerplay Points Milestones','Goalkeeper Saves Milestones'}
y,a,b=int(sys.argv[1]),sys.argv[2],sys.argv[3]
G=[g for g in json.load(open(f'/tmp/w/odds{y}.json')) if a<=g['date']<=b]
def f(g):
    out=[]
    for p in [o['provider']['id'] for o in g.get('odds',[]) if o['provider']['id'] in('58','100')]:
        try: it=s.get(f"{C}/events/{g['id']}/competitions/{g['id']}/odds/{p}/propBets?limit=1000",timeout=40)
        except Exception: out.append('ERR');continue
        if it.status_code!=200: continue
        for k,z in enumerate(it.json().get('items',[])):
            if z['type']['name'] not in KEEP or 'athlete' not in z: continue
            c=z.get('current') or {};side='over' if 'over' in c else 'under' if 'under' in c else ''
            am=z['odds'].get('american',{});t=z['odds'].get('total',{})
            out.append([g['date'],g['id'],p,k,z['athlete']['$ref'].split('/athletes/')[1].split('?')[0],z['type']['name'],side,am.get('value'),am.get('open'),t.get('value'),t.get('open'),z.get('lastUpdated')])
    return out
with T(7) as ex: R=[r for x in ex.map(f,G) for r in x]
e=R.count('ERR');R=[r for r in R if r!='ERR']
fh=gzip.open(f'/tmp/w/props_{y}_{a}.csv.gz','wt',newline='');w=csv.writer(fh);w.writerow('date event prov k aid type side price open line line_open upd'.split());w.writerows(R);fh.close()
print(y,a,'games',len(G),'with props',len({r[1] for r in R}),'rows',len(R),'errors',e)
