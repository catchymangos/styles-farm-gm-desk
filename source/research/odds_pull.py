import requests,json,sys,datetime as dt
from concurrent.futures import ThreadPoolExecutor as T
s=requests.Session(); s.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=16,max_retries=2))
C='https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl'
def day(d):
    try: e=s.get('https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates='+d,timeout=30).json()['events']
    except Exception: return ['ERR']
    return [(d,x['id'],{c['homeAway']:c['team']['abbreviation'] for c in x['competitions'][0]['competitors']}) for x in e if x['season']['type']==2]
def odds(x):
    d,i,t=x
    try: return dict(date=d,id=i,**t,odds=s.get(f'{C}/events/{i}/competitions/{i}/odds',timeout=30).json().get('items',[]))
    except Exception: return dict(date=d,id=i,err=1)
y=int(sys.argv[1]); a=dt.date(y,10,1); b=min(dt.date(y+1,4,20),dt.date(2026,12,21))
ds=[(a+dt.timedelta(k)).strftime('%Y%m%d') for k in range((b-a).days+1)]
with T(10) as ex:
    ev=[x for r in ex.map(day,ds) for x in r]; er=ev.count('ERR'); ev=[x for x in ev if x!='ERR']
    out=list(ex.map(odds,ev))
json.dump(out,open(f'/tmp/w/odds{y}.json','w'))
print(y,'games',len(out),'day errors',er,'odds errors',sum('err' in o for o in out),'with odds',sum(bool(o.get('odds')) for o in out))
