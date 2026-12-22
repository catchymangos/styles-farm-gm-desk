import pandas as pd,glob,requests,json
from concurrent.futures import ThreadPoolExecutor as T
p=pd.concat([pd.read_csv(f,dtype={'aid':str,'price':str,'open':str,'line':str,'line_open':str}) for f in glob.glob('/tmp/w/props_*.csv.gz')])
ids=sorted(p.aid.unique());s=requests.Session()
def f(a):
    try:
        r=s.get(f'https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/athletes/{a}',timeout=30).json();return a,(r.get('displayName'),(r.get('position') or {}).get('abbreviation'))
    except Exception as e: return a,None
with T(12) as ex:n=dict(ex.map(f,ids))
json.dump(n,open('/tmp/w/names.json','w'));print(len(ids),sum(v is None or v[0] is None for v in n.values()))
print(p.groupby(['prov','type']).size().unstack(0));print(p.side.isna().groupby(p.prov).mean())
# DK side by order: compare 1st listed 0.5 points price to the 1+ milestone price
d=p[p.prov==100];t=d[(d.type=='Total Points')&(d.line=='0.5')].sort_values('k').groupby(['event','aid']).price.agg(list)
m=d[(d.type=='Points Milestones')&(d.line=='1+')].groupby(['event','aid']).price.first();j=t.to_frame('t').join(m,how='inner');j=j[j.t.map(len)==2]
q=lambda x:(lambda v:-v/(100-v) if v<0 else 100/(v+100))(float(x.replace('EVEN','100').replace('+','')))
a=j.apply(lambda r:abs(q(r.t[0])-q(r.price))<abs(q(r.t[1])-q(r.price)),axis=1);print('DK first=over',a.mean(),len(j))
t=d[d.type=='Total Shots on Goal'].sort_values('k').groupby(['event','aid']).agg(p=('price',list),l=('line','first'));m=d[d.type=='Shots on Goal Milestones'].assign(L=lambda x:x.line.str.rstrip('+').astype(float)-.5)
j=t[t.p.map(len)==2].reset_index().assign(L=lambda x:x.l.astype(float)).merge(m[['event','aid','L','price']],on=['event','aid','L']);a=j.apply(lambda r:abs(q(r.p[0])-q(r.price))<abs(q(r.p[1])-q(r.price)),axis=1);print('DK shots first=over',a.mean(),len(j))
