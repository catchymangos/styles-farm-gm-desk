import pandas as pd, json, glob, unicodedata, re
def norm(s): s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z]','',s)
D={y:pd.read_csv(f'/tmp/mp/sk_{y}.csv') for y in [2023,2024,2025,2026]}
def cols(df,sit='all'):
    x=df[df.situation==sit].copy()
    return x.groupby('playerId').agg(name=('name','first'),team=('team','last'),pos=('position','first'),gp=('games_played','sum'),toi=('icetime','sum'),
        G=('I_F_goals','sum'),SOG=('I_F_shotsOnGoal','sum'),xG=('I_F_xGoals','sum'),HD=('I_F_highDangerShots','sum'),UA=('I_F_unblockedShotAttempts','sum'),
        A1=('I_F_primaryAssists','sum'),A2=('I_F_secondaryAssists','sum'),HIT=('I_F_hits','sum'),BLK=('shotsBlockedByPlayer','sum'))
cur=cols(D[2026]); base=cols(pd.concat([D[2023],D[2024],D[2025]]))
pp=D[2026][D[2026].situation=='5on4'].groupby('playerId').agg(ppG=('I_F_goals','sum'),ppA=('I_F_primaryAssists','sum'),ppA2=('I_F_secondaryAssists','sum'),pptoi=('icetime','sum'))
ppb=pd.concat([D[y][D[y].situation=='5on4'] for y in [2023,2024,2025]]).groupby('playerId').agg(pptoi_b=('icetime','sum'))
b_gp=pd.concat([D[y][D[y].situation=='all'] for y in [2023,2024,2025]]).groupby('playerId').games_played.sum().rename('gp_b')
m=cur.join(base,rsuffix='_b',how='inner').join(pp).join(ppb)
m=m[(m.SOG>=35)&(m.SOG_b>=120)&(m.pos!='D')|((m.pos=='D')&(m.SOG>=35)&(m.SOG_b>=120))]
m['sh']=m.G/m.SOG; m['sh_b']=m.G_b/m.SOG_b
m['xsh']=m.xG/m.SOG; m['xsh_b']=m.xG_b/m.SOG_b
m['hd']=m.HD/m.UA; m['hd_b']=m.HD_b/m.UA_b
m['dsh']=m.sh-m.sh_b; m['dxsh']=m.xsh-m.xsh_b
m['explained']=m.dxsh/m.dsh
m['GmxG']=m.G-m.xG
m['toi_g']=m.toi/m.gp/60; m['toi_gb']=m.toi_b/m.gp_b/60
m['pptoi_g']=m.pptoi/m.gp/60; m['pptoi_gb']=m.pptoi_b.fillna(0)/m.gp_b/60
m['sog_g']=m.SOG/m.gp; m['sog_gb']=m.SOG_b/m.gp_b
ppp=(m.ppG+m.ppA+m.ppA2).fillna(0)
m['fpg']=(2*m.G+m.A1+m.A2+0.5*ppp+0.1*m.SOG+0.1*m.HIT+0.5*m.BLK)/m.gp
# availability
fa={}
for f in glob.glob('/root/work/fantasy-model/dashboard/espn/scan/fa_*.json'):
    for p in json.load(open(f))['data']['freeAgents']: fa[norm(p['name'])]=(p.get('percentOwned'),p.get('pointsPerGame'),p.get('stats',{}).get('GP'))
mine={norm(p['name']) for p in json.load(open('/root/work/fantasy-model/dashboard/espn/scan/roster.json'))['data']['roster']}
o=json.load(open('/root/work/fantasy-model/dashboard/espn/league/others.json'))
own={}
for t,v in o['teams'].items():
    for r in v['skaters']: own[norm(r[0])]=t
def st(n):
    k=norm(n)
    if k in mine: return 'MINE'
    if k in own: return 'taken:'+own[k][:14]
    if k in fa: return f"FA {fa[k][0]:.0f}%"
    return 'not in pulls'
m['league']=m.name.map(st)
m['espn_ppg']=m.name.map(lambda n: fa.get(norm(n),(None,None,None))[1])
m.to_pickle('/tmp/sh/m.pkl')
c=m[(m.dsh>=0.04)&(m.dxsh>=0.015)&(m.SOG>=40)].copy()
c['score']=c.dxsh/0.01  # pct pts of xsh gain
c=c.sort_values('dxsh',ascending=False)
pd.set_option('display.width',250)
print(c[['name','team','pos','gp','G','SOG','sh','sh_b','xsh','xsh_b','hd','hd_b','GmxG','toi_g','toi_gb','pptoi_g','pptoi_gb','sog_g','sog_gb','fpg','league']].round(3).to_string())
