import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
L=pd.read_pickle('L.pkl');X=['toi','ppTimeOnIce','uSh','ixG','hits','blockedShots']
def Z(d): return np.column_stack([np.ones(len(d))]+[d[c] for c in X])
r=[]
for s in (20242025,20252026,20262027):
  for g in 'FD':
    a=L[(L.season<s)&(L.grp==g)];b=L[(L.season==s)&(L.grp==g)].copy();c=np.linalg.lstsq(Z(a),a.fpts,rcond=None)[0]
    b['exp']=Z(b)@c;b['gap']=b.exp-b.fpts;r.append(b)
R=pd.concat(r)
for s,x in list(R.groupby('season')):
  for g,x in x.groupby('grp'):
    for lab,y in (('usage ahead of pts by .3+',x[x.gap>=.3]),('within .3',x[x.gap.abs()<.3]),('pts ahead by .3+',x[x.gap<=-.3])): 
        print(s,g,lab,'player-wks',len(y),'players',y.playerId.nunique(),'so far',round(y.fpts.mean(),2),'after',round(y.fut.mean(),2),'model said',round(y.rate.mean(),2))
