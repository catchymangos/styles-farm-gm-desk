import numpy as np,pandas as pd,sys
L=pd.read_pickle('/tmp/w/L.pkl')
M=[('fpts','fantasy pts/gm so far'),('toi','ice time'),('ppTimeOnIce','PP time'),('shots','shots on goal'),('uSh','unblocked attempts'),('ixG','expected goals'),('HDC','high-danger chances'),('HDxG','high-danger xG'),('MDC','medium-danger chances'),('satPct','on-ice shot share'),('onIceShootingPct','on-ice sh% (luck)'),('fin','goals minus xG'),('goals','goals'),('assists','assists'),('hits','hits'),('blockedShots','blocks')]
def dm(x,c,by): return x[c]-x.groupby(by)[c].transform('mean')
def tab(x):
    x=x.copy();by=['season','week']
    r=[]
    ids=x.playerId.astype(str)+x.season.astype(str);u,inv=np.unique(ids,return_inverse=True);rng=np.random.default_rng(0);W=rng.multinomial(len(u),np.ones(len(u))/len(u),400)[:,inv]
    f=dm(x,'fpts',by);y=dm(x,'fut',by);R=dm(x,'rate',by)
    def co(a,b,w): 
        am=(w*a).sum(-1,keepdims=True)/w.sum(-1,keepdims=True);bm=(w*b).sum(-1,keepdims=True)/w.sum(-1,keepdims=True)
        return (w*(a-am)*(b-bm)).sum(-1)/np.sqrt((w*(a-am)**2).sum(-1)*(w*(b-bm)**2).sum(-1))
    def res(z,X): X=np.column_stack([np.ones(len(z))]+X);return z-X@np.linalg.lstsq(X,z,rcond=None)[0]
    one=np.ones((1,len(x)))
    for c,n in M:
        if x[c].isna().all(): continue
        z=dm(x,c,by).fillna(0).to_numpy();F=f.to_numpy();Y=y.to_numpy();G=R.to_numpy();sd=z.std()
        a=co(z,F,one)[0];b=co(z,Y,one)[0];row=[n,a,b]
        for ctl in ([F],[G]):
            if c=='fpts' and ctl[0] is F: row+=[np.nan]*3;continue
            zr=res(z,ctl);yr=res(Y,ctl);q=co(zr,yr,W.astype(float));beta=(zr*yr).sum()/(zr**2).sum()*sd
            row+=[beta,*(np.percentile(q,[2.5,97.5]))]
        r.append(row)
    return pd.DataFrame(r,columns=['stat','r_now','r_future','per1SD_beyond_pts','lo_r','hi_r','per1SD_beyond_model','lo_r2','hi_r2']).round(2)
if __name__=='__main__':
    for g in 'FD':
        for lab,x in (('23-24+24-25',L[L.season<20252026]),('LAST 25-26',L[L.season==20252026]),('THIS 26-27',L[L.season==20262027])):
            x=x[x.grp==g];print(g,lab,x.groupby('season').playerId.nunique().to_dict(),len(x));print(tab(x).to_string())
