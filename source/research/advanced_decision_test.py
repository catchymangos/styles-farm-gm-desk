"""Do advanced stats help the actual add/drop DECISIONS? (2027-01-01)

Earlier tests asked whether they pick the better of two skaters more often. This one lets them change the model's pts/gm,
replays whole seasons of weekly plans with the changed numbers, and counts fantasy points.
Weights come from other seasons only (2025-26 and 2026-27 use 2022-23 to 2024-25). 'perfect' uses the pts/gm each
skater really went on to score: the most any stat could ever be worth here.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gm_plan_replay as m
SHARED = Path('/mnt/project-files/fantasy-model/data')
ROOT = Path(__file__).resolve().parent.parent / 'data'

def frame(s):
    x = m.S[s]; sk = pd.read_csv(ROOT/'tables'/f'skaters_{s}.csv.gz', parse_dates=['date']); a = pd.read_csv(SHARED/'advanced'/f'onice_{s}.csv.gz')
    i = int(np.argmax(x['gp'][:, -1])); D = len(x['dow']); me = sk[sk.playerId == x['ids'][i]]
    def miss(o):                                                   # which Monday is day 0
        d = (me.date - sk.date.min()).dt.days.to_numpy() + o; q = (d >= 0) & (d < D); return np.abs(x['pts'][i][d[q]] - me.fpts.to_numpy()[q]).mean()
    o = min(range(-30, 31), key=miss); assert miss(o) < .01, 'dates do not line up'
    d0 = sk.date.min() - pd.Timedelta(days=o)
    a = a.merge(sk[['gameId','playerId','date','fpts','toi','shots','goals','assists']], on=['gameId','playerId'])
    a['day'] = (a.date - d0).dt.days
    a = a[(a.day >= 0) & (a.day < D)]
    a['luck'] = a.gf - a.xgf + a.ppg - a.ppxg                      # goals beyond expected while he was on the ice
    a['share'] = a.pp / a.t_pp.clip(lower=1); a['evx'] = a.xgf; a['hd'] = a.hdf
    F = ['luck','share','evx','hd','ppxg','axg','xga','att','sh','ev']
    col = {int(p): k for k, p in enumerate(x['ids'])}; a['k'] = a.playerId.map(col); a = a.dropna(subset=['k']).sort_values('day'); a['k'] = a.k.astype(int)
    W = x['rate'].shape[1]; n = len(x['ids']); X = np.full((n, W, 2*len(F)), np.nan); y = np.full((n, W), np.nan); fut = np.zeros((n, W))
    first = [np.where(x['wd'] == w)[0][0] for w in range(W)]
    for w in range(1, W):
        past = a[a.day < first[w]]; g = past.groupby('k')[F].mean(); r = past.groupby('k').tail(12).groupby('k')[F].mean(); c = past.groupby('k').size()
        g = g[c >= 8]; X[g.index, w, :len(F)] = g; X[g.index, w, len(F):] = r.loc[g.index]
        dr = x['dr'][:, first[w]:]; nf = dr.sum(1); fut[:, w] = nf; y[:, w] = np.where(nf >= 5, (x['pts'][:, first[w]:]*dr).sum(1)/np.maximum(nf, 1), np.nan)
    return X, y, fut

def fit(fr, seasons, grp):
    A, B, C = [], [], []
    for s in seasons:
        X, y, f = fr[s]; x = m.S[s]; g = x['grp'] == grp; r = x['rate'][g]
        ok = ~np.isnan(X[g]).any(2) & ~np.isnan(y[g]) & (f[g] >= 10) & (r >= (1.4 if grp == 0 else 1.2))
        Z = np.concatenate([X[g], r[:, :, None]], 2)
        A.append(Z[ok]); B.append((y[g] - r)[ok]); C.append(np.minimum(f[g], 30)[ok])
    A, B, C = np.vstack(A), np.concatenate(B), np.concatenate(C); mu, sd = A.mean(0), A.std(0); Z = (A - mu)/sd; b0 = np.average(B, weights=C)
    w = np.linalg.solve(Z.T @ (Z*C[:, None]) + 3000*C.mean()*.3*np.eye(Z.shape[1]), Z.T @ (C*(B - b0))); return mu, sd, w, b0

if __name__ == '__main__':
    fr = {s: frame(s) for s in m.SE}; base = {s: m.S[s]['rate'].copy() for s in m.SE}; adv, perf = {}, {}
    for s in m.SE:
        tr = [q for q in m.SE[:3] if q != s]; X, y, f = fr[s]; r = base[s]; out = r.copy()
        for g in (0, 1):
            mu, sd, w, b0 = fit(fr, tr, g); k = m.S[s]['grp'] == g
            out[k] = r[k] + np.nan_to_num(((np.concatenate([X[k], r[k][:, :, None]], 2) - mu)/sd).clip(-4, 4) @ w + b0)
        adv[s] = out; perf[s] = np.where(np.isnan(y), r, y)
        ok = ~np.isnan(X).any(2) & (f >= 10) & (r > 1.4)
        print(s, 'error of pts/gm: model', round(float(np.sqrt(np.mean((y-r)[ok]**2))), 4), 'with advanced', round(float(np.sqrt(np.mean((y-out)[ok]**2))), 4), 'typical change', round(float(np.abs(out-r)[ok].mean()), 3))
    P = m.PL(tau=.3, g2=.2, uu=.03, hurt=m.HURT, core=15); R = {}
    for name, src in (('model', base), ('with advanced', adv), ('perfect', perf)):
        for s in m.SE: m.S[s]['rate'] = src[s]
        R[name] = m.table([(name, 2, P, 'fixed', 3)], m.SE, 4)[name]
    for name in ('with advanced', 'perfect'):
        e = m.weekly(R[name]) - m.weekly(R['model'])
        for lab, q in (('2022-25', e[e.index.get_level_values(0) <= 20242025]), ('2025-27', e[e.index.get_level_values(0) >= 20252026])):
            c = m.ci(q); print(f'{name:14s} {lab} {q.mean():+.2f} pts a week ({c[0]:.1f} to {c[1]:.1f})', q.groupby(level=0).mean().round(1).to_dict())
