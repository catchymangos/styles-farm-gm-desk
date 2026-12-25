"""Single-night pick accuracy: stack fitted on 2024-25 only, tested on 2025-26 games.
For same-position pairs who both played the same night, how often does the higher projection score more?"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from fmodel.data import load_seasons
from fmodel.cli import load_params, HISTORY
from fmodel.model import project_skaters, _norm_pos
from fmodel.stack import checkpoints, fit, apply
from fmodel.backtest import week_starts
t = load_seasons(HISTORY); sk = t['skaters']; sk['grp'] = sk['pos'].map(_norm_pos)
params = load_params()
coefs = fit(checkpoints(sk, params, 20242025, every=2))
S = 20252026; weeks = week_starts(sk, S)
rng = np.random.default_rng(0); rows = []
for wi in range(2, len(weeks) - 1):
    ws, we = weeks[wi], weeks[wi + 1]
    hist = sk[sk.date < ws]
    proj = project_skaters(sk, ws, params).set_index('playerId')
    cur = hist[hist.season == S].groupby('playerId')['fpts'].agg(['mean', 'count'])
    prev = hist[hist.season == S - 10001].groupby('playerId')['fpts'].agg(['mean', 'count'])
    d = pd.DataFrame({'model': proj.proj_fpg, 'grp': proj.grp})
    d['season_avg'] = cur['mean'].reindex(d.index); d['gp'] = cur['count'].reindex(d.index)
    d['last_season'] = prev['mean'].reindex(d.index); d['gp_prev'] = prev['count'].reindex(d.index).fillna(0)
    d = d.dropna(subset=['model', 'season_avg']); d = d[d.gp >= 5]
    d['stack'] = apply(d, coefs)
    g = sk[(sk.date >= ws) & (sk.date < we) & (sk.season == S)].join(d[['stack', 'model', 'season_avg', 'gp']], on='playerId', how='inner')
    g = g[(g['stack'] > 1.0) & (g['stack'] < 2.6)]  # fantasy-relevant range, like today's players
    for (dt, grp), x in g.groupby(['date', 'grp']):
        if len(x) < 2: continue
        n = min(len(x) * 3, 200)
        i = rng.integers(0, len(x), n); j = rng.integers(0, len(x), n); k = i != j
        a, b = x.iloc[i[k]], x.iloc[j[k]]
        rows.append(pd.DataFrame({'grp': grp, 'gap': a['stack'].values - b['stack'].values,
            'sgap': a.season_avg.values - b.season_avg.values,
            'diff': a.fpts.values - b.fpts.values}))
P = pd.concat(rows); P = P[P.gap > 0]
P['win'] = np.where(P['diff'] > 0, 1.0, np.where(P['diff'] == 0, 0.5, 0.0))
P['bucket'] = pd.cut(P.gap, [0, 0.1, 0.2, 0.3, 0.4, 0.6, 2])
print('pairs', len(P))
print(P.groupby(['grp', 'bucket'], observed=True).agg(n=('win', 'size'), pick_right=('win', 'mean'), mean_edge=('diff', 'mean')).round(3).to_string())
# model vs season disagree (model says A, season says B)
dis = P[P.sgap < -0.2]
dis['bucket2'] = pd.cut(dis.gap, [0, 0.2, 0.4, 2])
print('\nmodel and season average disagree by >0.2 (model higher on A, season higher on B):')
print(dis.groupby(['grp', 'bucket2'], observed=True).agg(n=('win', 'size'), pick_right=('win', 'mean'), mean_edge=('diff', 'mean')).round(3).to_string())
P.to_pickle('/tmp/claude-0/night_pairs.pkl')
