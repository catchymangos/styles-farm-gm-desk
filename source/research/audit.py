"""Independent audit of the projection model's predictive value.

1. Rest-of-season: at checkpoints in 2025-26 (weeks 3,6,10,15,20) predict each skater's pts/game over the
   rest of the season. Compare model vs season-to-date, last season, last 10, and a naive 50/50 blend of
   season-to-date and last season (a strong baseline people actually use).
2. Calibration: are projections biased by tier? (top players over-regressed?)
3. Decision value: for random same-position pairs, how often does each method rank the rest-of-season
   better player first, split by how far apart they are projected.
Players: 40+ GP in the season with 20+ games after the checkpoint. Only games before a checkpoint are used.
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from fmodel.data import load_seasons
from fmodel.cli import load_params, HISTORY
from fmodel.model import project_skaters, _norm_pos
from fmodel.backtest import week_starts

t = load_seasons(HISTORY); sk = t['skaters']; sk['grp'] = sk['pos'].map(_norm_pos)
params = load_params()
rng = np.random.default_rng(1)
out_rows = []
for season in [20252026, 20242025]:
    weeks = week_starts(sk, season)
    for wi in [2, 5, 9, 14, 19]:
        ws = weeks[wi]
        hist = sk[sk['date'] < ws]; fut = sk[(sk['date'] >= ws) & (sk['season'] == season)]
        proj = project_skaters(sk, ws, params).set_index('playerId')
        cur = hist[hist.season == season].groupby('playerId')['fpts'].agg(['mean', 'count'])
        prev = hist[hist.season == season - 10001].groupby('playerId')['fpts'].agg(['mean', 'count'])
        l10 = hist.sort_values('date').groupby('playerId').tail(10).groupby('playerId')['fpts'].mean()
        act = fut.groupby('playerId')['fpts'].agg(['mean', 'count'])
        d = pd.DataFrame({'actual': act['mean'], 'n_after': act['count']})
        d = d[d.n_after >= 20]
        d['grp'] = proj['grp'].reindex(d.index)
        d['model'] = proj['proj_fpg'].reindex(d.index)
        d['season_avg'] = cur['mean'].reindex(d.index); d['gp_cur'] = cur['count'].reindex(d.index)
        d['last_season'] = prev['mean'].reindex(d.index)
        d['last10'] = l10.reindex(d.index)
        d['blend'] = np.where(d.last_season.notna(), 0.5 * d.season_avg + 0.5 * d.last_season, d.season_avg)
        d = d.dropna(subset=['model', 'season_avg', 'grp'])
        d = d[d.gp_cur >= 3]
        d['last_season'] = d['last_season'].fillna(d['season_avg'])
        d['season'] = season; d['week'] = wi + 1
        out_rows.append(d)
D = pd.concat(out_rows)
M = ['model', 'season_avg', 'last_season', 'last10', 'blend']
D.to_pickle('/tmp/claude-0/audit.pkl')

def summary(d):
    r = {}
    for m in M:
        e = d[m] - d['actual']; w = d['n_after']
        r[m] = {'MAE': (e.abs() * w).sum() / w.sum(), 'corr': d[m].corr(d['actual']), 'bias': (e * w).sum() / w.sum()}
    return pd.DataFrame(r).T

pd.set_option('display.width', 200)
for (s, wk), d in D.groupby(['season', 'week']):
    print(f'\n== {s} checkpoint week {wk}: {len(d)} skaters'); print(summary(d).round(3).to_string())
print('\n== ALL checkpoints'); print(summary(D).round(3).to_string())

# calibration by model decile (2025-26 test season)
T = D[D.season == 20252026].copy()
T['dec'] = T.groupby('week')['model'].transform(lambda x: pd.qcut(x, 10, labels=False))
cal = T.groupby('dec').apply(lambda d: pd.Series({'model': d.model.mean(), 'actual': d.actual.mean(), 'season_avg': d.season_avg.mean(), 'blend': d.blend.mean(), 'n': len(d)}))
print('\n== Calibration by model decile, 2025-26'); print(cal.round(3).to_string())
# top 30 per checkpoint
top = T[T.groupby('week')['actual'].rank(ascending=False) <= 30]
print('\n== Actual top-30 per checkpoint: mean model vs actual', top[['model', 'season_avg', 'blend', 'actual']].mean().round(3).to_dict())

# pairwise decisions, same position, same checkpoint
res = []
for (s, wk, g), d in T.groupby(['season', 'week', 'grp']):
    if len(d) < 2: continue
    a = rng.choice(len(d), 3000); b = rng.choice(len(d), 3000); k = a != b
    A, B = d.iloc[a[k]], d.iloc[b[k]]
    truth = A.actual.to_numpy() > B.actual.to_numpy()
    gap = np.abs(A.actual.to_numpy() - B.actual.to_numpy())
    for m in M:
        res.append(pd.DataFrame({'m': m, 'ok': (A[m].to_numpy() > B[m].to_numpy()) == truth, 'gap': gap}))
R = pd.concat(res)
R['gapbin'] = pd.cut(R.gap, [0, 0.1, 0.25, 0.5, 5], labels=['<0.1', '0.1-0.25', '0.25-0.5', '>0.5'])
print('\n== Pick the better rest-of-season player (%), 2025-26, by true gap in pts/gm')
print((R.groupby(['m', 'gapbin'])['ok'].mean().unstack() * 100).round(1).to_string())
print((R.groupby('m')['ok'].mean() * 100).round(1).to_string())
