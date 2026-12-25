"""Learned (dynamic) re-weighting. Every week of a season is a checkpoint; target = rest-of-season pts/gm.
Weights on [model, season-to-date, last season] are learned separately for each games-played band and
for players with/without a real last season, so trust shifts toward this season as evidence accumulates
(and where it has historically been predictive). Fit on 2024-25, test on 2025-26."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from fmodel.data import load_seasons
from fmodel.cli import load_params, HISTORY
from fmodel.model import project_skaters, _norm_pos
from fmodel.backtest import week_starts

def checkpoints(sk, params, season, every=1):
    rows = []
    weeks = week_starts(sk, season)
    for wi in range(1, len(weeks) - 3, every):
        ws = weeks[wi]
        hist = sk[sk['date'] < ws]; fut = sk[(sk['date'] >= ws) & (sk['season'] == season)]
        proj = project_skaters(sk, ws, params).set_index('playerId')
        cur = hist[hist.season == season].groupby('playerId')['fpts'].agg(['mean', 'count'])
        prev = hist[hist.season == season - 10001].groupby('playerId')['fpts'].agg(['mean', 'count'])
        act = fut.groupby('playerId')['fpts'].agg(['mean', 'count'])
        d = pd.DataFrame({'actual': act['mean'], 'n_after': act['count']}); d = d[d.n_after >= 10]
        d['model'] = proj['proj_fpg'].reindex(d.index)
        d['season_avg'] = cur['mean'].reindex(d.index); d['gp'] = cur['count'].reindex(d.index)
        d['last_season'] = prev['mean'].reindex(d.index); d['gp_prev'] = prev['count'].reindex(d.index).fillna(0)
        d = d.dropna(subset=['model', 'season_avg']); d = d[d.gp >= 1]
        d['week'] = wi + 1; d['season'] = season
        rows.append(d)
    return pd.concat(rows)

BANDS = [1, 5, 10, 20, 35, 60, 200]
def band(gp): return np.digitize(gp, BANDS) - 1

def design(d):
    has_prev = (d.gp_prev >= 20).astype(float)
    last = d.last_season.where(d.gp_prev >= 20, d.model)
    return np.column_stack([np.ones(len(d)), d.model, d.season_avg, last * has_prev, has_prev])

def fit(d):
    coefs = {}
    for b in range(len(BANDS) - 1):
        s = d[band(d.gp) == b]
        if len(s) < 50: continue
        X = design(s); w = s.n_after.to_numpy()
        lam = 1.0  # light ridge toward "model only" so thin bands stay sane
        prior = np.array([0, 1, 0, 0, 0.0])
        A = X.T @ (X * w[:, None]) + lam * len(s) * 0.001 * np.eye(5)
        y = s.actual.to_numpy()
        c = np.linalg.solve(A, X.T @ (w * y) + lam * len(s) * 0.001 * prior)
        coefs[b] = c.tolist()
    return coefs

def apply(d, coefs):
    X = design(d); b = band(d.gp)
    out = d.model.to_numpy().copy()
    for k, c in coefs.items():
        m = b == k; out[m] = X[m] @ np.array(c)
    return out

if __name__ == '__main__':
    t = load_seasons(HISTORY); sk = t['skaters']; sk['grp'] = sk['pos'].map(_norm_pos)
    params = load_params()
    tr = checkpoints(sk, params, 20242025); te = checkpoints(sk, params, 20252026)
    tr.to_pickle('/tmp/claude-0/stack_tr.pkl'); te.to_pickle('/tmp/claude-0/stack_te.pkl')
