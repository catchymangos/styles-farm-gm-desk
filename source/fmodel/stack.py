"""Learned (dynamic) re-weighting. Every week of a season is a checkpoint; target = rest-of-season pts/gm.
Weights on [model, season-to-date, last season] are learned separately for each games-played band and
for players with/without a real last season, so trust shifts toward this season as evidence accumulates
(and where it has historically been predictive). Fit on 2024-25, test on 2025-26."""
import json
import numpy as np, pandas as pd
from .model import project_skaters, _norm_pos
from .backtest import week_starts
from .config import ROOT
PARAMS_FILE = ROOT / 'reports' / 'stack_params.json'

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
        d['dtoi'] = toi_trend(hist, season).reindex(d.index).fillna(0)
        d = d.dropna(subset=['model', 'season_avg']); d = d[d.gp >= 1]
        d['week'] = wi + 1; d['season'] = season
        rows.append(d)
    return pd.concat(rows)

def toi_trend(hist, season):
    """Ice time this season vs the two seasons before (per game, -0.4..+0.4), 0 without 40+ prior games.
    Added 2026-12-09 (research/skill_noise.py): the model under-reacted to minutes changes; out of sample in
    2024-25 and 2025-26 this term cut error 1.9% for players whose minutes moved 7%+ and lifted close-call
    picks from 63.4% to 63.9%. Finishing and assist luck were already priced in (no gain)."""
    cur = hist[hist.season == season].groupby('playerId')['toi'].mean()
    pr = hist[hist.season.isin([season - 10001, season - 20002])].groupby('playerId')['toi'].agg(['mean', 'count'])
    pr = pr[pr['count'] >= 40]
    return (cur / pr['mean'] - 1).reindex(cur.index).fillna(0).clip(-0.4, 0.4)


BANDS = [1, 5, 10, 20, 35, 60, 200]
def band(gp): return np.digitize(gp, BANDS) - 1

def design(d):
    has_prev = (d.gp_prev >= 20).astype(float)
    last = d.last_season.where(d.gp_prev >= 20, d.model)
    cols = [np.ones(len(d)), d.model, d.season_avg, last * has_prev, has_prev]
    if 'dtoi' in d:
        cols.append(d.dtoi * d.model)
    return np.column_stack(cols)

def fit(d):
    coefs = {}
    for b in range(len(BANDS) - 1):
        s = d[band(d.gp) == b]
        if len(s) < 50: continue
        X = design(s); w = s.n_after.to_numpy()
        lam = 1.0  # light ridge toward "model only" so thin bands stay sane
        prior = np.array([0, 1, 0, 0, 0.0])
        k = X.shape[1]; prior = np.r_[prior, np.zeros(k - 5)]
        A = X.T @ (X * w[:, None]) + lam * len(s) * 0.001 * np.eye(k)
        y = s.actual.to_numpy()
        c = np.linalg.solve(A, X.T @ (w * y) + lam * len(s) * 0.001 * prior)
        coefs[b] = c.tolist()
    return coefs

def apply(d, coefs):
    if 'dtoi' in d and coefs and len(next(iter(coefs.values()))) == 5:
        d = d.drop(columns='dtoi')  # weights fitted before the ice-time term
    X = design(d); b = band(d.gp)
    out = d.model.to_numpy().copy()
    for k, c in coefs.items():
        m = b == k; out[m] = X[m] @ np.array(c)
    return out

def fit_and_save(seasons=(20242025, 20252026)):
    """Learn the weights from completed seasons and save them (run once a season, or after a backtest)."""
    from .data import load_seasons
    from .cli import load_params, HISTORY
    t = load_seasons(HISTORY); sk = t['skaters']; sk['grp'] = sk['pos'].map(_norm_pos)
    d = pd.concat([checkpoints(sk, load_params(), s) for s in seasons])
    coefs = fit(d)
    PARAMS_FILE.write_text(json.dumps({'bands': BANDS, 'coefs': {str(k): v for k, v in coefs.items()},
                                       'fitted_on': list(seasons), 'rows': int(len(d))}, indent=1))
    return coefs


def load_coefs():
    if not PARAMS_FILE.exists():
        return None
    return {int(k): v for k, v in json.loads(PARAMS_FILE.read_text())['coefs'].items()}


if __name__ == '__main__':
    print(fit_and_save())
