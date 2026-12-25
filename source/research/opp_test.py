"""Does opponent quality/type predict skater fantasy points beyond the model?

Game-level test. For each week (Mon-Sun) the model projects each skater's pts/game from games
before that Monday (same as the backtest). Opponent features use only games before that Monday,
current season, regressed toward league average. Fit on 2024-25, test on 2025-26 and 2026-27.
"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from fmodel.data import load_seasons
from fmodel.cli import load_params, HISTORY
from fmodel.model import project_skaters, _norm_pos
from fmodel.backtest import week_starts

t = load_seasons(HISTORY); sk, tm = t['skaters'], t['teams']
sk['grp'] = sk['pos'].map(_norm_pos)
params = load_params()
REG = 20.0  # games of league-average shrinkage for team features

# team-game table with derived per-game stats
g = tm.copy()
pp_allowed = sk.groupby(['gameId', 'opp'])['ppPoints'].sum().rename('pp_allowed').reset_index().rename(columns={'opp': 'team'})
g = g.merge(pp_allowed, on=['gameId', 'team'], how='left').fillna({'pp_allowed': 0})
shots_for = tm[['gameId', 'team', 'shotsAgainst']].rename(columns={'team': 'opp', 'shotsAgainst': 'shotsFor'})
g = g.merge(shots_for, on=['gameId', 'opp'], how='left')
fpa = sk.groupby(['gameId', 'opp', 'grp'])['fpts'].mean().unstack('grp').reset_index().rename(columns={'opp': 'team', 'F': 'fpa_F', 'D': 'fpa_D'})
g = g.merge(fpa, on=['gameId', 'team'], how='left')
g = g.sort_values('date')
g['prev_date'] = g.groupby(['season', 'team'])['date'].shift(1)
g['b2b'] = ((g['date'] - g['prev_date']).dt.days == 1).astype(float)
TEAMF = ['shotsAgainst', 'goalsAgainst', 'pp_allowed', 'fpa_F', 'fpa_D', 'pace']
g['pace'] = g['shotsAgainst'] + g['shotsFor']
g['sv_allowed'] = 1 - g['goalsAgainst'] / g['shotsAgainst'].clip(lower=1)

rows = []
for season in [20242025, 20252026, 20262027]:
    for ws in week_starts(sk, season):
        we = ws + pd.Timedelta(days=7)
        wk = sk[(sk['date'] >= ws) & (sk['date'] < we) & (sk['season'] == season)]
        if wk.empty: continue
        proj = project_skaters(sk, ws, params).set_index('playerId')
        hist = g[(g['date'] < ws) & (g['season'] == season)]
        lg = {c: hist[c].mean() if len(hist) else g[g.season == season][c].mean() for c in TEAMF + ['sv_allowed']}
        agg = hist.groupby('team').agg(n=('gameId', 'count'), **{c: (c, 'sum') for c in TEAMF},
                                       ga=('goalsAgainst', 'sum'), sa=('shotsAgainst', 'sum'))
        feat = pd.DataFrame(index=agg.index)
        for c in TEAMF:
            feat[c] = (agg[c] + REG * lg[c]) / (agg['n'] + REG) / lg[c] - 1  # % above league average
        feat['sv_allowed'] = ((agg['sa'] - agg['ga']) + 600 * lg['sv_allowed']) / (agg['sa'] + 600) - lg['sv_allowed']
        w = wk.join(proj[['proj_fpg']], on='playerId', how='inner')
        w = w[w['toi'].fillna(0) > 0]
        w = w.merge(g[['gameId', 'team', 'b2b']].rename(columns={'b2b': 'own_b2b'}), on=['gameId', 'team'], how='left')
        w = w.merge(g[['gameId', 'team', 'b2b']].rename(columns={'team': 'opp', 'b2b': 'opp_b2b'}), on=['gameId', 'opp'], how='left')
        for c in TEAMF + ['sv_allowed']:
            w['o_' + c] = w['opp'].map(feat[c]).fillna(0.0)
        w['o_fpa_grp'] = np.where(w['grp'] == 'D', w['o_fpa_D'], w['o_fpa_F'])
        w['week'] = ws
        rows.append(w)
df = pd.concat(rows, ignore_index=True)
df['home'] = (df['home'].astype(str).str.upper().isin(['H','HOME','TRUE','1'])).astype(float)
df['resid'] = df['fpts'] - df['proj_fpg']
df.to_pickle('/tmp/claude-0/opp_games.pkl')
print('rows', len(df), df.groupby('season').size().to_dict())
