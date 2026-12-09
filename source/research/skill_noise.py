"""Skill vs noise ("pedigree") test, 2026-12-09 (Sameer: how to weigh a veteran's track record, e.g. Crosby vs
Will Smith, without defaulting to veterans).

Idea: split a player's season-to-date scoring into what his usage supports (skill signals that settle fast:
shots, ice time, hits, blocks) priced at his multi-season conversion rates (goals per shot, assists and PP
points per minute), and the rest (finishing and assist luck). If the luck part fades, a projection built on
the skill-implied rate should beat the current model, most for players whose season differs from their past.

Test: weekly checkpoints in 2024-25 and 2025-26; target = rest-of-season fantasy pts/gm. Baseline = the
production model (raw model + learned stack by games played). Candidate = same stack plus the skill-implied
rate as an extra input. Fit on one season, test on the other (both ways). Report MAE, and how often each
picks the better player in same-position pairs projected within 0.3 pts/gm.
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from fmodel.data import load_seasons
from fmodel.cli import load_params, HISTORY
from fmodel.model import project_skaters, _norm_pos
from fmodel.backtest import week_starts
from fmodel import stack

W = dict(goals=2, assists=1, ppPoints=0.5, shPoints=0.5, shots=0.1, hits=0.1, blockedShots=0.5)


def prior_rates(h):
    """Conversion rates from the two seasons before: goals/shot, assists, PP and SH points per 60 min."""
    g = h.groupby('playerId').agg(goals=('goals', 'sum'), shots=('shots', 'sum'), assists=('assists', 'sum'),
                                  pp=('ppPoints', 'sum'), sh=('shPoints', 'sum'), toi=('toi', 'sum'), gp=('fpts', 'count'))
    lg_sh = g.goals.sum() / g.shots.sum()
    g['shpct'] = (g.goals + 30 * lg_sh) / (g.shots + 30)  # shrink toward league finishing on small samples
    mins = g.toi / 60
    g['shots_pg'] = g.shots / g.gp; g['toi_pg'] = g.toi / g.gp
    g['a60'] = g.assists / mins * 60; g['pp60'] = g.pp / mins * 60; g['sh60'] = g.sh / mins * 60
    return g


def checkpoints(sk, params, season):
    rows = []
    weeks = week_starts(sk, season)
    for wi in range(2, len(weeks) - 4):
        ws = weeks[wi]
        hist = sk[sk.date < ws]; fut = sk[(sk.date >= ws) & (sk.season == season)]
        proj = project_skaters(sk, ws, params).set_index('playerId')
        cur_g = hist[hist.season == season]
        cur = cur_g.groupby('playerId').agg(season_avg=('fpts', 'mean'), gp=('fpts', 'count'), shots=('shots', 'mean'),
                                            toi=('toi', 'mean'), hits=('hits', 'mean'), blk=('blockedShots', 'mean'),
                                            goals=('goals', 'mean'), assists=('assists', 'mean'))
        pr = prior_rates(hist[hist.season.isin([season - 10001, season - 20002])])
        prev = hist[hist.season == season - 10001].groupby('playerId')['fpts'].agg(['mean', 'count'])
        act = fut.groupby('playerId')['fpts'].agg(['mean', 'count'])
        d = pd.DataFrame({'actual': act['mean'], 'n_after': act['count']}); d = d[d.n_after >= 10]
        d = d.join(cur, how='inner').join(pr[['shpct', 'a60', 'pp60', 'sh60', 'gp', 'shots_pg', 'toi_pg']].rename(columns={'gp': 'gp_prior'}), how='left')
        d['model'] = proj['proj_fpg'].reindex(d.index); d['grp'] = proj['grp'].reindex(d.index)
        d['last_season'] = prev['mean'].reindex(d.index); d['gp_prev'] = prev['count'].reindex(d.index).fillna(0)
        d = d.dropna(subset=['model', 'grp']); d = d[d.gp >= 3]
        mins = d.toi / 60
        ok = d.gp_prior.fillna(0) >= 40
        skill = (2 * d.shots * d.shpct + 0.1 * d.shots + d.a60 * mins / 60 + 0.5 * (d.pp60 + d.sh60) * mins / 60
                 + 0.1 * d.hits + 0.5 * d.blk)
        d['skill'] = skill.where(ok, d.season_avg)  # no track record: nothing to separate
        d['has_prior'] = ok
        d['week'] = wi + 1; d['season'] = season
        rows.append(d)
    return pd.concat(rows)


def design_plus(d):
    base = stack.design(d)
    has = d.has_prior.astype(float).to_numpy()
    return np.column_stack([base, (d.skill - d.season_avg).to_numpy() * has])


def fit(d, design):
    coefs = {}
    for b in range(len(stack.BANDS) - 1):
        s = d[stack.band(d.gp) == b]
        if len(s) < 50:
            continue
        X = design(s); w = s.n_after.to_numpy(); y = s.actual.to_numpy()
        A = X.T @ (X * w[:, None]) + 1e-3 * len(s) * np.eye(X.shape[1])
        coefs[b] = np.linalg.solve(A, X.T @ (w * y))
    return coefs


def predict(d, coefs, design):
    X = design(d); b = stack.band(d.gp); out = d.model.to_numpy().copy()
    for k, c in coefs.items():
        m = b == k; out[m] = X[m] @ c
    return out


def pairs_acc(d, a, b, gap=0.3, n=60000, seed=1):
    rng = np.random.default_rng(seed); res = {a: [], b: []}
    for (s, wk, g), x in d.groupby(['season', 'week', 'grp']):
        if len(x) < 10: continue
        i = rng.integers(0, len(x), n // 200); j = rng.integers(0, len(x), n // 200)
        x = x.reset_index(drop=True)
        P, Q = x.loc[i].reset_index(drop=True), x.loc[j].reset_index(drop=True)
        keep = (P[b] - Q[b]).abs().lt(gap) & (P.actual != Q.actual) & (i != j)
        P, Q = P[keep], Q[keep]
        truth = P.actual > Q.actual
        for m in (a, b):
            res[m].append(((P[m] > Q[m]) == truth).to_numpy())
    return {m: float(np.concatenate(v).mean()) for m, v in res.items()}, int(sum(len(v) for v in res[a]))


if __name__ == '__main__':
    t = load_seasons(HISTORY); sk = t['skaters']; sk['grp'] = sk['pos'].map(_norm_pos)
    params = load_params()
    D = pd.concat([checkpoints(sk, params, s) for s in (20242025, 20252026)])
    D.to_pickle('/tmp/claude-0/skill_noise.pkl')
    out = []
    for train, test in ((20242025, 20252026), (20252026, 20242025)):
        tr, te = D[D.season == train], D[D.season == test].copy()
        te['base'] = predict(te, fit(tr, stack.design), stack.design)
        te['plus'] = predict(te, fit(tr, design_plus), design_plus)
        out.append(te)
    T = pd.concat(out)
    w = T.n_after
    mae = lambda c, x=T: float(((x[c] - x.actual).abs() * x.n_after).sum() / x.n_after.sum())
    print(f'rows {len(T)}  players {T.index.nunique()}')
    print('MAE all       base %.4f  plus %.4f' % (mae('base'), mae('plus')))
    for name, m in [('track record, season way below past (season < last -0.3)', T.season_avg < T.last_season - 0.3),
                    ('track record, season way above past (season > last +0.3)', T.season_avg > T.last_season + 0.3),
                    ('luck gap > 0.25 (season vs skill-implied)', (T.season_avg - T.skill).abs() > 0.25),
                    ('10-30 GP into season', T.gp.between(10, 30))]:
        x = T[m]; print(f'MAE {name}: n={len(x)} base %.4f plus %.4f' % (mae('base', x), mae('plus', x)))
    acc, n = pairs_acc(T, 'plus', 'base')
    print('close pairs (base gap < 0.3), picks better player:', {k: round(v, 4) for k, v in acc.items()}, 'n', n)
    for s in (20242025, 20252026):
        x = T[T.season == s]; print(s, 'base %.4f plus %.4f' % (mae('base', x), mae('plus', x)))
    T.to_pickle('/tmp/claude-0/skill_noise_test.pkl')
