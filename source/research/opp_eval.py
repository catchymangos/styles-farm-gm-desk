import numpy as np, pandas as pd
df = pd.read_pickle('/tmp/claude-0/opp_games.pkl')
df = df[df['proj_fpg'].notna()].copy()
F = ['o_fpa_grp', 'o_shotsAgainst', 'o_goalsAgainst', 'o_sv_allowed', 'o_pp_allowed', 'o_pace', 'home', 'own_b2b', 'opp_b2b']
df[['own_b2b', 'opp_b2b']] = df[['own_b2b', 'opp_b2b']].fillna(0)
tr, te = df[df.season == 20242025], df[df.season > 20242025]
rng = np.random.default_rng(0)

def fit(d, feats):
    # fpts = proj * (a + sum b_i x_i)  -> least squares on columns proj, proj*x
    X = np.column_stack([d['proj_fpg']] + [d['proj_fpg'] * d[f] for f in feats])
    coef, *_ = np.linalg.lstsq(X, d['fpts'].to_numpy(), rcond=None)
    return coef

def pred(d, feats, coef):
    X = np.column_stack([d['proj_fpg']] + [d['proj_fpg'] * d[f] for f in feats])
    return X @ coef

base_c = fit(tr, [])
def score(feats):
    c = fit(tr, feats)
    out = {'feats': '+'.join(feats) or 'model only', 'coef': np.round(c[1:], 3).tolist()}
    for s in (20252026, 20262027):
        d = te[te.season == s]
        e0 = d['fpts'] - pred(d, [], base_c); e1 = d['fpts'] - pred(d, feats, c)
        out[f'mse_gain_{s}%'] = round(100 * (1 - (e1**2).mean() / (e0**2).mean()), 3)
        out[f'mae_gain_{s}%'] = round(100 * (1 - e1.abs().mean() / e0.abs().mean()), 3)
        # bootstrap over weeks for the MSE gain
        wk = d['week'].to_numpy(); uw = np.unique(wk)
        dif = pd.Series((e0**2 - e1**2).to_numpy()).groupby(wk).agg(['sum', 'count'])
        bs = []
        for _ in range(500):
            sel = rng.choice(len(uw), len(uw))
            s_ = dif.iloc[sel]; bs.append(s_['sum'].sum() / s_['count'].sum())
        out[f'ci_{s}'] = (round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4))
    return out

res = [score([])] + [score([f]) for f in F] + [score(F)]
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(pd.DataFrame(res).to_string())
# raw correlation of each feature with relative residual, by season
df['rel'] = df['fpts'] / df['proj_fpg'] - 1
print(df.groupby('season')[F].apply(lambda d: d.corrwith(df.loc[d.index, 'rel'])).round(4).to_string())
# stat-level check: shots vs opp shots allowed, ppPoints vs opp pp allowed (raw correlation with the stat per minute)
for stat, f in [('shots', 'o_shotsAgainst'), ('ppPoints', 'o_pp_allowed'), ('goals', 'o_sv_allowed'), ('hits', 'o_pace'), ('blockedShots', 'o_pace')]:
    r = df.groupby('season').apply(lambda d: d[stat].corr(d[f]))
    print(stat, f, r.round(4).to_dict())
