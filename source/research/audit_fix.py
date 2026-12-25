import numpy as np, pandas as pd
D = pd.read_pickle('/tmp/claude-0/audit.pkl')
tr, te = D[D.season == 20242025], D[D.season == 20252026]
def mae(d, p): w = d.n_after; return float(((p - d.actual).abs() * w).sum() / w.sum())
# 1) linear recalibration fitted on 2024-25
b, a = np.polyfit(tr.model, tr.actual, 1, w=tr.n_after)
print('stretch: actual = %.3f + %.3f*model' % (a, b))
# 2) model blended with season-to-date, weight grows with games played: w = gp/(gp+K)
def blend(d, K, c=1.0): w = d.gp_cur / (d.gp_cur + K); return (1 - w) * d.model + w * d.season_avg
best = min(((K, mae(tr, blend(tr, K))) for K in [10, 20, 30, 40, 60, 80, 120, 200, 1e9]), key=lambda x: x[1])
print('best K on 2024-25:', best)
K = best[0]
# 3) both: blend then stretch fitted on train
bb, ab = np.polyfit(blend(tr, K), tr.actual, 1, w=tr.n_after)
rows = []
for wk, d in te.groupby('week'):
    rows.append({'week': wk, 'model': mae(d, d.model), 'naive_blend': mae(d, d.blend), 'stretch': mae(d, a + b * d.model),
                 'model+season': mae(d, blend(d, K)), 'both': mae(d, ab + bb * blend(d, K)),
                 'corr_model': d.model.corr(d.actual), 'corr_both': blend(d, K).corr(d.actual)})
r = pd.DataFrame(rows).set_index('week'); print(r.round(4).to_string())
tot = {'model': mae(te, te.model), 'naive_blend': mae(te, te.blend), 'stretch': mae(te, a + b * te.model),
       'model+season': mae(te, blend(te, K)), 'both': mae(te, ab + bb * blend(te, K))}
print({k: round(v, 4) for k, v in tot.items()})
te = te.assign(fixed=ab + bb * blend(te, K))
te['dec'] = te.groupby('week')['fixed'].transform(lambda x: pd.qcut(x, 10, labels=False))
print(te.groupby('dec')[['fixed', 'actual']].mean().round(3).T.to_string())
# pick-better on fixed vs model
rng = np.random.default_rng(1); ok = {'model': [], 'fixed': []}
for (wk, g), d in te.groupby(['week', 'grp']):
    a_ = rng.choice(len(d), 3000); b_ = rng.choice(len(d), 3000); k = a_ != b_
    A, B = d.iloc[a_[k]], d.iloc[b_[k]]; t_ = A.actual.to_numpy() > B.actual.to_numpy()
    for m in ok: ok[m].append(((A[m].to_numpy() > B[m].to_numpy()) == t_))
print({m: round(100 * np.concatenate(v).mean(), 1) for m, v in ok.items()})
