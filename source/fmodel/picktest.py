"""How often does each method pick the better of two same-position skaters? (python -m fmodel.pickup --test)

Every pair of the 300 most relevant skaters, every week, F with F and D with D. Two questions: who scores more
fantasy points over the next 7 days, and over the rest of the season (10+ team games left)? Each season is
predicted with weights fitted only on seasons before it. Ranges are 95% bootstrap intervals that resample
players and weeks, because pairs that share a player or a week are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pair_scores(d: pd.DataFrame, methods: list[str], target: str, base: str, boots: int = 300, seed: int = 0) -> pd.DataFrame:
    mats = []
    for (s, w, _), x in d.groupby(["season", "week", "grp"]):
        y = x[target].to_numpy()
        dy = np.sign(y[:, None] - y[None])
        T = (dy != 0) & np.triu(np.ones((len(x),) * 2, bool), 1)
        W = [((np.sign(np.round(p[:, None] - p[None], 9)) * dy + 1) / 2 * T).astype(np.float32)
             for p in (x[m].to_numpy(float) for m in methods)]
        mats.append(((s, w), x["playerId"].to_numpy(), T.astype(np.float32), W))
    n = sum(m[2].sum() for m in mats)
    pick = np.array([sum(m[3][k].sum() for m in mats) for k in range(len(methods))]) / n * 100
    rng = np.random.default_rng(seed)
    ids = np.unique(np.concatenate([m[1] for m in mats]))
    wks = {k: i for i, k in enumerate(sorted({m[0] for m in mats}))}
    P = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), boots).astype(np.float32)
    K = rng.multinomial(len(wks), np.full(len(wks), 1 / len(wks)), boots)
    num, den = np.zeros((boots, len(methods))), np.zeros(boots)
    for key, who, T, W in mats:
        w, k = P[:, np.searchsorted(ids, who)], K[:, wks[key]]
        den += k * np.einsum("bi,bi->b", w @ T, w)
        for j, m in enumerate(W):
            num[:, j] += k * np.einsum("bi,bi->b", w @ m, w)
    bs, b = num / np.where(den > 0, den, np.nan)[:, None] * 100, methods.index(base)
    lo, hi = np.nanpercentile(bs - bs[:, [b]], [2.5, 97.5], axis=0)
    split = []
    for j in range(len(methods)):
        won = tot = 0
        for m in mats:
            q = m[3][j] != m[3][b]
            won, tot = won + m[3][j][q].sum(), tot + q.sum()
        split.append(won / tot * 100 if tot else np.nan)
    return pd.DataFrame({"picks right %": pick, f"vs {base}": pick - pick[b], "low": lo, "high": hi,
                         "right when they disagree %": split}, index=methods)


def held_out(d: pd.DataFrame, seasons) -> pd.DataFrame:
    """Old and new projections for `seasons`, each fitted on earlier seasons only."""
    from . import pickup, stack
    parts = []
    for s in seasons:
        tr, te = d[d["season"] < s], d[(d["season"] == s) & d["pool"]].copy()
        te = te.join(pickup.predict(te, pickup.fit(tr)))
        old = tr[(tr["season"] >= min(20242025, s - 10001)) & (tr["n_ros"] >= 10)]
        ren = lambda x: x.assign(season_avg=x["s0_fpts"], last_season=x["s1_fpts"], gp_prev=x["gp1"], n_after=x["n_ros"],  # noqa: E731
                                 actual=x["pts_ros"] / x["n_ros"].clip(lower=1))
        te["old_rate"] = stack.apply(ren(te), stack.fit(ren(old)))
        parts.append(te)
    return pd.concat(parts, ignore_index=True)


def methods_for(t: pd.DataFrame, sfx: str) -> pd.DataFrame:
    g = t[f"g_{sfx}"]
    return t.assign(**{"season average": t["s0_fpts"], "season average x games": t["s0_fpts"] * g,
                       "old model": t["old_rate"] * g * t["avail"],
                       "old add/drop rule": t["old_rate"] * g * t["avail"].clip(lower=0.9),
                       "new pts/gm, old games": t["rate"] * g * t["avail"],
                       "old pts/gm, new games": t["old_rate"] * g * t[f"avail_{sfx}"],
                       "new model": t["rate"] * g * t[f"avail_{sfx}"]})


METHODS = ["season average", "season average x games", "old model", "new pts/gm, old games", "old pts/gm, new games", "new model"]


def run(seasons=(20252026, 20262027)):
    from .cli import load_params
    from .pickup import _history, all_checkpoints
    t = held_out(all_checkpoints(_history(), load_params()), seasons)
    for label, x in [("Both seasons", t)] + [(str(s), t[t["season"] == s]) for s in seasons]:
        for sfx, least, name in (("week", 1, "next 7 days"), ("ros", 10, "rest of season")):
            y = methods_for(x[x[f"g_{sfx}"] >= least], sfx)
            for base in ("season average", "old model"):
                print(f"\n{label}, {name}, total points\n" + pair_scores(y, METHODS, f"pts_{sfx}", base).round(1).to_string())
            h = y[y["a1"] == 1]
            print(f"\n{label}, {name}, only players who dressed for their team's last game\n"
                  + pair_scores(h, ["season average", "season average x games", "old add/drop rule", "new model"], f"pts_{sfx}",
                                "old add/drop rule").round(1).to_string())
    return t
