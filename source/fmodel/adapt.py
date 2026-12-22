"""Does the skater model get better if it corrects itself every week?   python -m fmodel.adapt --test   (about 1 min)

A replay of 2025-26 and 2026-27. Each week the challengers see only games already played, then every method picks
the better of two skaters (same pairs and bootstrap as picktest.py). The live model is fmodel/pickup.py with weights
fitted on earlier seasons. Challengers:

  weekly re-learning   re-fits the formula every week, this season's finished weeks counting WEIGHT times
  learns from misses   adds back how far each player has run above or below his own past forecasts
  hindsight            weights fitted on the test season's own results. Cheating on purpose: it shows roughly
                       the most that re-weighting these inputs could gain
  4 weeks out of date  the live model fed month-old stats: what updating the stats every day is worth

Result 2026-12-22: neither challenger helps, so nothing here is used by the dashboard (reports/self-adjusting-2026-12-22.md).
`verdict` is the bar a challenger has to clear before it goes live. Re-run after any change to pickup.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pickup
from .backtest import week_starts

WEIGHT = 3           # chosen on 2022-23 to 2024-25 from 1, 3, 10, 30
MISS_GAMES = 400     # chosen on the same seasons from 50, 150, 400: a player's average miss is shrunk by this many games
ALPHA = 3000         # ridge strength, as in pickup.fit
MIN_GAIN = 0.5       # points of pick accuracy worth switching for


def running_totals(sk: pd.DataFrame, season: int):
    """Points and games per player, and games per team, before the start of each week of a season."""
    c = sk[sk["season"] == season]
    ws = week_starts(sk, season)
    n = len(ws) + 1

    def cum(d, key, values):
        wk = (d["date"] - ws[0]).dt.days // 7
        t = values.groupby([d[key], wk]).sum().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
        return t.index, np.c_[np.zeros(len(t)), t.to_numpy(float).cumsum(1)]
    players, pts = cum(c, "playerId", c["fpts"])
    _, gp = cum(c, "playerId", c["fpts"] * 0 + 1)
    tg = c.drop_duplicates(["team", "gameId"])
    teams, games = cum(tg, "team", tg["fpts"] * 0 + 1)
    return players, pts, gp, teams, games


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _z(X: pd.DataFrame, c: dict) -> np.ndarray:
    return np.c_[np.nan_to_num((X[c["cols"]].to_numpy(float) - c["mean"]) / np.array(c["sd"])).clip(-6, 6), np.ones(len(X))]


def _rate_sums(z, y, w):
    return z.T @ (z * w[:, None]), z.T @ (w * y)


def _logit_update(z, dressed, games, w, start, precision):
    """Newton steps from `start`, held to it by `precision` (what earlier seasons already said)."""
    th = start.copy()
    for _ in range(6):
        p = _sig(z @ th)
        grad = z.T @ (w * (dressed - games * p)) - precision @ (th - start)
        th = th + np.linalg.solve(precision + z.T @ (z * (w * games * p * (1 - p))[:, None]), grad)
    return th


def replay(d: pd.DataFrame, sk: pd.DataFrame, season: int) -> pd.DataFrame:
    """The season's checkpoints with the live, weekly (wk_) and hindsight (hs_) forecasts."""
    tr, te = d[d["season"] < season], d[d["season"] == season].sort_values(["playerId", "week"]).reset_index(drop=True)
    base = pickup.fit(tr)
    te = te.join(pickup.predict(te, base))
    players, pts, gp, teams, games = running_totals(sk, season)
    ip, it, wk = players.get_indexer(te["playerId"]), teams.get_indexer(te["team"]), te["week"].to_numpy()
    model, pool = te["model"].to_numpy(), te["pool"].to_numpy()
    for c in ("rate", "avail_week", "avail_ros"):
        te[f"wk_{c}"] = te[f"hs_{c}"] = np.nan

    XT, XE = pickup._rate_design(tr), pickup._rate_design(te)
    for grp, c in base["rate"].items():
        t = ((tr["grp"] == grp) & (tr["n_ros"] > 0)).to_numpy()
        n = tr["n_ros"].to_numpy()[t]
        A0, b0 = _rate_sums(_z(XT[t], c), (tr["pts_ros"] / tr["n_ros"].clip(lower=1) - tr["model"]).to_numpy()[t],
                            n / (n + 15) * np.where(tr["pool"][t], 1, 0.4))
        g, Z = (te["grp"] == grp).to_numpy(), _z(XE, c)
        pen = ALPHA * np.diag([1.0] * len(c["cols"]) + [0.0])

        def sums(q, p, n):
            return _rate_sums(Z[q], p[q] / n[q] - model[q], n[q] / (n[q] + 15) * np.where(pool[q], 1, 0.4))
        for w in np.unique(wk):        # results between each earlier checkpoint and this week
            n, p, now = gp[ip, w] - gp[ip, wk], pts[ip, w] - pts[ip, wk], g & (wk == w)
            A, b = sums(g & (wk < w) & (n > 0), p, n)
            te.loc[now, "wk_rate"] = model[now] + Z[now] @ np.linalg.solve(A0 + WEIGHT * A + pen, b0 + WEIGHT * b)
        n = te["n_ros"].to_numpy(float)
        A, b = sums(g & (n > 0), te["pts_ros"].to_numpy(), n)
        te.loc[g, "hs_rate"] = model[g] + Z[g] @ np.linalg.solve(A + 0.3 * pen, b)

    XT, XE = pickup._avail_design(tr), pickup._avail_design(te)
    s = np.where(pool, 1, 0.3)
    for key, sfx, least in (("avail_week", "week", 1), ("avail_ros", "ros", 10)):
        c = base[key]
        t = (tr[f"g_{sfx}"] >= least).to_numpy()
        z, th0, Z = _z(XT[t], c), np.r_[c["coef"], c["intercept"]], _z(XE, c)
        p = _sig(z @ th0)
        prior = _rate_sums(z, p, tr[f"g_{sfx}"].to_numpy()[t] * np.where(tr["pool"][t], 1, 0.3) * p * (1 - p))[0]
        prior += np.diag([1.0] * len(c["cols"]) + [0.0])
        G, N = te[f"g_{sfx}"].to_numpy(float), te[f"n_{sfx}"].to_numpy(float)
        for w in np.unique(wk):
            if sfx == "week":
                n, gs, q = N, G, (wk < w) & (G >= 1)
            else:
                n, gs = gp[ip, w] - gp[ip, wk], games[it, w] - games[it, wk]
                q = (wk < w) & (gs >= 3)
            th = _logit_update(Z[q], np.minimum(n, gs)[q], gs[q], WEIGHT * s[q], th0, prior)
            te.loc[wk == w, f"wk_{key}"] = _sig(Z[wk == w] @ th)
        q = G >= least
        te[f"hs_{key}"] = _sig(Z @ _logit_update(Z[q], np.minimum(N, G)[q], G[q], s[q], th0, np.eye(len(th0))))

    miss, by = te["pts_week"] - te["rate"] * te["n_week"], te["playerId"]
    te["miss_rate"] = te["rate"] + (miss.groupby(by).cumsum() - miss) / (
        te.groupby("playerId")["n_week"].cumsum() - te["n_week"] + MISS_GAMES)
    old = te[["playerId", "week", "rate", "avail_week", "avail_ros"]].assign(week=te["week"] + 4)
    return te.merge(old, on=["playerId", "week"], how="left", suffixes=("", "_4w"))


def methods_for(t: pd.DataFrame, sfx: str) -> pd.DataFrame:
    g, a = t[f"g_{sfx}"], f"avail_{sfx}"
    return t.assign(**{"live model": t["rate"] * g * t[a], "weekly re-learning": t["wk_rate"] * g * t[f"wk_{a}"],
                       "learns from misses": t["miss_rate"] * g * t[a], "hindsight": t["hs_rate"] * g * t[f"hs_{a}"],
                       "4 weeks out of date": t["rate_4w"] * g * t[f"{a}_4w"]})


def verdict(row: pd.Series) -> str:
    """Switch only for a gain that is both worth having and clear of its margin of error."""
    gain, low = row.iloc[1], row["low"]
    return "switch" if gain >= MIN_GAIN and low > 0 else "keep the live model"


def _score(job):
    from .picktest import pair_scores
    title, y, names, target, base = job
    return title, pair_scores(y, names, target, base)


def run(seasons=(20252026, 20262027)):
    from concurrent.futures import ProcessPoolExecutor
    from .cli import load_params
    sk = pickup._history()
    d = pickup.all_checkpoints(sk, load_params())
    t = pd.concat([replay(d, sk, s) for s in seasons], ignore_index=True)
    t = t[t["pool"]]
    jobs = []
    for label, x in [("Both seasons", t)] + [(str(s), t[t["season"] == s]) for s in seasons]:
        for sfx, least, name in (("week", 1, "next 7 days"), ("ros", 10, "rest of season")):
            y = methods_for(x[x[f"g_{sfx}"] >= least], sfx)
            jobs.append((f"{label}, {name}", y, ["live model", "weekly re-learning", "learns from misses", "hindsight"],
                         f"pts_{sfx}", "live model"))
            jobs.append((f"{label}, {name}, dressed last game, forecast exists from 4 weeks before",
                         y[(y["a1"] == 1) & y["rate_4w"].notna()], ["4 weeks out of date", "live model"],
                         f"pts_{sfx}", "4 weeks out of date"))
    with ProcessPoolExecutor(4) as ex:
        for title, r in ex.map(_score, jobs):
            print(f"\n{title}\n{r.round(2).to_string()}")
            for m in ("weekly re-learning", "learns from misses"):
                if m in r.index:
                    print(f"  {m}: {verdict(r.loc[m])}")
    return t


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        run()
    else:
        print(__doc__)
