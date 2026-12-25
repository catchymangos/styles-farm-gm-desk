"""Breakout watch: whose role is changing, and how likely is he to score well above his season average?

Breakout = pts/gm over the next 28 days at least 0.5 above this season's average so far. The chance comes from a
small logistic regression on how far the model's projection sits above his average (fmodel/pickup.py) and on what
changed in his last 3, 5 and 10 games against the games before: ice time, share of the team's power play, shot
attempts. 122 signals were screened; streaks, shot quality, luck, team scoring, schedule, rest, injury returns, trades
and age did not hold up on held-out seasons (reports/breakout-watch-2026-12-22.md).

  python -m fmodel.breakout --fit     learn the weights from completed seasons (needs scikit-learn)
  python -m fmodel.breakout --test    held-out test on 2025-26 and 2026-27
  python -m fmodel.breakout           today's list, everyone in the league
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import pickup
from .config import CURRENT_SEASON, ROOT, prev_season
from .data import TABLE_DIR

PARAMS_FILE = ROOT / "reports" / "breakout_params.json"
UP = 0.5            # pts/gm above the season average that counts as a breakout
DAYS = 28
MIN_GP = 12
CHANGES = ["min", "pp", "ppshare", "att"]
WINDOWS = (3, 5, 10)
COLS = (["rate", "season", "gap", "gp", "isD"] + [f"d{k}_{c}" for k in WINDOWS for c in CHANGES]
        + ["now_ppshare", "was_ppshare", "now_min", "now_att"])
# what counts as a change worth naming: last 5 games against the games before
NAMED = {"min": 1.5, "ppshare": 0.15, "att": 1.0}


def usage(season: int, client=None) -> pd.DataFrame:
    """Power-play seconds and missed shots per player-game (completed seasons are saved as a table)."""
    f = TABLE_DIR / f"usage_{season}.csv.gz"
    if season != CURRENT_SEASON and f.exists():
        return pd.read_csv(f)
    from .nhlapi import Client
    client = client or Client()
    key = ["playerId", "gameId"]
    a = pd.DataFrame(client.stats_report("skater", "timeonice", season))[key + ["ppTimeOnIce"]]
    b = pd.DataFrame(client.stats_report("skater", "realtime", season))[key + ["missedShots"]]
    u = a.merge(b, on=key, how="left").rename(columns={"ppTimeOnIce": "pp_sec", "missedShots": "missed"}).fillna(0)
    if season != CURRENT_SEASON:
        u.to_csv(f, index=False)
    return u


def add_usage(sk: pd.DataFrame, use: pd.DataFrame) -> pd.DataFrame:
    """One season of skater games plus minutes, PP minutes, share of the team's PP time and shot attempts."""
    g = sk.merge(use, on=["playerId", "gameId"], how="left")
    gone = g["pp_sec"].isna().mean()
    if gone > 0.02:
        raise ValueError(f"power-play minutes missing for {gone:.0%} of player-games; refresh the NHL reports")
    g[["pp_sec", "missed"]] = g[["pp_sec", "missed"]].fillna(0)
    g["min"], g["pp"] = g["toi"] / 60, g["pp_sec"] / 60
    team = g.groupby(["gameId", "team"])["pp"].transform("sum") / 5     # five skaters on a power play
    g["ppshare"] = (g["pp"] / team.where(team > 0)).clip(0, 1).fillna(0)
    g["att"] = g["shots"].fillna(0) + g["missed"]
    return g.sort_values(["date", "gameId"])


def changes(g: pd.DataFrame, as_of) -> pd.DataFrame:
    """Per player: last 3/5/10 games against the games before them, this season, before `as_of`."""
    h = g[g["date"] < pd.Timestamp(as_of)]
    back = h.groupby("playerId").cumcount(ascending=False)
    by = h.groupby("playerId")
    out = pd.DataFrame({"gp": by.size(), "season": by["fpts"].mean(), "isD": (by["pos"].last() == "D").astype(float),
                        "name": by["name"].last(), "team": by["team"].last(), "last_date": by["date"].max()})
    for k in WINDOWS:
        a, b = h[back < k].groupby("playerId"), h[back >= k].groupby("playerId")
        for c in CHANGES:
            out[f"d{k}_{c}"] = a[c].mean() - b[c].mean()
        if k == 5:
            for c in CHANGES + ["fpts"]:
                out[f"now_{c}"], out[f"was_{c}"] = a[c].mean(), b[c].mean()
    return out


def chance(d: pd.DataFrame, coefs: dict) -> pd.Series:
    z = ((d[COLS] - coefs["mean"]) / coefs["sd"]).fillna(0).clip(-5, 5).to_numpy() @ np.array(coefs["coef"]) + coefs["intercept"]
    return pd.Series(1 / (1 + np.exp(-z)), index=d.index)


def reasons(r) -> tuple[str, list[str]]:
    """(trend, plain-words reasons). trend: rising, falling, due (no change, but the model expects more),
    streak (hot, nothing behind it) or steady."""
    up, down = [], []
    words = {"min": lambda a, b: f"ice time {a:.1f} to {b:.1f} minutes",
             "ppshare": lambda a, b: f"share of power-play time {a:.0%} to {b:.0%}",
             "att": lambda a, b: f"shot attempts {a:.1f} to {b:.1f} a game"}
    for c, least in NAMED.items():
        was, now = r[f"was_{c}"], r[f"now_{c}"]
        if abs(now - was) >= least:
            (up if now > was else down).append(words[c](was, now))
    due = r["rate"] - r["season"] >= 0.2
    hot = r["now_fpts"] - r["season"] >= 0.8
    why = [("Up: " + "; ".join(up))] * bool(up) + [("Down: " + "; ".join(down))] * bool(down)
    if due:
        why.append(f"Model expects {r['rate']:.2f} pts/gm, he is at {r['season']:.2f}")
    streak = hot and not up
    if streak:
        why.append(f"Last 5 at {r['now_fpts']:.2f} pts/gm with no bigger role behind it")
    n = len(up) - len(down)
    trend = "rising" if n > 0 else "falling" if n < 0 else "streak" if streak and not due else "due" if due else "steady"
    return trend, why


def watch(table: pd.DataFrame, as_of, sk: pd.DataFrame | None = None, use: pd.DataFrame | None = None) -> pd.DataFrame:
    """Everyone with MIN_GP games, dressed for his team's last game: chance, trend and reasons, best first.
    `table` is cli.build_table's (playerId, proj_fpg, dressed_last)."""
    if sk is None:
        sk = pd.read_csv(TABLE_DIR / f"skaters_{CURRENT_SEASON}.csv.gz", parse_dates=["date"])
    d = changes(add_usage(sk, usage(CURRENT_SEASON) if use is None else use), as_of)
    t = table[table["kind"] != "G"].drop_duplicates("playerId").set_index("playerId")
    d["rate"] = t["proj_fpg"].reindex(d.index)
    d = d[(d["gp"] >= MIN_GP) & d["rate"].notna() & t["dressed_last"].reindex(d.index).eq(True)].copy()
    d["gap"] = d["rate"] - d["season"]
    d["chance"] = chance(d, json.loads(PARAMS_FILE.read_text()))
    got = [reasons(r) for _, r in d.iterrows()]
    d["trend"], d["why"] = [g[0] for g in got], [g[1] for g in got]
    return d.sort_values("chance", ascending=False)


def view(w: pd.DataFrame, mine: list[dict], free: list[dict], top: int = 8, least: float = 1.4) -> dict:
    """For the dashboard: free agents most likely to break out (projected at `least` pts/gm or better), hot free
    agents with nothing behind it, and everyone on the roster who is changing. Rows are build.py's (pid = NHL id)."""
    def side(rows):
        return w.loc[[i for i in w.index if i in {r.get("pid") for r in rows}]]

    def out(d):
        return [dict(name=r["name"], team=r["team"], season=round(r["season"], 2), last5=round(r["now_fpts"], 2),
                     chance=round(float(r["chance"]), 2), trend=r["trend"], why=r["why"]) for _, r in d.iterrows()]
    names = {r.get("pid"): r["name"] for r in mine + free}
    w = w.assign(name=[names.get(i, n) for i, n in w["name"].items()])     # ESPN's spelling, so links work
    fa, me = side(free), side(mine)
    return dict(free=out(fa[(fa["rate"] >= least) & fa["trend"].isin(["rising", "due"])].head(top)),
                hot=out(fa[(fa["trend"] == "streak") & (fa["now_fpts"] >= 2)].sort_values("now_fpts", ascending=False).head(4)),
                mine=out(me[me["trend"] != "steady"]))


# ------------------------------------------------------------------ fitting and testing
def training_rows(first: int = 20212022) -> pd.DataFrame:
    """Weekly checkpoints with what happened in the next 28 days. `rate` is always out of sample."""
    from .backtest import week_starts
    from .cli import load_params
    sk = pickup._history()
    ck = pickup.all_checkpoints(sk, load_params())
    out = []
    for s in [x for x in sorted(ck["season"].unique()) if x >= first]:
        x = ck[ck["season"] == s]
        rate = x[["playerId", "week", "pool", "a1"]].assign(rate=pickup.predict(x, pickup.fit(ck[ck["season"] < s]))["rate"])
        g = add_usage(sk[sk["season"] == s], usage(int(s)))
        weeks = week_starts(sk, s)
        for w in x["week"].unique():
            d = changes(g, weeks[w]).join(rate[rate["week"] == w].set_index("playerId"), how="inner")
            f = g[(g["date"] >= weeks[w]) & (g["date"] < weeks[w] + pd.Timedelta(days=DAYS))].groupby("playerId")["fpts"]
            d["next"], d["n"] = f.mean(), f.size()
            d["year"] = s
            out.append(d.reset_index())
    d = pd.concat(out, ignore_index=True)
    d["gap"] = d["rate"] - d["season"]
    d = d[(d["gp"] >= MIN_GP) & (d["a1"] == 1) & (d["n"] >= 7)].reset_index(drop=True)
    d["broke"] = (d["next"] - d["season"] >= UP).astype(float)
    return d


def fit(d: pd.DataFrame, cols=None) -> dict:
    from sklearn.linear_model import LogisticRegression
    X = d[COLS].fillna(0)
    if cols is not None:                       # test only: switch the other inputs off
        X = X.assign(**{c: 0.0 for c in COLS if c not in cols})
    mu, sd = X.mean(), X.std().replace(0, 1)
    m = LogisticRegression(C=0.01, max_iter=300).fit(((X - mu) / sd).clip(-5, 5), d["broke"])
    return pickup._pack(COLS, mu, sd, m.coef_[0], m.intercept_[0])


def test(d: pd.DataFrame, years=(20252026, 20262027), top: int = 20, boots: int = 1000) -> pd.DataFrame:
    """Breakout rate of each week's top 20 (season average 0.9 to 1.9) by several rankings."""
    parts = []
    for y in years:
        a, b = d[d["year"] < y], d[d["year"] == y].copy()
        b["model gap only"] = chance(b, fit(a, COLS[:5]))
        b["breakout watch"] = chance(b, fit(a))
        parts.append(b)
    y = pd.concat(parts, ignore_index=True)
    y = y[y["season"].between(0.9, 1.9)].reset_index(drop=True)
    y["last 5 games"] = y["now_fpts"] - y["season"]
    who, i = np.unique(y["playerId"].astype(str) + y["year"].astype(str), return_inverse=True)
    W = np.random.default_rng(1).multinomial(len(who), np.full(len(who), 1 / len(who)), boots)[:, i]
    rows = {"everyone": np.ones(len(y), bool)}
    for m in ("last 5 games", "model gap only", "breakout watch"):
        rows[m] = (y.groupby(["year", "week"])[m].rank(ascending=False, method="first") <= top).to_numpy()
    out = []
    for m, k in rows.items():
        bs = (W[:, k] * y["broke"].to_numpy()[k]).sum(1) / W[:, k].sum(1)
        out.append((m, k.sum(), y["playerId"][k].nunique(), y["broke"][k].mean() * 100, *(np.percentile(bs, [2.5, 97.5]) * 100),
                    y["season"][k].mean(), y["next"][k].mean()))
    y.attrs["table"] = pd.DataFrame(out, columns=["ranked by", "picks", "players", "broke out %", "low", "high",
                                                  "season pts/gm", "next 28 days pts/gm"]).set_index("ranked by").round(2)
    return y


def main(argv):
    if "--fit" in argv or "--test" in argv:
        d = training_rows()
        if "--test" in argv:
            y = test(d)
            print(y.attrs["table"].to_string())
            q = pd.cut(y["breakout watch"], [0, .05, .1, .2, .3, .4, 1])
            print(y.groupby(q, observed=True).agg(n=("broke", "size"), said=("breakout watch", "mean"), happened=("broke", "mean")).round(3))
        if "--fit" in argv:
            done = d[d["year"] < CURRENT_SEASON]
            c = fit(done)
            c["fitted_on"] = sorted(int(v) for v in done["year"].unique())
            PARAMS_FILE.write_text(json.dumps(c))
            print("saved", PARAMS_FILE, len(done), "player-weeks")
        return
    from .cli import build_table
    day = pd.Timestamp.now().normalize()
    w = watch(build_table(day)[0], day)
    w["why"] = w["why"].str.join(" | ")
    print(w[["name", "team", "gp", "season", "rate", "now_fpts", "chance", "trend", "why"]].head(40).round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
