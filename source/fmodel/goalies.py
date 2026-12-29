"""Learned goalie forecast: points per start, and the share of his team's games a goalie will start.

The goalie half of pickup.py. Two small linear models, fitted on every week of past seasons (each week is a
checkpoint that sees only earlier games):

  rate    ridge regression for rest-of-season pts/start against the league average, from save % against the
          league in each of the last three seasons, his team's shots and goals for and against this season
          and last, and the older projection (model.project_goalies)
  share   logistic regression for the share of team games he starts, from the last 5, 10, 20 and all games
          this season, his workload in the last two seasons, and the goalies he splits the net with. One
          model for the next 7 days, one for the rest of the season.

Weights live in reports/goalie_params.json, so daily use needs only numpy and pandas.
  python -m fmodel.goalies --fit     refit once a season completes (needs scikit-learn)
  python -m fmodel.goalies --test    held-out test
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CURRENT_SEASON, ROOT, prev_season
from .model import Params, project_goalies

PARAMS_FILE = ROOT / "reports" / "goalie_params.json"
FIRST_SEASON = 20122013
K_SV, K_GP = 600.0, 12.0          # shots and starts of league-average play mixed into small samples


def _logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def features(gk: pd.DataFrame, tm: pd.DataFrame, as_of, params: Params, proj: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per goalie who has played this season, from games before `as_of` only."""
    as_of = pd.Timestamp(as_of)
    gk, tm = gk[gk["date"] < as_of], tm[tm["date"] < as_of]
    season = int(gk["season"].max())
    first = prev_season(season, 3)
    gk, tm = gk[gk["season"] >= first].sort_values(["date", "gameId"]), tm[tm["season"] >= first].sort_values(["date", "gameId"])
    if proj is None:
        proj = project_goalies(gk, tm, as_of, params)
    pr = proj.set_index("playerId")
    pr = pr[pr.index.isin(gk.loc[gk["season"] == season, "playerId"])]
    d = pd.DataFrame({"name": pr["name"], "team": pr["team"], "live": pr["proj_fp_start"], "live_share": pr["start_share"]})

    st = gk[gk["gamesStarted"] > 0]
    seasons = [season, prev_season(season), prev_season(season, 2)]
    lg_sv = gk.groupby("season")["saves"].sum() / gk.groupby("season")["shotsAgainst"].sum()
    saa = gk["saves"] - gk["shotsAgainst"] * gk["season"].map(lg_sv)          # saves above a league-average goalie
    n0 = int((st["season"] == season).sum())
    lgp = st.groupby("season")["fpts"].mean()
    # league pts/start now: this season so far, steadied by last season early on
    d["lg"] = (lgp[season] * n0 + lgp.get(seasons[1], lgp[season]) * 300) / (n0 + 300)
    ngames = tm.groupby(["season", "team"]).size()
    lgt = tm.groupby("season")[["shotsAgainst", "goalsAgainst", "goalsFor"]].mean()
    for k, s in enumerate(seasons):
        m = gk["season"] == s
        sa, up = gk[m].groupby("playerId")["shotsAgainst"].sum(), saa[m].groupby(gk.loc[m, "playerId"]).sum()
        d[f"sv{k}"] = 1000 * (up / (sa + K_SV)).reindex(d.index).fillna(0)
        g = st[st["season"] == s].groupby("playerId")["fpts"].agg(["sum", "size"]).reindex(d.index).fillna(0)
        d[f"pts{k}"] = (g["sum"] - g["size"] * lgp.get(s, 0)) / (g["size"] + K_GP)
        d[f"gs{k}"] = g["size"]
        if k:                                       # workload: starts per game of a full season's schedule
            d[f"work{k}"] = g["size"] / max(float(ngames[s].median()) if s in ngames.index.levels[0] and s in lgp.index else 82, 1)
        if k < 2:
            t = tm[tm["season"] == s]
            for c in ("shotsAgainst", "goalsAgainst", "goalsFor"):
                a = t.groupby("team")[c].agg(["sum", "size"])
                v = (a["sum"] - a["size"] * (lgt.loc[s, c] if s in lgt.index else 0)) / (a["size"] + K_GP)
                d[f"t{k}_{c}"] = d["team"].map(v).fillna(0)
    d["sv_all"] = 1000 * (saa.groupby(gk["playerId"]).sum() / (gk.groupby("playerId")["shotsAgainst"].sum() + 1500)).reindex(d.index)
    d["exper"] = np.log1p(st.groupby("playerId").size().reindex(d.index).fillna(0))

    # start share over the team's recent games, counted only since he joined the team
    cur, cst = tm[tm["season"] == season], st[st["season"] == season]
    mine = cst.groupby("playerId")["gameId"].apply(set).to_dict()
    joined = gk[gk["season"] == season].groupby(["playerId", "team"])["date"].min().to_dict()
    games = {t: list(zip(g["gameId"], g["date"])) for t, g in cur.groupby("team")}
    out = {}
    for pid, t in d["team"].items():
        g, me = games.get(t, []), mine.get(pid, set())
        hit = [gid in me for gid, _ in g]
        since = [h for h, (_, dt) in zip(hit, g) if dt >= joined.get((pid, t), dt)]
        row = {f"l{n}": (sum(hit[-n:]) + 0.5) / (min(len(hit), n) + 1) for n in (3, 5, 10, 20)}
        row["season"] = (len(me) + 0.5) / (len(g) + 1)
        row["since"] = (sum(since) + 0.5) / (len(since) + 1)
        row["last"] = float(hit[-1]) if hit else 0.0
        idle = next((i for i, h in enumerate(reversed(hit)) if h), len(hit))
        row["idle"], row["tgp"] = min(idle, 20), len(g)
        out[pid] = row
    d = d.join(pd.DataFrame(out).T.astype(float))
    d["skill"] = d["sv0"] + d["sv1"] + 0.5 * d["sv2"]
    seen = gk[gk["season"] == season].groupby("playerId")["date"].max()
    d["days"] = (as_of - seen.reindex(d.index)).dt.days.clip(upper=60)
    # the best rival for the same net
    for c in ("l10", "l3", "season", "work1", "skill"):
        d[f"r_{c}"] = 0.0
    for t, g in d.groupby("team"):
        for pid in g.index:
            o = g.drop(pid)
            o = o[o["days"] <= 45]
            if len(o):
                b = o.loc[(o["l10"] + 0.5 * o["season"] + 0.5 * o["work1"]).idxmax()]
                for c in ("l10", "l3", "season", "work1", "skill"):
                    d.loc[pid, f"r_{c}"] = b[c]
    d["n_rivals"] = d["team"].map((d["l20"] > 0.06).groupby(d["team"]).sum()).fillna(1) - 1
    return d


RATE_COLS = ["live_rel", "sv0", "sv1", "sv2", "sv_all", "pts0", "pts1", "exper", "work1", "season",
             "t0_shotsAgainst", "t0_goalsAgainst", "t0_goalsFor", "t1_shotsAgainst", "t1_goalsAgainst", "t1_goalsFor"]
SHARE_COLS = ["x_l3", "x_l5", "x_l10", "x_l20", "x_season", "x_since", "last", "idle", "work1", "work2", "skill", "exper",
              "r_l10", "r_l3", "r_season", "r_work1", "r_skill", "n_rivals", "early", "early_l10", "early_season", "early_work1", "early_r_work1"]


def _rate_design(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(live_rel=d["live"] - d["lg"])[RATE_COLS]


def _share_design(d: pd.DataFrame) -> pd.DataFrame:
    x = d.assign(**{f"x_{c}": _logit(d[c]) for c in ("l3", "l5", "l10", "l20", "season", "since")})
    x["early"] = 15 / (15 + d["tgp"])
    for c in ("l10", "season"):
        x[f"early_{c}"] = x["early"] * x[f"x_{c}"]
    for c in ("work1", "r_work1"):
        x[f"early_{c}"] = x["early"] * d[c]
    return x[SHARE_COLS]


def _z(X: pd.DataFrame, c: dict) -> np.ndarray:
    return np.nan_to_num((X[c["cols"]].to_numpy(float) - c["mean"]) / np.array(c["sd"])).clip(-6, 6)


def predict(d: pd.DataFrame, coefs: dict) -> pd.DataFrame:
    """Index as `d`; columns g_rate (pts/start), share_week, share_ros."""
    r = coefs["rate"]
    out = pd.DataFrame({"g_rate": d["lg"] + r["intercept"] + _z(_rate_design(d), r) @ np.array(r["coef"])}, index=d.index)
    X = _share_design(d)
    net = [d[c] for c in ("season_id", "week", "team") if c in d]          # test tables hold many weeks
    for k in ("share_week", "share_ros"):
        c = coefs[k]
        p = pd.Series(1 / (1 + np.exp(-(c["intercept"] + _z(X, c) @ np.array(c["coef"])))), index=d.index)
        out[k] = p / p.groupby(net).transform("sum").clip(lower=1.0)     # one net per team
    return out


def load_coefs() -> dict | None:
    return json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else None


# ------------------------------------------------------------------ fitting
def _scaler(X: pd.DataFrame) -> dict:
    sd = X.std().replace(0, 1)
    return dict(cols=list(X.columns), mean=[float(v) for v in X.mean()], sd=[float(v) for v in sd])


def fit(d: pd.DataFrame, alpha: float = 30000.0, C: float = 0.1) -> dict:
    from sklearn.linear_model import LogisticRegression, Ridge
    t = d[d["n_ros"] > 0]
    X = _rate_design(t)
    c = _scaler(X)
    m = Ridge(alpha=alpha).fit(_z(X, c), t["pts_ros"] / t["n_ros"] - t["lg_ros"], sample_weight=t["n_ros"])
    out = {"rate": dict(c, coef=[float(v) for v in m.coef_], intercept=float(m.intercept_))}
    for k, sfx, least in (("share_week", "week", 1), ("share_ros", "ros", 10)):
        t = d[d[f"g_{sfx}"] >= least]
        X, G = _share_design(t), t[f"g_{sfx}"].to_numpy(float)
        N = np.minimum(t[f"n_{sfx}"].to_numpy(float), G)
        c = _scaler(X)
        Z = _z(X, c)
        w = np.r_[N, G - N] / (G.mean())
        m = LogisticRegression(C=C, max_iter=500).fit(np.r_[Z, Z], np.r_[np.ones(len(Z)), np.zeros(len(Z))], sample_weight=w)
        out[k] = dict(c, coef=[float(v) for v in m.coef_[0]], intercept=float(m.intercept_[0]))
    return out


def _checkpoint(job):
    gk, tm, week, i, season, params = job
    f = features(gk, tm, week, params)
    a = gk[(gk["season"] == season) & (gk["date"] >= week) & (gk["gamesStarted"] > 0)]
    ta = tm[(tm["season"] == season) & (tm["date"] >= week)]
    for sfx, end in (("week", week + pd.Timedelta(days=7)), ("ros", pd.Timestamp("2100-01-01"))):
        g = a[a["date"] < end].groupby("playerId")["fpts"].agg(["sum", "size"]).reindex(f.index).fillna(0)
        f[f"pts_{sfx}"], f[f"n_{sfx}"] = g["sum"], g["size"]
        f[f"g_{sfx}"] = f["team"].map(ta[ta["date"] < end].groupby("team").size()).fillna(0)
    f["lg_ros"] = a["fpts"].mean() if len(a) else np.nan
    return f.reset_index().assign(season_id=season, week=i, date=week)


def history(refresh_current: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Goalie and team tables since FIRST_SEASON; older seasons are downloaded once and saved."""
    from .data import TABLE_DIR, normalize_goalie_rows, team_games
    from .nhlapi import Client
    G, T, s = [], [], FIRST_SEASON
    while s <= CURRENT_SEASON:
        pg, pt = TABLE_DIR / f"goalies_{s}.csv.gz", TABLE_DIR / f"teams_{s}.csv.gz"
        if not pg.exists():
            g = normalize_goalie_rows(Client().stats_report("goalie", "summary", s), s)
            g.to_csv(pg, index=False)
            team_games(g).to_csv(pt, index=False)
        G.append(pd.read_csv(pg, parse_dates=["date"]))
        T.append(pd.read_csv(pt, parse_dates=["date"]))
        s = prev_season(s, -1)
    return pd.concat(G, ignore_index=True), pd.concat(T, ignore_index=True)


def checkpoints(gk, tm, params, workers: int = 4) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    from .backtest import week_starts
    jobs = []
    for s in sorted(gk["season"].unique())[1:]:
        near = lambda x: x[(x["season"] >= prev_season(s, 3)) & (x["season"] <= s)]  # noqa: E731
        g, t = near(gk), near(tm)
        for i, w in enumerate(week_starts(gk, s)):
            if (g["date"][g["season"] == s] < w).any():
                jobs.append((g, t, w, i, s, params))
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(list(ex.map(_checkpoint, jobs, chunksize=8)), ignore_index=True)


def held_out(d: pd.DataFrame, seasons) -> pd.DataFrame:
    """Checkpoints for `seasons` with forecasts from weights fitted on earlier seasons only."""
    return pd.concat([t.join(predict(t, fit(d[d["season_id"] < s]))) for s in seasons
                      for t in [d[d["season_id"] == s]]], ignore_index=True)


def run(seasons=(20232024, 20242025, 20252026, 20262027)):
    """Picks the better of two goalies on total points: live (share of last 10 starts) against the learned share, with
    the same pts/start; then the learned pts/start, which missed the bar and is not used."""
    from .cli import load_params
    from .picktest import pair_scores
    d = checkpoints(*history(), load_params())
    d = d[(d["season"] >= 0.2) | (d["l10"] >= 0.2) | (d["work1"] >= 0.3)]      # goalies who matter: 20%+ of starts
    t = held_out(d, seasons).assign(grp="G")
    for sfx, least, name in (("week", 1, "next 7 days"), ("ros", 10, "rest of season")):
        q = t[t[f"g_{sfx}"] >= least]
        g, real = q[f"g_{sfx}"], (q[f"n_{sfx}"] / q[f"g_{sfx}"]).clip(upper=1)
        q = q.assign(season=q["season_id"], old=q["live"] * q["live_share"] * g, shares=q["live"] * q[f"share_{sfx}"] * g,
                     both=q["g_rate"] * q[f"share_{sfx}"] * g)
        print(f"\n{name}: share of team games started, average miss: last-10 share "
              f"{np.average((q['live_share'] - real).abs(), weights=g):.3f}, learned {np.average((q[f'share_{sfx}'] - real).abs(), weights=g):.3f}")
        print(pair_scores(q, ["old", "shares", "both"], f"pts_{sfx}", "old").round(2).to_string())
    q = t[t["n_ros"] >= 10]
    q = q.assign(season=q["season_id"], per_start=q["pts_ros"] / q["n_ros"])
    print("\nrest of season, points per start\n" + pair_scores(q, ["live", "g_rate"], "per_start", "live").round(2).to_string())


if __name__ == "__main__":
    import sys
    if "--fit" in sys.argv:
        from .cli import load_params
        d = checkpoints(*history(), load_params())
        PARAMS_FILE.write_text(json.dumps(fit(d[d["season_id"] < CURRENT_SEASON]), indent=1))
        print("saved", PARAMS_FILE)
    elif "--test" in sys.argv:
        run()
    else:
        print(__doc__)
