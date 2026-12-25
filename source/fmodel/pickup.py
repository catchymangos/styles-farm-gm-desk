"""Learned skater projection: points per game, and how many of his team's games a player will dress for.

Two small linear models, fitted on every week of the completed seasons since 2020-21 (each week is a
checkpoint that sees only earlier games):

  rate    ridge regression on top of project_skaters: this season, the last two seasons and four recency
          averages (4, 12, 35 and 100 games) of every scoring stat and ice time. Predicts pts/gm for the
          rest of the season.
  avail   logistic regression on games dressed lately, games missed in a row, games played this season
          and in the last two, and ice time. One model for the next 7 days, one for the rest of the season.

Weights live in reports/pickup_params.json, so daily use needs only numpy and pandas. Refit once a season
completes:  python -m fmodel.pickup --fit   (needs scikit-learn; downloads older seasons the first time)
Held-out test: python -m fmodel.pickup --test   (reports/pickup-model-2026-12-22.md)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CURRENT_SEASON, ROOT, prev_season
from .model import Params, _norm_pos, project_skaters
from .stack import toi_trend

PARAMS_FILE = ROOT / "reports" / "pickup_params.json"
FIRST_SEASON = 20182019          # oldest season used as history
STATS = ["fpts", "peri", "offp", "goals", "assists", "ppPoints", "shots", "hits", "blockedShots", "toi"]
HALF_LIVES = (4, 12, 35, 100)    # in games
PROJ = ["goals", "assists", "ppPoints", "shots", "hits", "blockedShots"]
BY_GP = ["model", "s0_fpts", "s0_toi", "s0_shots", "s0_peri", "s0_offp", "s1_fpts", "e35_fpts", "e100_fpts", "e35_toi"]
HISTORY_DAYS = 1200
RATE_COLS = (["model", "avail", "toi_proj", "sh_pct_proj"] + [f"p_{c}" for c in PROJ] + ["gp", "gp1", "gp2"]
             + [f"{p}_{c}" for p in ["s0", "s1", "s2"] + [f"e{h}" for h in HALF_LIVES] for c in STATS]
             + ["dtoi", "ngames", "days_since", "newteam", "idyear", "isC"])


def features(sk: pd.DataFrame, as_of, params: Params, proj: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per skater who has played this season, from games before `as_of` only."""
    as_of = pd.Timestamp(as_of)
    past = sk[sk["date"] < as_of]
    season = int(past["season"].max())
    if proj is None:
        proj = project_skaters(past[past["season"] >= prev_season(season, 3)], as_of, params)
    pr = proj.set_index("playerId")
    cur = past[past["season"] == season]
    pr = pr[pr.index.isin(cur["playerId"])]
    h = past[past["playerId"].isin(pr.index) & (past["date"] >= as_of - pd.Timedelta(days=HISTORY_DAYS))]
    h = h.sort_values(["date", "gameId"])
    h = h.assign(peri=0.5 * h["blockedShots"].fillna(0) + 0.1 * h["hits"].fillna(0) + 0.1 * h["shots"].fillna(0))
    h["offp"] = h["fpts"] - h["peri"]
    pid = h["playerId"].to_numpy()
    X = h[STATS].fillna(0).to_numpy(float)

    d = {"model": pr["proj_fpg_raw"] if "proj_fpg_raw" in pr else pr["proj_fpg"], "grp": pr["grp"], "pos": pr["pos"],
         "team": pr["team"], "avail": pr["avail"], "toi_proj": pr["toi_proj"], "sh_pct_proj": pr["sh_pct_proj"]}
    for c in PROJ:
        d[f"p_{c}"] = pr[f"p_{c}"]
    for k, (n, s) in enumerate([("gp", season), ("gp1", prev_season(season)), ("gp2", prev_season(season, 2))]):
        m = (h["season"] == s).to_numpy()
        g = pd.DataFrame(X[m], columns=STATS).groupby(pid[m])
        d[n] = g.size()
        for c, v in g.mean().items():
            d[f"s{k}_{c}"] = v
    back = h.groupby("playerId").cumcount(ascending=False).to_numpy()
    for hl in HALF_LIVES:
        w = 0.5 ** (back / hl)
        e = pd.DataFrame(X * w[:, None], columns=STATS).groupby(pid).sum().div(pd.Series(w).groupby(pid).sum(), axis=0)
        for c in STATS:
            d[f"e{hl}_{c}"] = e[c]
    d["dtoi"] = toi_trend(past, season)
    by = h.groupby("playerId")
    d["ngames"] = by.size()
    d["days_since"] = (as_of - by["date"].max()).dt.days
    last_team = h[h["season"] == prev_season(season)].groupby("playerId")["team"].last()
    out = pd.DataFrame({k: pd.Series(v).reindex(pr.index) for k, v in d.items()}, index=pr.index)
    for c in ("gp", "gp1", "gp2", "dtoi"):
        out[c] = out[c].fillna(0)
    lt = last_team.reindex(out.index)
    out["newteam"] = ((out["team"] != lt) & lt.notna()).astype(float)
    out["idyear"] = (out.index - 8470000) / 1000 - (season // 10000 - 2005)   # NHL ids run by draft year: an age proxy
    out["isC"] = (out["pos"] == "C").astype(float)
    return out.join(_dressed(cur, out["team"]))


def _dressed(cur: pd.DataFrame, team: pd.Series) -> pd.DataFrame:
    """Which of his team's games (since he joined it) each player dressed for, most recent first."""
    tg = cur.drop_duplicates(["team", "gameId"]).sort_values(["date", "gameId"])
    games = {t: (g["gameId"].to_numpy(), g["date"].to_numpy()) for t, g in tg.groupby("team")}
    played = cur.groupby("playerId")["gameId"].apply(set).to_dict()
    joined = cur.groupby(["playerId", "team"])["date"].min().to_dict()
    rows = {}
    for p, t in team.items():
        ids, dates = games[t]
        mine = played[p]
        y = [g in mine for g in ids[dates >= np.datetime64(joined[(p, t)])]][::-1]
        missed = next((i for i, v in enumerate(y) if v), len(y))
        run = next((i for i, v in enumerate(y) if not v), len(y))
        rows[p] = (float(y[0]), np.mean(y[:3]), np.mean(y[:10]), np.mean(y[:25]), missed, min(run, 40),
                   min(len(mine) / len(ids), 1.0))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["a1", "a3", "a10", "a25", "missed", "runlen", "ashare"])


def _rate_design(d: pd.DataFrame) -> pd.DataFrame:
    x = d[RATE_COLS].astype(float).copy()
    for k in (1, 2):     # a season of under 15 games says little: use the long-run average instead
        for c in STATS:
            x[f"s{k}_{c}"] = x[f"s{k}_{c}"].where(d[f"gp{k}"] >= 15).fillna(d[f"e100_{c}"])
    g = np.log(d["gp"].clip(lower=1) / 20)
    return pd.concat([x, x[BY_GP].mul(g, axis=0).add_prefix("g_")], axis=1)


def _avail_design(d: pd.DataFrame) -> pd.DataFrame:
    lm, now = np.log1p(d["missed"]), (d["missed"] == 0).astype(float)
    reg, lgp = (d["gp1"] / 82).clip(0, 1), np.log(d["gp"].clip(lower=1))
    toi = ((d["e12_toi"] / 60 - np.where(d["grp"] == "D", 19.5, 14.5)) / 4).clip(-2.5, 2.5)
    return pd.DataFrame({
        "a1": d["a1"], "a3": d["a3"], "a10": d["a10"], "a25": d["a25"], "lm": lm, "lm2": lm ** 2,
        "run": np.log1p(d["runlen"]), "share": d["ashare"], "gp1": reg, "gp2": (d["gp2"] / 82).clip(0, 1),
        "toi": toi, "toi_now": toi * now, "lm_gp1": lm * reg, "lm_toi": lm * toi, "lgp": lgp,
        "share_lgp": d["ashare"] * lgp, "model": d["model"], "isD": (d["grp"] == "D").astype(float)}).fillna(0)


def predict(d: pd.DataFrame, coefs: dict) -> pd.DataFrame:
    """Columns rate, avail_week, avail_ros for a features() table."""
    out = pd.DataFrame(index=d.index, columns=["rate", "avail_week", "avail_ros"], dtype=float)
    X = _rate_design(d)
    for grp, c in coefs["rate"].items():
        m = (d["grp"] == grp).to_numpy()
        z = ((X.loc[m, c["cols"]] - c["mean"]) / c["sd"]).fillna(0).clip(-6, 6)
        out.loc[m, "rate"] = d.loc[m, "model"] + z.to_numpy() @ np.array(c["coef"]) + c["intercept"]
    A = _avail_design(d)
    for k in ("avail_week", "avail_ros"):
        c = coefs[k]
        z = ((A[c["cols"]] - c["mean"]) / c["sd"]).to_numpy() @ np.array(c["coef"]) + c["intercept"]
        out[k] = 1 / (1 + np.exp(-z))
    return out


def load_coefs() -> dict | None:
    return json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else None


# ------------------------------------------------------------------ fitting and testing
def checkpoints(sk: pd.DataFrame, params: Params, season: int, workers: int = 4) -> pd.DataFrame:
    """features() for every week of a season plus what happened next."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from .backtest import week_starts
    weeks = list(enumerate(week_starts(sk, season)))[1:]
    sub = sk[(sk["season"] <= season) & (sk["season"] >= prev_season(season, 4))]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(partial(_checkpoint, sub, params, season), weeks, chunksize=4))
    return pd.concat([p for p in parts if p is not None], ignore_index=True)


def _checkpoint(sk, params, season, wk):
    wi, ws = wk
    now = sk[sk["season"] == season]
    fut = now[now["date"] >= ws]
    if fut.empty or len(fut) == len(now):
        return None
    d = features(sk, ws, params)
    d = d[d["days_since"] <= 30].copy()
    tg = fut.drop_duplicates(["team", "gameId"])
    end = ws + pd.Timedelta(days=7)
    for sfx, f, t in (("week", fut[fut["date"] < end], tg[tg["date"] < end]), ("ros", fut, tg)):
        a = f.groupby("playerId")["fpts"].agg(["sum", "count"])
        d[f"pts_{sfx}"], d[f"n_{sfx}"] = a["sum"], a["count"]
        d[f"g_{sfx}"] = d["team"].map(t.groupby("team").size())
        for c in (f"pts_{sfx}", f"n_{sfx}", f"g_{sfx}"):
            d[c] = d[c].fillna(0)
    # the 300 most relevant skaters, ranked without the model so no method picks its own test
    last = d["s1_fpts"].fillna(0.8 * d["s0_fpts"])
    d["pool"] = ((d["s0_fpts"] * d["gp"] + 20 * last) / (d["gp"] + 20)).rank(ascending=False) <= 300
    d["season"], d["week"] = season, wi
    return d.reset_index(names="playerId")


def fit(d: pd.DataFrame) -> dict:
    from sklearn.linear_model import LogisticRegression, Ridge
    out = {"rate": {}}
    r = d[d["n_ros"] > 0]
    X, y = _rate_design(r), r["pts_ros"] / r["n_ros"] - r["model"]
    w = r["n_ros"] / (r["n_ros"] + 15) * np.where(r["pool"], 1.0, 0.4)
    for grp in ("F", "D"):
        m = (r["grp"] == grp).to_numpy()
        mu, sd = X[m].mean(), X[m].std().replace(0, 1)
        f = Ridge(alpha=3000).fit(((X[m] - mu) / sd).fillna(0), y[m], sample_weight=w[m])
        out["rate"][grp] = _pack(X.columns, mu, sd, f.coef_, f.intercept_)
    for k, sfx, least in (("avail_week", "week", 1), ("avail_ros", "ros", 10)):
        t = d[d[f"g_{sfx}"] >= least]
        A = _avail_design(t)
        mu, sd = A.mean(), A.std().replace(0, 1)
        Z = ((A - mu) / sd).to_numpy()
        g = t[f"g_{sfx}"].to_numpy(float)
        n = np.minimum(t[f"n_{sfx}"].to_numpy(float), g)
        w = np.where(t["pool"], 1.0, 0.3)
        f = LogisticRegression(C=1, max_iter=500).fit(np.vstack([Z, Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))],
                                                      sample_weight=np.r_[n * w, (g - n) * w])
        out[k] = _pack(A.columns, mu, sd, f.coef_[0], f.intercept_[0])
    return out


def _pack(cols, mu, sd, coef, intercept):
    r = lambda v: [float(f"{x:.6g}") for x in v]  # noqa: E731
    return {"cols": list(cols), "mean": r(mu), "sd": r(sd), "coef": r(coef), "intercept": float(intercept)}


def _history():
    """Skater games of every season since FIRST_SEASON (older seasons are downloaded once)."""
    from .data import TABLE_DIR, build_season
    parts = []
    for k in range(CURRENT_SEASON // 10000 - FIRST_SEASON // 10000, -1, -1):
        s = prev_season(CURRENT_SEASON, k)
        f = TABLE_DIR / f"skaters_{s}.csv.gz"
        parts.append(pd.read_csv(f, parse_dates=["date"]) if f.exists() else build_season(s)["skaters"])
    sk = pd.concat(parts, ignore_index=True)
    sk["grp"] = sk["pos"].map(_norm_pos)
    return sk


def all_checkpoints(sk, params, first=20202021, last=CURRENT_SEASON):
    seasons = [s for s in sorted(sk["season"].unique()) if first <= s <= last]
    return pd.concat([checkpoints(sk, params, int(s)) for s in seasons], ignore_index=True)


def fit_and_save():
    from .cli import load_params
    d = all_checkpoints(_history(), load_params(), last=prev_season(CURRENT_SEASON))
    c = fit(d)
    c["fitted_on"], c["rows"] = sorted(int(s) for s in d["season"].unique()), len(d)
    PARAMS_FILE.write_text(json.dumps(c))
    return c


if __name__ == "__main__":
    import sys
    if "--fit" in sys.argv:
        c = fit_and_save()
        print("fitted on", c["fitted_on"], c["rows"], "player-weeks ->", PARAMS_FILE)
    elif "--test" in sys.argv:
        from .picktest import run
        run()
    else:
        print(__doc__)
