"""Walk-forward weekly backtest against simple baselines.

For each Monday-Sunday week, every projection uses only games before that
Monday. Baselines:
  season_avg  fantasy pts/game so far this season (last season's if 0 GP)
  last10      average of the player's last 10 games (any season)
  last_season last season's pts/game
All methods get the same schedule knowledge (team games that week).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Params, opponent_index, project_goalies, project_skaters, team_strength, per_start_points


def week_starts(df: pd.DataFrame, season: int) -> list[pd.Timestamp]:
    d = df.loc[df["season"] == season, "date"]
    first = d.min().normalize()
    first_monday = first - pd.Timedelta(days=first.weekday())
    weeks = pd.date_range(first_monday, d.max(), freq="7D")
    return list(weeks)


def _baselines(hist: pd.DataFrame, season: int) -> pd.DataFrame:
    cur = hist[hist["season"] == season].groupby("playerId")["fpts"].agg(["sum", "count"])
    prev = hist[hist["season"] == season - 10001].groupby("playerId")["fpts"].mean()
    last10 = hist.sort_values("date").groupby("playerId").tail(10).groupby("playerId")["fpts"].mean()
    b = pd.DataFrame({"last10": last10, "last_season": prev})
    b["season_avg"] = (cur["sum"] / cur["count"]).reindex(b.index)
    b["season_avg"] = b["season_avg"].fillna(b["last_season"])
    return b


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def skater_backtest(sk: pd.DataFrame, season: int, params: Params = Params(),
                    min_week_index: int = 0, pool_top: int = 300, opp_regs=None) -> pd.DataFrame:
    """Per player-week rows with each method's projection and the actual result."""
    rows = []
    weeks = week_starts(sk, season)
    for wi, ws in enumerate(weeks):
        if wi < min_week_index:
            continue
        we = ws + pd.Timedelta(days=7)
        wk = sk[(sk["date"] >= ws) & (sk["date"] < we) & (sk["season"] == season)]
        if wk.empty:
            continue
        hist = sk[sk["date"] < ws]
        proj = project_skaters(sk, ws, params).set_index("playerId")
        if proj.empty:
            continue
        base = _baselines(hist, season)
        # team games this week (schedule is known in advance)
        tg = wk.drop_duplicates(["team", "gameId"]).groupby("team").size()
        # the pool: players active in the 30 days before the week, ranked by model
        recent = hist[hist["date"] >= ws - pd.Timedelta(days=30)]["playerId"].unique()
        pool = proj.loc[proj.index.intersection(recent)]
        pool = pool.sort_values("proj_fpg", ascending=False)
        pool_ids = set(pool.head(pool_top).index)
        act = wk.groupby("playerId").agg(gp=("gameId", "count"), fpts=("fpts", "sum"))
        df = pd.DataFrame(index=list(set(pool.index)))
        df["team"] = proj["team"].reindex(df.index)
        df["grp"] = proj["grp"].reindex(df.index)
        df["team_games"] = df["team"].map(tg).fillna(0)
        df["model"] = proj["proj_fpg"].reindex(df.index)
        df["avail"] = proj["avail"].reindex(df.index)
        # opponent strength: mean opponent index over the team's games this week
        tgo = wk.drop_duplicates(["team", "gameId"])[["team", "opp"]]
        for K in (opp_regs or [params.opp_reg_games]):
            oi = opponent_index(sk, ws, K)
            col = f"oppx_{K:g}"
            if oi.empty:
                df[col] = 0.0
                continue
            m = {}
            for grp in [g for g in ("F", "D") if g in oi]:
                v = tgo["opp"].map(oi[grp]).fillna(0.0)
                m[grp] = v.groupby(tgo["team"]).mean()
            df[col] = [m[g].get(t, 0.0) if g in m else 0.0 for t, g in zip(df["team"], df["grp"])]
        df["model_opp"] = df["model"] * (1 + params.opp_weight * df[f"oppx_{(opp_regs or [params.opp_reg_games])[0]:g}"])
        for c in ["season_avg", "last10", "last_season"]:
            df[c] = base[c].reindex(df.index)
        df["gp"] = act["gp"].reindex(df.index).fillna(0)
        df["fpts"] = act["fpts"].reindex(df.index).fillna(0)
        df["in_pool"] = df.index.isin(pool_ids)
        df["week"] = ws
        df["week_index"] = wi
        df["season"] = season
        rows.append(df.reset_index(names="playerId"))
    return pd.concat(rows, ignore_index=True)


METHODS = ["model", "season_avg", "last10", "last_season"]


def summarize_skaters(bt: pd.DataFrame, pool_only: bool = True, pairs: int = 20000, seed: int = 0) -> pd.DataFrame:
    d = bt[bt["in_pool"]] if pool_only else bt
    METHODS = (["model_opp"] if "model_opp" in d else []) + globals()["METHODS"]
    # fill a missing baseline with the model's league-average-ish fallback so every
    # method is scored on exactly the same player-weeks
    pos_mean = d.groupby("grp")["model"].transform("mean")
    filled = {m: d[m].fillna(pos_mean) for m in METHODS}
    played = d["gp"] > 0
    res = []
    rng = np.random.default_rng(seed)
    # pairwise decisions: two same-position players with games in the same week
    dp = d[played]
    idx_a, idx_b = [], []
    for (_, _), g in dp.groupby(["week", "grp"]):
        if len(g) < 2:
            continue
        k = max(1, int(pairs * len(g) / len(dp)))
        a = rng.choice(g.index, k)
        b = rng.choice(g.index, k)
        keep = a != b
        idx_a.extend(a[keep]); idx_b.extend(b[keep])
    idx_a, idx_b = np.array(idx_a), np.array(idx_b)
    for m in METHODS:
        p = filled[m]
        per_game_actual = d.loc[played, "fpts"] / d.loc[played, "gp"]
        err_pg = (p[played] - per_game_actual)
        w = d.loc[played, "gp"]
        mae_pg = float((err_pg.abs() * w).sum() / w.sum())
        weekly_proj = p * d["team_games"] * (d["avail"] if m.startswith("model") else 1.0)
        mae_wk = float((weekly_proj - d["fpts"]).abs().mean())
        sp = float(np.mean([_spearman(g_p, g_a) for (_, g_p), (_, g_a) in
                            zip(weekly_proj.groupby(d["week"]), d["fpts"].groupby(d["week"]))]))
        # decision accuracy on per-game value, games-weighted actuals
        pa = per_game_actual
        da = (p.loc[idx_a].to_numpy() > p.loc[idx_b].to_numpy()) == (pa.loc[idx_a].to_numpy() > pa.loc[idx_b].to_numpy())
        ties = pa.loc[idx_a].to_numpy() == pa.loc[idx_b].to_numpy()
        res.append({"method": m, "mae_per_game": mae_pg, "mae_weekly_total": mae_wk,
                    "weekly_rank_corr": sp, "pick_better_player_pct": float(da[~ties].mean() * 100)})
    out = pd.DataFrame(res).set_index("method")
    out.attrs["n_player_weeks"] = int(len(d))
    out.attrs["n_pairs"] = int(len(idx_a))
    return out


def goalie_backtest(gk: pd.DataFrame, teams: pd.DataFrame, season: int, params: Params = Params()) -> pd.DataFrame:
    rows = []
    for ws in week_starts(gk, season):
        we = ws + pd.Timedelta(days=7)
        wk = gk[(gk["date"] >= ws) & (gk["date"] < we) & (gk["season"] == season) & (gk["gamesStarted"] > 0)]
        if wk.empty:
            continue
        proj = project_goalies(gk, teams, ws, params).set_index("playerId")
        ts = team_strength(teams, ws, params)
        hist = gk[(gk["date"] < ws) & (gk["gamesStarted"] > 0)]
        cur = hist[hist["season"] == season].groupby("playerId")["fpts"].mean()
        last10 = hist.sort_values("date").groupby("playerId").tail(10).groupby("playerId")["fpts"].mean()
        prev = hist[hist["season"] == season - 10001].groupby("playerId")["fpts"].mean()
        for _, r in wk.iterrows():
            pid = r["playerId"]
            if pid not in proj.index:
                continue
            pr = proj.loc[pid]
            opp_wp = ts["win_pct"].get(r["opp"], 0.5) if len(ts) else 0.5
            m_opp = float(per_start_points(pr["sv_proj"], pr["sa_pg"], pr["win_pct"], opp_wp, pr["_lg_otl"], pr["_so_cal"]))
            rows.append({"week": ws, "playerId": pid, "actual": r["fpts"], "model": pr["proj_fp_start"],
                         "model_opp": m_opp,
                         "season_avg": cur.get(pid, prev.get(pid, np.nan)), "last10": last10.get(pid, np.nan),
                         "last_season": prev.get(pid, np.nan)})
    return pd.DataFrame(rows)


def summarize_goalies(bt: pd.DataFrame) -> pd.DataFrame:
    res = []
    lg = bt["actual"].mean()
    for m in ["model", "model_opp", "season_avg", "last10", "last_season"]:
        p = bt[m].fillna(lg)
        res.append({"method": m, "mae_per_start": float((p - bt["actual"]).abs().mean()),
                    "corr": float(p.corr(bt["actual"]))})
    out = pd.DataFrame(res).set_index("method")
    out.attrs["n_starts"] = len(bt)
    return out
