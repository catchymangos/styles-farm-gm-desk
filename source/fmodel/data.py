"""Build tidy game-level tables from raw NHL API rows."""
from __future__ import annotations

import pandas as pd

from .config import DATA_DIR
from .nhlapi import Client
from .scoring import goalie_points, skater_points

TABLE_DIR = DATA_DIR / "tables"


def _pick(row: dict, *keys, default=None):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def normalize_skater_rows(summary: list[dict], realtime: list[dict], season: int) -> pd.DataFrame:
    rt = {}
    for r in realtime:
        rt[(r["playerId"], r["gameId"])] = r
    out = []
    for s in summary:
        key = (s["playerId"], s["gameId"])
        r = rt.get(key, {})
        out.append({
            "season": season,
            "gameId": s["gameId"],
            "date": _pick(s, "gameDate"),
            "playerId": s["playerId"],
            "name": _pick(s, "skaterFullName", "playerFullName", "lastName", default=""),
            "pos": _pick(s, "positionCode", default="?"),
            "team": _pick(s, "teamAbbrev", "teamAbbrevs", default="?"),
            "opp": _pick(s, "opponentTeamAbbrev", default="?"),
            "home": _pick(s, "homeRoad", default="?"),
            "goals": _pick(s, "goals", default=0),
            "assists": _pick(s, "assists", default=0),
            "ppPoints": _pick(s, "ppPoints", default=0),
            "shPoints": _pick(s, "shPoints", default=0),
            "shots": _pick(s, "shots", default=0),
            "toi": _pick(s, "timeOnIcePerGame", "timeOnIce", default=None),
            "hits": _pick(r, "hits", default=None),
            "blockedShots": _pick(r, "blockedShots", default=None),
            "has_realtime": bool(r),
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ["goals", "assists", "ppPoints", "shPoints", "shots", "hits", "blockedShots", "toi"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["fpts"] = skater_points(df)
    return df.sort_values(["date", "gameId", "playerId"]).reset_index(drop=True)


def normalize_goalie_rows(rows: list[dict], season: int) -> pd.DataFrame:
    out = []
    for g in rows:
        out.append({
            "season": season,
            "gameId": g["gameId"],
            "date": _pick(g, "gameDate"),
            "playerId": g["playerId"],
            "name": _pick(g, "goalieFullName", "playerFullName", default=""),
            "team": _pick(g, "teamAbbrev", "teamAbbrevs", default="?"),
            "opp": _pick(g, "opponentTeamAbbrev", default="?"),
            "gamesStarted": _pick(g, "gamesStarted", default=0),
            "wins": _pick(g, "wins", default=0),
            "losses": _pick(g, "losses", default=0),
            "otLosses": _pick(g, "otLosses", default=0),
            "goalsAgainst": _pick(g, "goalsAgainst", default=0),
            "saves": _pick(g, "saves", default=0),
            "shotsAgainst": _pick(g, "shotsAgainst", default=0),
            "shutouts": _pick(g, "shutouts", default=0),
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ["gamesStarted", "wins", "losses", "otLosses", "goalsAgainst", "saves", "shotsAgainst", "shutouts"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["fpts"] = goalie_points(df)
    return df.sort_values(["date", "gameId", "playerId"]).reset_index(drop=True)


def team_games(goalies: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, derived from goalie rows."""
    g = goalies.groupby(["season", "gameId", "date", "team", "opp"], as_index=False).agg(
        shotsAgainst=("shotsAgainst", "sum"), goalsAgainst=("goalsAgainst", "sum"),
        win=("wins", "max"), otl=("otLosses", "max"))
    gf = g[["gameId", "team", "goalsAgainst"]].rename(columns={"team": "opp", "goalsAgainst": "goalsFor"})
    g = g.merge(gf, on=["gameId", "opp"], how="left")
    return g.sort_values(["date", "gameId", "team"]).reset_index(drop=True)


def build_season(season: int, client: Client | None = None, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Fetch (or load cached) skater, goalie and team-game tables for a season."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {k: TABLE_DIR / f"{k}_{season}.csv.gz" for k in ("skaters", "goalies", "teams")}
    if not refresh and all(p.exists() for p in paths.values()):
        return load_season(season)
    client = client or Client()
    summ = client.stats_report("skater", "summary", season)
    real = client.stats_report("skater", "realtime", season)
    goal = client.stats_report("goalie", "summary", season)
    sk = normalize_skater_rows(summ, real, season)
    gk = normalize_goalie_rows(goal, season)
    tg = team_games(gk)
    sk.to_csv(paths["skaters"], index=False)
    gk.to_csv(paths["goalies"], index=False)
    tg.to_csv(paths["teams"], index=False)
    return {"skaters": sk, "goalies": gk, "teams": tg}


def load_season(season: int) -> dict[str, pd.DataFrame]:
    out = {}
    for k in ("skaters", "goalies", "teams"):
        p = TABLE_DIR / f"{k}_{season}.csv.gz"
        df = pd.read_csv(p, parse_dates=["date"])
        out[k] = df
    return out


def load_seasons(seasons: list[int], client: Client | None = None, refresh_current: bool = False) -> dict[str, pd.DataFrame]:
    from .config import CURRENT_SEASON
    parts = {"skaters": [], "goalies": [], "teams": []}
    for s in seasons:
        t = build_season(s, client, refresh=(refresh_current and s == CURRENT_SEASON))
        for k in parts:
            parts[k].append(t[k])
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
