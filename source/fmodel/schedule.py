"""Team schedules: games per team in a date window."""
from __future__ import annotations

import pandas as pd

from .config import REGULAR_SEASON
from .nhlapi import Client, club_schedule


def team_schedule(teams: list[str], season: int, client: Client | None = None) -> pd.DataFrame:
    client = client or Client()
    rows = []
    for t in sorted(set(teams)):
        for g in club_schedule(client, t, season):
            if g.get("gameType") != REGULAR_SEASON:
                continue
            home = g.get("homeTeam", {}).get("abbrev")
            away = g.get("awayTeam", {}).get("abbrev")
            rows.append({"team": t, "gameId": g.get("id"), "date": pd.Timestamp(g.get("gameDate")),
                         "opp": away if home == t else home, "home": home == t})
    return pd.DataFrame(rows).drop_duplicates(["team", "gameId"])


def games_in_window(sched: pd.DataFrame, start, end) -> pd.Series:
    """Number of games each team plays with start <= date < end."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    w = sched[(sched["date"] >= s) & (sched["date"] < e)]
    return w.groupby("team").size()


def nightly_load(sched: pd.DataFrame, start, end) -> pd.Series:
    """Games on each night in the window (light nights are easier to fill)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    w = sched[(sched["date"] >= s) & (sched["date"] < e)]
    return w.drop_duplicates("gameId").groupby("date").size()
