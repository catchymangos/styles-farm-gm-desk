"""Who a goalie faces and where, as pts/start for that game.

project_goalies treats every opponent as average. Here pts/start for a game also depends on home ice and on how much
the opponent scores and allows: goals per game without empty-netters, a game 20 games ago counting half as much as the
last one, pulled toward the league average by 8 games. Tested season by season on 2022-23 to 2026-27 (to Dec 18), each
season with weights from earlier ones, the higher number was the better of two same-night starters 54.7% of the time
against 53.7% for the plain model (+1.0, 95% range 0.4 to 1.6), and as much with week-old data. The opponent's expected
goals did no better than its goals; a goalie's own goals saved above expected added nothing.
Details: reports/advanced-stats-2026-12-22.md, test: research/advanced_goalie_test.py.

Used on days without betting odds (odds.py), which is every day after today. Same rule as there: a day adjusts all of
your goalies or none, because the adjusted number is on a different scale from the plain model.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from odds import FLOOR

TABLES = Path(__file__).resolve().parent.parent / "data" / "tables"
HALF_LIFE, PULL = 20, 8     # games
BASE, MODEL, HOME, SCORES, ALLOWS = 0.54, 1.27, 0.49, -1.27, 0.71  # fitted on 2021-22 to 2025-26


def form(teams: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """team -> (goals scored, goals allowed) per game, recent games counting more."""
    cols = ["goalsFor", "goalsAgainst"]
    t = teams.sort_values(["date", "gameId"])
    w = 0.5 ** (t.groupby("team").cumcount(ascending=False) / HALF_LIFE)
    total = t[cols].mul(w, axis=0).groupby(t["team"]).sum()
    games = w.groupby(t["team"]).sum()
    f = (total + PULL * t[cols].mean()).div(games + PULL, axis=0)
    return {k: (a, b) for k, a, b in f.itertuples()}


def load_form(season_start: int) -> dict[str, tuple[float, float]]:
    """form() from the saved game tables of last season and the one starting in `season_start`."""
    files = [TABLES / f"teams_{y}{y + 1}.csv.gz" for y in (season_start - 1, season_start)]
    return form(pd.concat([pd.read_csv(f) for f in files if f.exists()]))


def adjusted(model: float, home: bool, scores: float, allows: float) -> float:
    return max(BASE + MODEL * model + HOME * home + SCORES * scores + ALLOWS * allows, FLOOR)


def goalie_values(goalies: list[tuple[str, str, bool, float, str]], teams: dict[str, tuple[float, float]]) -> dict[str, float]:
    """name -> pts/start for (name, opponent, at home, value, value source) rows; {} unless every row can be adjusted."""
    if any(src != "model" or opp not in teams for _, opp, _, _, src in goalies):
        return {}
    return {name: adjusted(value, home, *teams[opp]) for name, opp, home, value, _ in goalies}
