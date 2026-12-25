"""Tonight's betting odds, used to rank goalies who play the same day.

Pts/start for a game = A + B x model pts/start + C x chance to win implied by the odds (bookmaker's margin removed).
Weights fitted on 2023-24 and 2024-25 opening lines. On 2025-26 and 2026-27 (to Dec 21) the higher number was the better
of two same-night starters 54.1% of the time, against 52.3% for the model alone (+1.9, 95% range 0.5 to 3.2).
Details: reports/betting-lines-2026-12-22.md, test: research/odds_goalie_test.py.

ESPN carries one book's odds per game (free, no key), usually only for today's games. The adjusted number is on a different
scale from the plain model, so a day uses it for all of your goalies or for none: see `goalie_values`.
"""
from __future__ import annotations

import json

import gameday as gd

A, B, C = -2.29, 0.31, 6.92
FLOOR = 0.05  # keep a bad matchup just above the 0 a goalie earns when he doesn't play
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates="
CORE = "https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{0}/competitions/{0}/odds"


def implied(moneyline: float) -> float:
    return -moneyline / (100 - moneyline) if moneyline < 0 else 100 / (moneyline + 100)


def home_chance(items: list[dict]) -> float | None:
    """Home team's chance to win from the first pre-game book that prices both sides."""
    for o in items:
        if "live" in ((o.get("provider") or {}).get("name") or "").lower():
            continue
        h, a = ((o.get(k) or {}).get("moneyLine") for k in ("homeTeamOdds", "awayTeamOdds"))
        if h and a:
            return implied(h) / (implied(h) + implied(a))
    return None


def win_chances(date: str, teams: set[str]) -> dict[str, float]:
    """team -> chance to win on `date`, for each of `teams` whose game has odds."""
    out = {}
    for e in json.loads(gd.get(SCOREBOARD + date.replace("-", ""))).get("events") or []:
        side = {t["homeAway"]: gd.team(t["team"]["abbreviation"]) for t in e["competitions"][0]["competitors"]}
        if teams & set(side.values()):
            p = home_chance(json.loads(gd.get(CORE.format(e["id"]))).get("items") or [])
            if p is not None:
                out[side["home"]], out[side["away"]] = p, 1 - p
    return out


def adjusted(model: float, win: float) -> float:
    return max(A + B * model + C * win, FLOOR)


def goalie_values(goalies: list[tuple[str, str, float, str]], chances: dict[str, float]) -> dict[str, float]:
    """name -> odds-adjusted pts/start for (name, team, value, value source) rows; {} unless every row can be adjusted."""
    if not goalies or any(src != "model" or team not in chances for _, team, _, src in goalies):
        return {}
    return {name: adjusted(value, chances[team]) for name, team, value, src in goalies}
