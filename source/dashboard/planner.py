"""Weekly add planner for skaters and goalies together. RUNS IN SHADOW ONLY (dashboard/shadow.py): nothing here
is shown on the page. It did not beat the current advice by the bar set for it; see reports/planner-2026-12-22.md.

Each time it runs it tries every healthy instant free agent against the players who may be dropped, and scores a swap as
  lineup points gained over the next HORIZON days (later days count a little less)
  + what the add is worth beyond that - what the drop is worth beyond that (both over an easily found free agent).
The best swap is made if it gains BAR points or more, then the next one is looked for. All swaps share the seven
weekly adds. At most MAX_MOVES a day.

Rules it keeps
  Skaters: the add must equal the drop on both this season's pts/gm and the model's (Sameer: never stream away someone
  who scores more than the add). Free agents need MIN_GP games.
  Goalies: only a goalie who is set to start today is added, and only for a goalie, so the league's limit of four is
  never passed. The drop is one of the two least valuable. Free agents need MIN_GS starts.

Settings were picked on 2022-23 to 2024-25: research/planner_replay.py. Don't change them without re-running it.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
WEEKLY_ADDS = 7
HORIZON = 5         # days ahead a swap is scored over
DECAY = 0.9         # weight of each later day
BAR = 0.8           # points a swap must gain
KEEP = 0.1          # share of a player's rest-of-season edge that counts (he can often be re-added or replaced)
KEEP_CAP = 12.0     # never give up more than this much of that edge in one swap
GAMES_A_DAY = 0.45  # team games per calendar day
MAX_MOVES = 3       # a day
MIN_GP, MIN_GS = 10, 5
GOALIE_DROPS = 2    # how many of the least valuable goalies may be dropped
SET_TO_START = 0.9  # chance of starting that counts as named (confirmed 1.0, likely 0.9)


def adds_used(week_ends, path: Path = HERE / "espn" / "transactions.json", team: str = "Styles Farm") -> int | None:
    """Adds made since the matchup week began (Monday, Toronto time). None if the log is missing or unreadable.
    week_ends: the Monday after."""
    try:
        rows = json.loads(Path(path).read_text())["rows"]
        end = datetime.fromisoformat(str(week_ends)[:10]).replace(tzinfo=ZoneInfo("America/Toronto"))
        start = (end - timedelta(days=7)).astimezone(timezone.utc)
        return sum(len(r.get("add") or []) for r in rows
                   if r.get("team") == team and datetime.fromisoformat(r["ts"]) >= start)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def goalie_worth(r: dict) -> float:
    """Model points per team game: pts/start x share of his team's starts."""
    return max(r.get("proj_fp_start") or 0.0, 0.0) * (r.get("start_share") or 0.0)


def skater_worth(r: dict) -> float:
    av = r.get("avail_ros")
    return (r.get("rate") or 0.0) * (0.8 if av is None else av)


def slot_points(value: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """Expected points a day from two goalie slots, set after the starters are known. Rows are goalies, columns days."""
    out = np.zeros(value.shape[1])
    for d in range(value.shape[1]):
        none, one = 1.0, 0.0   # chance that no better goalie, or exactly one, starts
        for j in np.argsort(-value[:, d]):
            v, p = value[j, d], chance[j, d]
            if v <= 0 or p <= 0:
                continue
            out[d] += v * p * (none + one)
            none, one = none * (1 - p), one * (1 - p) + none * p
    return out


def allowed(add: dict, drop: dict) -> bool:
    a, d = add.get("espn_ppg"), drop.get("espn_ppg")
    return None not in (a, d) and a >= d and (add.get("rate") or 0) >= (drop.get("rate") or 0)


def plan(rows: list[dict], V: np.ndarray, chance: np.ndarray, roster: list[int], fa: list[int], used: int | None,
         days_to_go: int, moves_today: int = 0) -> dict:
    """V[i, d]: points player i is expected to score on day d (today first); a goalie's are per start, and chance[i, d]
    is his chance of starting. roster, fa: row numbers, players on IR left out. Returns today's swaps in order."""
    from adddrop import lineup_points
    out = dict(used=used, left=None, moves=[])
    if used is None:
        return out | dict(why="The league's transaction log is missing, so the adds left are unknown.")
    left = out["left"] = max(0, WEEKLY_ADDS - used)
    H = min(HORIZON, V.shape[1])
    w = DECAY ** np.arange(H)
    kinds = np.array([r["kind"] for r in rows])
    free = [i for i in fa if rows[i].get("model") and rows[i].get("state") != "waivers"]
    pool = [i for i in free if kinds[i] != "G" and (rows[i].get("espn_gp") or 0) >= MIN_GP and V[i, :H].any()]
    nets = [i for i in free if kinds[i] == "G" and (rows[i].get("espn_gp") or 0) >= MIN_GS and chance[i, 0] >= SET_TO_START and V[i, 0] > 0]
    worth = lambda i: goalie_worth(rows[i]) if kinds[i] == "G" else skater_worth(rows[i])
    third = {}
    for k in ("F", "D", "G"):
        x = sorted((worth(i) for i in free if kinds[i] == k), reverse=True)
        third[k] = x[min(2, len(x) - 1)] if x else 0.0
    keep = lambda i: max(0.0, worth(i) - third[kinds[i]]) * days_to_go * GAMES_A_DAY * KEEP
    zero = np.zeros(H)
    skater_days = lambda ix: lineup_points(V[ix][:, :H], kinds[ix], zero)
    goalie_days = lambda ix: slot_points(V[ix][:, :H], chance[ix][:, :H])
    me = list(roster)
    while left > 0 and len(out["moves"]) + moves_today < MAX_MOVES:
        sk, gk = [i for i in me if kinds[i] != "G"], [i for i in me if kinds[i] == "G"]
        low = sorted((i for i in gk if rows[i].get("model")), key=worth)[:GOALIE_DROPS]
        tries = [(a, d, sk, skater_days) for a in pool for d in sk if rows[d].get("model") and allowed(rows[a], rows[d])]
        tries += [(a, d, gk, goalie_days) for a in nets for d in low]
        now = {skater_days: skater_days(sk), goalie_days: goalie_days(gk) if gk else zero}
        best = None
        for a, d, group, score in tries:
            edge = keep(a) - keep(d)
            if edge < -KEEP_CAP:
                continue
            per_day = score([a if j == d else j for j in group]) - now[score]
            g = float(per_day @ w) + edge
            if g >= BAR and (best is None or g > best[0]):
                best = (g, a, d, per_day)
        if best is None:
            break
        g, a, d, per_day = best
        out["moves"].append(dict(add=rows[a]["name"], drop=rows[d]["name"], kind=str(kinds[a]), score=round(g, 1),
                                 gain=round(float(per_day.sum()), 1), today=round(float(per_day[0]), 1),
                                 season=rows[a].get("espn_ppg"), gp=rows[a].get("espn_gp"),
                                 drop_season=rows[d].get("espn_ppg"), drop_gp=rows[d].get("espn_gp")))
        me = [a if j == d else j for j in me]
        pool, nets = [i for i in pool if i != a], [i for i in nets if i != a]
        left -= 1
    return out
