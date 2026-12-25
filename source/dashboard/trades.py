"""Trades: every other team's roster with current season numbers, and which offers the page shows.

The offers themselves are scored in search.py (one simulation behind every call on the page). This file loads
the other five rosters and picks a short, varied list from everything that passes the rule there.
Replay of the rule on past seasons: research/trade_finder_test.py, reports/trade-finder-2026-12-25.md.
"""
from __future__ import annotations

import json

import pandas as pd

SHOW = 5              # offers on the page
MAX_PER_PLAYER = 2    # one of your players can lead at most this many of them
MAX_PER_TEAM = 2


def season_now(row: dict, table: pd.DataFrame) -> dict:
    """Season average from the NHL game data. ESPN's all-teams pull carries no stats, so the ones saved in others.json
    age; the game data matches ESPN's own averages. The larger sample wins."""
    if not row.get("model"):
        return row
    if row["kind"] == "G":
        m = table[(table["playerId"] == row["pid"]) & (table["kind"] == "G")]
        n, avg = (m["gs"].iloc[0] if len(m) else None), row.get("season_fp_start")
    else:
        n, avg = row.get("gp"), row.get("season_fpg")
    if avg is not None and n is not None and not pd.isna(n) and int(n) >= (row.get("espn_gp") or 0):
        row.update(espn_ppg=avg, espn_gp=int(n))
    return row


def load_league(table, mp, nxt, mine):
    from build import ESPN, espn_ppg, player_row  # type: ignore  (imported here: search.py uses shortlist without a build)
    d = json.loads((ESPN / "league" / "others.json").read_text())
    teams = {"Styles Farm": mine}
    for tname, t in d["teams"].items():
        rows = []
        for r in t["skaters"]:
            rec = dict(zip(d["skater_cols"], r)); ppg, gp = espn_ppg(rec, rec["pos"])
            rows.append(dict(name=rec["name"], team=rec["team"], pos=rec["pos"], slot=rec["slot"], injury=rec["injury"], espn_ppg=ppg, espn_gp=gp))
        for r in t["goalies"]:
            rec = dict(zip(d["goalie_cols"], r)); ppg, gp = espn_ppg(rec, "G")
            rows.append(dict(name=rec["name"], team=rec["team"], pos="G", slot=rec["slot"], injury=rec["injury"], espn_ppg=ppg, espn_gp=gp))
        teams[tname] = [season_now(player_row(r, table, mp, nxt), table) for r in rows]
    return teams


def shortlist(offers: list[dict], show: int = SHOW) -> list[dict]:
    """Biggest gain first, each target once, and not the same player of yours (or the same team) over and over."""
    out, got, used, per_team = [], set(), {}, {}
    for o in sorted(offers, key=lambda o: (-round(o["me"]["ros"], 1), len(o["give"]), -o["them"])):
        if o["get"] in got or per_team.get(o["team"], 0) >= MAX_PER_TEAM or any(used.get(g, 0) >= MAX_PER_PLAYER for g in o["give"]):
            continue
        got.add(o["get"]); per_team[o["team"]] = per_team.get(o["team"], 0) + 1
        for g in o["give"]:
            used[g] = used.get(g, 0) + 1
        out.append(o)
        if len(out) == show:
            break
    return out
