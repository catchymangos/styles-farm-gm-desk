"""Trade finder: scores every rostered player in the league and searches 1-for-1 and 2-for-1 deals.

Lineup value = sum over the best legal lineup (9 F, 5 D, 1 UTIL skater, 2 G) of each player's projection,
healthy players only (IR/Out excluded). A trade is scored by the change in lineup value for both teams,
so depth that would sit on the bench counts for nothing.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from build import ESPN, espn_ppg, player_row  # type: ignore

OUT = {"IR", "Out", "O", "Suspension"}


def load_league(table, mp, nxt, mine):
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
        teams[tname] = [player_row(r, table, mp, nxt) for r in rows]
    return teams


def lineup_value(roster, key):
    ok = [p for p in roster if p.get("model") and p.get("injury") not in OUT and p.get("slot") != "IR"]
    v = lambda p: p.get(key) or 0
    F = sorted([p for p in ok if p["kind"] == "F"], key=v, reverse=True)
    D = sorted([p for p in ok if p["kind"] == "D"], key=v, reverse=True)
    G = sorted([p for p in ok if p["kind"] == "G"], key=v, reverse=True)
    rest = sorted(F[9:] + D[5:], key=v, reverse=True)
    return sum(map(v, F[:9] + D[:5] + rest[:1] + G[:2]))


def evaluate(teams, mine_name, give, get_team, get):
    out = {}
    me, them = teams[mine_name], teams[get_team]
    new_me = [p for p in me if p["name"] not in give] + [p for p in them if p["name"] in get]
    new_them = [p for p in them if p["name"] not in get] + [p for p in me if p["name"] in give]
    for key in ("proj_ros", "proj_next", "proj_week"):
        out[key] = (lineup_value(new_me, key) - lineup_value(me, key), lineup_value(new_them, key) - lineup_value(them, key))
    return out


def search(teams, core="Colton Parayko", mine_name="Styles Farm"):
    me = teams[mine_name]
    sweeteners = [p["name"] for p in me if p["name"] != core and p.get("model") and p.get("slot") != "IR"]
    results = []
    for tname, roster in teams.items():
        if tname == mine_name:
            continue
        cands = [p for p in roster if p.get("model") and p.get("injury") not in OUT and p.get("slot") != "IR"]
        for p in cands:
            for extra in [None] + sweeteners:
                give = [core] + ([extra] if extra else [])
                e = evaluate(teams, mine_name, give, tname, [p["name"]])
                results.append(dict(team=tname, get=p["name"], give=give, me_ros=e["proj_ros"][0], them_ros=e["proj_ros"][1],
                                    me_next=e["proj_next"][0], them_next=e["proj_next"][1], me_week=e["proj_week"][0]))
    return pd.DataFrame(results)
