"""Shadow mode for the add planner: a paper copy of Styles Farm that follows planner.py, using the league's real free agents.

build.py calls step() on every refresh. The paper team starts as Sameer's roster and makes the planner's swaps with the
players who are free that day, the real schedule and the starters named so far; its drops are final. Nothing it does
reaches the page. `python dashboard/shadow.py` scores it against the real team from box scores, both with the same
automatic lineup (healthiest best model numbers among players who dressed), so only the rosters differ.

shadow/state.json: the paper roster and one entry per day (real roster, paper roster, moves).
A paper add may later be claimed by a real team. The paper team keeps him, and the day's entry lists him under `lost`.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dashboard"), str(ROOT / "gameday")]
import opponent  # noqa: E402
import planner  # noqa: E402
from fresh import norm  # noqa: E402

# Builds run in a throwaway copy, so what must last is written straight to the project folder (GMDESK_STORE overrides).
SHARED = Path("/mnt/project-files/fantasy-model")
STORE = Path(os.environ.get("GMDESK_STORE") or (SHARED if SHARED.is_dir() else ROOT))
STATE = STORE / "shadow" / "state.json"
KEYS = ("name", "team", "model_team", "pos", "kind", "slot", "injury", "espn_ppg", "espn_gp", "model", "pid", "rate", "avail_ros",
        "proj_fp_start", "start_share", "state")
OUT = {"Out", "IR", "Injured Reserve", "Suspension"}
CHANCE = {"confirmed": 1.0, "likely": 0.9}


def slim(r: dict) -> dict:
    return {k: r[k] for k in KEYS if r.get(k) is not None}


def _last(n):
    return n.split(" ", 1)[-1].lower()


def matrices(rows, sched, day: str, starters: dict, started: set[str], forms: dict, horizon=planner.HORIZON):
    """V and chance for planner.plan. starters: team -> {goalie, status}. started: teams whose game is under way."""
    days = [pd.Timestamp(day) + pd.Timedelta(days=i) for i in range(horizon)]
    games = {(t, d): (o, h) for t, d, o, h in zip(sched["team"], sched["date"], sched["opp"], sched["home"]) if days[0] <= d <= days[-1]}
    V, chance = np.zeros((len(rows), horizon)), np.zeros((len(rows), horizon))
    for i, r in enumerate(rows):
        team, out = r.get("model_team") or r.get("team"), r.get("injury") in OUT
        for j, d in enumerate(days):
            if (team, d) not in games or out or not r.get("model") or (j == 0 and team in started):
                continue
            if r["kind"] != "G":
                V[i, j], chance[i, j] = r.get("rate") or 0.0, 1.0
                continue
            opp, home = games[team, d]
            V[i, j] = opponent.adjusted(r.get("proj_fp_start") or 0.0, home, *forms[opp]) if opp in forms else r.get("proj_fp_start") or 0.0
            named = starters.get(team) or {}
            if j == 0 and named.get("goalie"):
                chance[i, j] = CHANCE.get((named.get("status") or "").lower(), 0.6) if _last(named["goalie"]) == _last(r["name"]) else \
                    0.0 if (named.get("status") or "").lower() == "confirmed" else 0.1
            else:
                chance[i, j] = r.get("start_share") or 0.0
    return V, chance


def step(state: dict, day: str, mine: list[dict], fas: list[dict], sched, starters: dict, started: set[str], forms: dict,
         claimed=frozenset()) -> dict:
    """One planning pass for `day`; safe to repeat through the day as goalies are confirmed. Returns the day's entry."""
    fresh = {r["name"]: slim(r) for r in fas} | {r["name"]: slim(r) for r in mine}
    paper = state.setdefault("roster", [slim(r) for r in mine])
    paper = [fresh.get(r["name"], r) | ({"slot": r["slot"]} if r.get("slot") else {}) for r in paper]
    lost = [r["name"] for r in paper if norm(r["name"]) in claimed and r["name"] not in {m["name"] for m in mine}]
    monday = str(date.fromisoformat(day) - timedelta(days=date.fromisoformat(day).weekday()))
    if state.get("week") != monday:
        state.update(week=monday, used=0)
    today = state.setdefault("days", {}).setdefault(day, dict(moves=[]))
    names = {r["name"] for r in paper}
    # the one IR spot goes to an injured player; everyone else is on the active roster
    hurt = [r["name"] for r in paper if r.get("injury") in ("IR", "Out", "Injured Reserve")]
    ir = next((r["name"] for r in paper if r.get("slot") == "IR" and r["name"] in hurt), hurt[0] if hurt else None)
    pool = [slim(r) for r in fas if r["name"] not in names and r.get("injury") not in OUT]
    rows = paper + pool
    V, chance = matrices(rows, sched, day, starters, started, forms)
    act = [i for i, r in enumerate(paper) if r["name"] != ir]
    to_go = max(1, (sched["date"].max() - pd.Timestamp(day)).days)
    got = planner.plan(rows, V, chance, act, list(range(len(paper), len(rows))), state["used"], to_go, len(today["moves"]))
    for m in got["moves"]:
        new = next(r for r in pool if r["name"] == m["add"])
        paper = [new if r["name"] == m["drop"] else r for r in paper]
    state["used"] += len(got["moves"])
    state["roster"] = paper
    today["moves"] += got["moves"]
    today.update(real=[slim(r) for r in mine], paper=paper, lost=lost, adds_used=state["used"])
    return today


def run(mine, fas, sched, day, starters, started, claimed=frozenset(), path: Path = STATE) -> dict:
    """Called by build.py. Loads and saves the state file."""
    path.parent.mkdir(exist_ok=True)
    state = json.loads(path.read_text()) if path.exists() else {}
    d = pd.Timestamp(day)
    monday = d - pd.Timedelta(days=d.weekday())
    if not state:  # a paper team that starts mid-week has the adds Sameer has left
        state = dict(week=str(monday.date()), used=planner.adds_used(monday + pd.Timedelta(days=7)) or 0)
    entry = step(state, day, mine, fas, sched, starters, started, opponent.load_form(d.year if d.month >= 9 else d.year - 1), claimed)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)
    return entry


def night(roster: list[dict], pts: dict, dressed: set) -> tuple[float, int, int]:
    """(points, skater games, goalie starts) with the best lineup by model number among players who dressed."""
    s = [r for r in roster if r.get("pid") in dressed]
    val = lambda r: -((r.get("proj_fp_start") if r["kind"] == "G" else r.get("rate")) or 0)
    s.sort(key=val)
    pick = lambda k, n: [r for r in s if r["kind"] == k][:n]
    f, d, g = pick("F", 9), pick("D", 5), pick("G", 2)
    util = [r for r in s if r["kind"] != "G" and r not in f and r not in d][:1]
    return sum(pts[r["pid"]] for r in f + d + util + g), len(f + d + util), len(g)


def score(state: dict, tables: Path = ROOT / "data" / "tables") -> pd.DataFrame:
    out = []
    for day, e in sorted(state["days"].items()):
        y = int(day[:4]) - (int(day[5:7]) < 9)
        sk, gk = (pd.read_csv(tables / f"{k}_{y}{y + 1}.csv.gz") for k in ("skaters", "goalies"))
        if day > gk["date"].max()[:10]:
            continue
        sk, gk = sk[sk["date"].str[:10] == day], gk[(gk["date"].str[:10] == day) & (gk["gamesStarted"] > 0)]
        pts = dict(zip(sk["playerId"], sk["fpts"])) | dict(zip(gk["playerId"], gk["fpts"]))
        a, b = night(e["real"], pts, set(pts)), night(e["paper"], pts, set(pts))
        out.append(dict(day=day, real=a[0], paper=b[0], real_games=a[1], paper_games=b[1], real_starts=a[2], paper_starts=b[2],
                        adds=len(e["moves"])))
    return pd.DataFrame(out)


if __name__ == "__main__":
    t = score(json.loads(STATE.read_text()))
    print(t.round(1).to_string(index=False) if len(t) else "No finished days yet.")
    if len(t):
        print(t.drop(columns="day").sum().round(1).to_string())
