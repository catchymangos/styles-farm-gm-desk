"""Week view for the GM Desk: who is projected to start in net, day by day, this matchup week and next.

Sameer asked for it 2026-12-21, because ESPN's auto lineup handles his goalies badly.

How sure we are of each start:
1. A goalie already named by Daily Faceoff or ESPN (confirmed or likely) keeps that status.
2. Every other game gets a chance of starting from `start_rates`: how often, last season and this one, a goalie
   with his share of his team's last 10 starts got the next game, split by whether he started the previous game
   and by back-to-backs (the same goalie almost never starts both halves). Chances are carried forward game by game.
On days with betting odds out for all of your goalies' games, pts/start is adjusted for them (odds.py). Every other
day is adjusted for who each goalie faces and home ice (opponent.py).
The two goalie slots go to the most expected points (chance of starting x model pts/start). Goalies within
TIE points of each other are too close to separate, so the one scoring more per start this season gets the slot.
A goalie who does not play scores 0, so an open slot always goes to anyone with a real chance.

Skaters: how many healthy ones play each day, who fills the 9 F / 5 D / 1 UTIL slots, who has to sit.
"""
from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

import lineup as lu
import odds
import opponent

gd = lu.gd
TABLES = Path(__file__).resolve().parent.parent / "data" / "tables"
BINS = (0.35, 0.55, 0.75)  # upper edges of the last-10 share bands; the last band is open
MIN_CELL = 25              # fewer past cases than this: use the band across all situations
LIVE_DAYS = 3              # look for named starters this many days out; nobody is named earlier
TIE = 0.5                  # expected points; same margin the Lineup tab uses for a close goalie call
LIVE_P = {"confirmed": 1.0, "likely": 0.9, "not_starting": 0.0}


def band(share: float) -> int:
    return sum(share > b for b in BINS)


def spot(prev_gap: int | None, next_gap: int | None) -> str:
    """Where a game sits in the schedule: second or first half of a back-to-back, or neither."""
    return "second" if prev_gap == 1 else "first" if next_gap == 1 else "rested"


def cases(starts: pd.DataFrame):
    """(situation, started the previous game, share band, started) for each team's two most-used goalies, every game."""
    for _, x in starts.sort_values("date").groupby(["season", "team"]):
        ids, days = x.playerId.tolist(), pd.to_datetime(x.date).tolist()
        for i in range(10, len(ids)):
            top = pd.Series(ids[i - 10:i]).value_counts()
            sp = spot((days[i] - days[i - 1]).days, (days[i + 1] - days[i]).days if i + 1 < len(ids) else None)
            for pid in top.index[:2]:
                yield sp, ids[i - 1] == pid, band(top[pid] / 10), ids[i] == pid


def start_rates(starts: pd.DataFrame) -> dict:
    df = pd.DataFrame(list(cases(starts)), columns=["spot", "last", "band", "started"])
    every = df.groupby("band").started.mean().to_dict()
    cell = df.groupby(["spot", "last", "band"]).started.agg(["mean", "size"])
    out = {}
    for sp in ("rested", "first", "second"):
        for last in (True, False):
            for b in range(len(BINS) + 1):
                n = cell["size"].get((sp, last, b), 0)
                out[sp, last, b] = float(cell["mean"][sp, last, b]) if n >= MIN_CELL else float(every.get(b, 0.5))
    return out


def chain(share: float, last_p: float, spots: list[str], known: list[float | None], rates: dict) -> list[float]:
    """Chance of starting each of a team's next games, carrying the previous game's chance forward."""
    out, b = [], band(share)
    for sp, k in zip(spots, known):
        p = k if k is not None else last_p * rates[sp, True, b] + (1 - last_p) * rates[sp, False, b]
        out.append(p)
        last_p = p
    return out


@lru_cache(maxsize=None)
def schedule_week(monday: str) -> dict:
    """date -> games for the seven days from monday."""
    d = json.loads(gd.get(f"https://api-web.nhle.com/v1/schedule/{monday}"))
    out = {}
    for day in d.get("gameWeek", []):
        out[day["date"]] = sorted(({
            "id": g["id"], "away": gd.team(g["awayTeam"]["abbrev"]), "home": gd.team(g["homeTeam"]["abbrev"]),
            "state": g.get("gameState"),
            "start": dt.datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00")).astimezone(gd.TZ),
        } for g in day["games"]), key=lambda g: g["start"])
    return out


def load_starts(now: dt.datetime) -> pd.DataFrame:
    """One row per start, last season and this one, from the cached game tables."""
    y = now.year if now.month >= 9 else now.year - 1
    files = [TABLES / f"goalies_{s}{s + 1}.csv.gz" for s in (y - 1, y)]
    df = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    return df[df.gamesStarted == 1][["season", "date", "team", "playerId", "name", "fpts"]]


def box_starters(game_id: int) -> dict:
    """team -> playerId of the starting goalie, from an NHL box score."""
    b = json.loads(gd.get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/boxscore"))
    out = {}
    for side in ("awayTeam", "homeTeam"):
        for g in b.get("playerByGameStats", {}).get(side, {}).get("goalies", []):
            if g.get("starter"):
                out[gd.team(b[side]["abbrev"])] = g["playerId"]
    return out


def skater_day(skaters: list[dict], teams: set[str]) -> dict:
    """Best legal skater lineup for one day by model pts/gm, and who has to sit."""
    play = sorted((p for p in skaters if p["team"] in teams), key=lambda p: -lu.skater_value(p)[0])
    f, d = [p for p in play if p["kind"] == "F"], [p for p in play if p["kind"] == "D"]
    left = sorted(f[lu.SLOTS["F"]:] + d[lu.SLOTS["D"]:], key=lambda p: -lu.skater_value(p)[0])
    return dict(F=[p["name"] for p in f[:lu.SLOTS["F"]]], D=[p["name"] for p in d[:lu.SLOTS["D"]]],
                UTIL=[p["name"] for p in left[:1]], sits=[p["name"] for p in left[1:]])


def share_net(goalies: list[dict]) -> None:
    """Two rostered goalies on one team cannot add up to more than one start."""
    for t in {g["team"] for g in goalies}:
        pair = [g for g in goalies if g["team"] == t]
        total = sum(g["p"] for g in pair)
        if total > 1:
            for g in pair:
                g["p"] /= total


def pick_slots(goalies: list[dict]) -> None:
    """Mark the goalies to put in the two slots, in place."""
    for g in goalies:
        g["exp"] = round(g["p"] * g["value"], 2)
        g["p"] = round(g["p"], 2)
        g["use"] = False
    for _ in range(lu.SLOTS["G"]):
        left = [g for g in goalies if not g["use"] and g["exp"] > 0]
        if not left:
            return
        best = max(g["exp"] for g in left)
        max((g for g in left if g["exp"] > best - TIE), key=lambda g: (g["season"] or 0, g["exp"]))["use"] = True


def build(mine: list[dict], now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(gd.TZ)
    today = now.date()
    monday = today - dt.timedelta(days=today.weekday())
    errors: list[str] = []
    sched = {}
    for w in range(-1, 3):  # last week fills in recent starts; the week after next shows its Monday back-to-backs
        sched.update(schedule_week((monday + dt.timedelta(days=7 * w)).isoformat()))

    starts = load_starts(now)
    rates = start_rates(starts)
    ids = {gd.norm(n): p for n, p in zip(starts.name, starts.playerId)}
    goalies = [p for p in mine if p["kind"] == "G" and not lu._status(p) in lu.OUT_STATUS]
    teams = {g["team"] for g in goalies}

    # Starts since the game tables were last saved, straight from box scores.
    log = {t: [(r.date, r.playerId) for r in x.sort_values("date").itertuples()]
           for t, x in starts[starts.season == starts.season.max()].groupby("team") if t in teams}
    for date, games in sorted(sched.items()):
        for g in games:
            sides = {g["away"], g["home"]} & teams
            if date > today.isoformat() or g["state"] not in ("LIVE", "CRIT", "FINAL", "OFF"):
                continue
            if any(date not in {d for d, _ in log.get(t, [])} for t in sides):
                box = gd.safe(box_starters, g["id"], errors=errors, label="NHL box score") or {}
                for t in sides:
                    if t in box and date not in {d for d, _ in log.get(t, [])}:
                        log.setdefault(t, []).append((date, box[t]))
    for t in log:
        log[t].sort()

    live = {}
    for i in range(LIVE_DAYS):
        date = (today + dt.timedelta(days=i)).isoformat()
        if sched.get(date):
            live[date] = lu.live_sources(date, errors, [])[1]

    by_day: dict[str, list[dict]] = {}
    recent = []
    for p in goalies:
        t, pid = p["team"], ids.get(gd.norm(p["name"]))
        done = dict(log.get(t, []))
        last10 = list(done.values())[-10:]
        n10 = sum(x == pid for x in last10)
        recent.append(dict(name=p["name"], team=t, season=p.get("espn_ppg"), gp=p.get("espn_gp") or 0,
                           value=round(lu.goalie_value(p)[0], 2), last10=n10, of=len(last10)))
        games = [(d, g) for d, gs in sorted(sched.items()) for g in gs if t in (g["away"], g["home"]) and d >= monday.isoformat()]
        future = [(d, g) for d, g in games if d not in done]
        dates = sorted(set(done) | {d for d, _ in future})
        gap = lambda a, b: (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
        spots, known, tiers = [], [], []
        for d, _ in future:
            i = dates.index(d)
            spots.append(spot(gap(dates[i - 1], d) if i else None, gap(d, dates[i + 1]) if i + 1 < len(dates) else None))
            tier = lu.goalie_status(p, live[d])[0] if d in live else "unknown"
            tiers.append(tier)
            known.append(LIVE_P.get(tier))
        share = n10 / len(last10) if last10 else 0.5
        chances = chain(share, float(bool(last10) and last10[-1] == pid), spots, known, rates)
        for d, g in games:
            home = g["home"] == t
            opp = g["away"] if home else g["home"]
            row = dict(name=p["name"], team=t, opp=opp, home=home, season=p.get("espn_ppg"), value=lu.goalie_value(p)[0], value_src=lu.goalie_value(p)[1], vs=("vs " if home else "@ ") + opp,
                       start=g["start"].strftime("%-I:%M %p"), at=g["start"].isoformat(), locked=g["start"] <= now)
            if d in done:
                started = done[d] == pid
                row.update(status="started" if started else "sat", p=float(started))
            else:
                i = [x for x, _ in future].index(d)
                row.update(status=tiers[i] if tiers[i] in LIVE_P else "estimate", p=chances[i], b2b=spots[i] != "rested")
            by_day.setdefault(d, []).append(row)

    skaters = [p for p in mine if p["kind"] != "G" and p["slot"] != "IR" and lu._status(p) not in lu.OUT_STATUS]
    form = gd.safe(opponent.load_form, now.year if now.month >= 9 else now.year - 1, errors=errors, label="team tables") or {}
    weeks = []
    for w, label in enumerate(("This week", "Next week")):
        first = monday + dt.timedelta(days=7 * w)
        days = []
        for i in range(7):
            d = first + dt.timedelta(days=i)
            games, gs = sched.get(d.isoformat(), []), by_day.get(d.isoformat(), [])
            new = {}
            if len(gs) > 1 and d.isoformat() in live:
                chances = gd.safe(odds.win_chances, d.isoformat(), {g["team"] for g in gs}, errors=errors, label="ESPN betting odds") or {}
                new = odds.goalie_values([(g["name"], g["team"], g["value"], g["value_src"]) for g in gs], chances)
            if not new and d >= today:
                new = opponent.goalie_values([(g["name"], g["opp"], g["home"], g["value"], g["value_src"]) for g in gs], form)
            for g in gs:
                g["value"] = new.get(g["name"], g["value"])
            share_net(gs)
            pick_slots(gs)
            gs.sort(key=lambda g: (not g["use"], g["at"]))
            days.append(dict(date=d.isoformat(), day=d.strftime("%a"), num=d.day, past=d < today, today=d == today,
                             games=len(games), goalies=gs,
                             skaters=skater_day(skaters, {t for g in games for t in (g["away"], g["home"])})))
        weeks.append(dict(label=label, start=first.isoformat(), end=(first + dt.timedelta(days=6)).isoformat(), days=days))
    return dict(built=now.isoformat(timespec="minutes"), weeks=weeks, goalies=recent,
                out=[p["name"] for p in mine if p["kind"] != "G" and p not in skaters], errors=sorted(set(errors)))
