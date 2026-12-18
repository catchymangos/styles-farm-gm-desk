"""This week: the head-to-head matchup in numbers, and a plan to win it with the adds left.

Added 2026-12-18 after a season review: Styles Farm is 1-10 while leaving most of its 7 adds per matchup
unused and skater slots empty on most nights. The rest of the desk scores moves by rest-of-season points;
this screen scores them by points THIS matchup, and shows what each one costs over the rest of the season.

Built from the same daily best-lineup simulation as the add/drop scan and the player search (search.Sim):
- projected final score for Styles Farm and this week's opponent (score so far + model points still to come
  from each side's best daily lineup), and a rough chance to win;
- adds used and left this matchup (7 per matchup; ESPN resets them each matchup, so unused adds are lost);
- for every night left: NHL games, your skaters with a game, empty skater slots, expected points both sides;
- first, a healthy player sitting in the IR slot (ESPN blocks adds until he is moved out; activating him
  needs a drop but no add);
- the stream plan: day by day, the add/drop that raises this week's expected points the most, within the
  adds left. Drops follow the desk's own calls so the screens never disagree: only a player the player
  search says to replace, or a streamer added earlier in the plan, and never at more than WEEK_ROS_FLOOR over
  the rest of the season. The whole plan may cost at most WEEK_ROS_FLOOR (a move that also gains over the rest
  of the season, like one the desk already suggests, makes room for others).
Players on waivers are left out (a claim does not clear in time to stream).
"""
from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from adddrop import OUT, lineup_points
from fmodel.config import ACQUISITIONS_PER_WEEK, LINEUP
from fmodel.players import norm

WEEK_MIN = 1.0          # a stream must add at least this many expected points this matchup
WEEK_ROS_FLOOR = -10.0  # a move may cost at most this many over the rest of the season (about one week of a
                        # regular), and so may the whole plan
FA_POOL = 60            # free agents tried per night (best by points left this week)
GOALIE_MAX = 4          # ESPN position limit in this league
# Spread of a team's score: variance ~ K x expected points. K = 3.0 from this season's weekly totals
# (weeks 1-11, all six teams: variance / mean of each team's weekly score, averaged, 2.8; rounded up for
# projection error). Used only for the rough chance to win.
VAR_PER_POINT = 3.0
TZ = ZoneInfo("America/Toronto")


def _healthy(r) -> bool:
    return r.get("injury") not in OUT


class WeekSim:
    """Daily lineup points for any roster over the days left in the matchup and the rest of the season."""

    def __init__(self, sim):
        self.sim = sim
        self.week = np.asarray(sim.masks["week"])
        self.after = ~self.week
        self._cache: dict = {}

    def daily(self, idx) -> np.ndarray:
        key = tuple(sorted(idx))
        if key not in self._cache:
            s = self.sim
            self._cache[key] = lineup_points(s.V[list(key)], s.kinds[list(key)], s.goalies(key))
        return self._cache[key]


def _adds_used(transactions: list[dict] | None, week_start: pd.Timestamp, team: str = "Styles Farm") -> int | None:
    """Adds this matchup from the transactions pull (Toronto dates from the matchup's Monday on)."""
    if transactions is None:
        return None
    n = 0
    for row in transactions:
        if (row.get("team") or "").strip() != team:
            continue
        try:
            when = datetime.fromisoformat(str(row.get("ts")).replace("Z", "+00:00")).astimezone(TZ)
        except ValueError:
            continue
        if pd.Timestamp(when.date()) >= week_start.normalize():
            n += len(row.get("add") or [])
    return n


def _win(me_now, opp_now, me_left, opp_left) -> float:
    diff = (me_now + me_left) - (opp_now + opp_left)
    sd = math.sqrt(max(VAR_PER_POINT * (me_left + opp_left), 1e-9))
    if me_left + opp_left <= 0:
        return 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
    return 0.5 * (1 + math.erf(diff / (sd * math.sqrt(2))))


def _games_words(sim, i, days) -> str:
    """'Fri, Sun' for the nights player i has a game in the given days."""
    on = [d for d in days if sim.V[i, d] > 0]
    return ", ".join(pd.Timestamp(sim.days[d]).strftime("%a") for d in on)


def build(mine: list[dict], fas: list[dict], league: dict[str, list[dict]], sched: pd.DataFrame, week_end: pd.Timestamp,
          as_of, matchup: dict | None, transactions: list[dict] | None, adds_ok: bool = True,
          verdicts: dict[str, str] | None = None) -> dict | None:
    """The "This week" block for the page, or None when there is no matchup to play.
    verdicts: the player search's call for each of your players (search recs "verdict"), name -> text."""
    from search import Sim  # late import: search imports this module's neighbours

    if not matchup or not matchup.get("opp"):
        return None
    as_of = pd.Timestamp(as_of).normalize()
    opp_name = matchup["opp"]
    opp_rows = [r for r in league.get(opp_name, []) if r.get("slot") != "IR"]
    rows = list(mine) + [r for r in fas if r.get("model")] + opp_rows
    n_mine, n_fa = len(mine), len([r for r in fas if r.get("model")])
    sim = Sim(rows, sched, as_of, week_end)
    W = WeekSim(sim)
    week_days = [d for d in range(len(sim.days)) if W.week[d]]
    if not week_days:
        return None

    mine_idx = list(range(n_mine))
    active = [i for i in mine_idx if rows[i].get("slot") != "IR"]
    opp_idx = list(range(n_mine + n_fa, len(rows)))
    fa_idx = [i for i in range(n_mine, n_mine + n_fa)
              if rows[i].get("state", "free_agent") == "free_agent" and _healthy(rows[i])]

    def wk(daily, start=0):
        return float(sum(daily[d] for d in week_days if d >= start))

    def ros_after(daily):
        return float(daily[W.after].sum())

    me_now, opp_now = float(matchup.get("me") or 0), float(matchup.get("opp_pts") or 0)
    opp_daily = W.daily(opp_idx) if opp_idx else np.zeros(len(sim.days))
    opp_left = wk(opp_daily)

    # 1. A healthy player in the IR slot: ESPN blocks adds until he is out, so this comes first.
    roster = list(active)
    first = []
    for i in mine_idx:
        r = rows[i]
        if r.get("slot") == "IR" and _healthy(r) and r.get("model"):
            best = None
            for d in roster:
                new = [j for j in roster if j != d] + [i]
                if sum(sim.kinds[j] == "G" for j in new) > GOALIE_MAX:
                    continue
                nd = W.daily(new)
                total = float(nd.sum())
                if best is None or total > best[0]:
                    best = (total, d, nd)
            if best is None:
                continue
            old = W.daily(roster)
            _, d, nd = best
            first.append(dict(kind="activate", name=r["name"], drop=rows[d]["name"],
                              week=round(wk(nd) - wk(old), 1), ros=round(ros_after(nd) - ros_after(old), 1),
                              why=f"{r['name']} is healthy (ESPN: {r.get('injury') or 'Active'}) but in your IR slot. "
                                  "ESPN blocks adds until he is moved out, and moving him out needs a drop. No add is used."))
            roster = [j for j in roster if j != d] + [i]
    base_daily = W.daily(roster)
    me_left = wk(base_daily)
    start_roster = list(roster)

    # 2. Day-by-day stream plan within the adds left.
    week_start = week_end - pd.Timedelta(days=7)
    used = _adds_used(transactions, week_start)
    left = ACQUISITIONS_PER_WEEK - (used or 0)
    plan = []
    verdicts = verdicts or {}
    added: set[int] = set()

    def floor_for(j):  # how much rest-of-season a move dropping player j may cost (None: never drop him)
        if j in added:
            return WEEK_ROS_FLOOR
        v = verdicts.get(rows[j]["name"], "")
        return WEEK_ROS_FLOOR if v.startswith("Replace") else None

    spent = 0.0  # rest-of-season cost of the plan so far (a gain counts as negative cost)
    if adds_ok and left > 0 and fa_idx:
        by_day = {d: list(roster) for d in week_days}  # roster in force on each night
        for d0 in week_days:
            while left > 0:
                cur = by_day[d0]
                cur_daily = [W.daily(by_day[d])[d] for d in week_days if d >= d0]
                cur_after = ros_after(W.daily(by_day[week_days[-1]]))
                pool = sorted((a for a in fa_idx if a not in cur and sim.V[a, d0:week_days[-1] + 1].sum() > 0),
                              key=lambda a: -sim.V[a, d0:week_days[-1] + 1].sum())[:FA_POOL]
                best = None
                for a in pool:
                    for dr in cur:
                        fl = floor_for(dr)
                        if fl is None:
                            continue
                        new = [j for j in cur if j != dr] + [a]
                        if sum(sim.kinds[j] == "G" for j in new) > GOALIE_MAX:
                            continue
                        nd = W.daily(new)
                        gain = sum(nd[d] for d in week_days if d >= d0) - sum(cur_daily)
                        if gain < WEEK_MIN:
                            continue
                        cost = ros_after(nd) - cur_after
                        if cost < fl or spent + cost < WEEK_ROS_FLOOR:
                            continue
                        key = (round(gain, 2), round(cost, 2))
                        if best is None or key > best[0]:
                            best = (key, a, dr, new, gain, cost)
                if best is None:
                    break
                _, a, dr, new, gain, cost = best
                for d in week_days:
                    if d >= d0:
                        by_day[d] = list(new)
                left -= 1
                spent += cost
                added.add(a)
                plan.append(dict(date=str(pd.Timestamp(sim.days[d0]).date()), add=rows[a]["name"], drop=rows[dr]["name"],
                                 add_team=rows[a].get("team"), add_pos=rows[a].get("pos"),
                                 drop_team=rows[dr].get("team"), drop_pos=rows[dr].get("pos"),
                                 week=round(float(gain), 1), ros=round(float(cost), 1),
                                 drop_call="Streamer" if dr in added else verdicts.get(rows[dr]["name"]),
                                 add_games=_games_words(sim, a, [d for d in week_days if d >= d0]),
                                 drop_games=_games_words(sim, dr, [d for d in week_days if d >= d0])))
        plan_left = float(sum(W.daily(by_day[d])[d] for d in week_days))
    else:
        plan_left = me_left

    # 3. Nights left, both sides.
    nights = []
    games = sched.drop_duplicates("gameId") if "gameId" in sched.columns else None
    for d in week_days:
        day = pd.Timestamp(sim.days[d])
        sk = [j for j in start_roster if sim.kinds[j] != "G" and sim.V[j, d] > 0]
        f = sum(sim.kinds[j] == "F" for j in sk)
        dd = sum(sim.kinds[j] == "D" for j in sk)
        open_f, open_d = max(0, LINEUP["F"] - f), max(0, LINEUP["D"] - dd)
        open_u = max(0, LINEUP["UTIL"] - max(0, f - LINEUP["F"]) - max(0, dd - LINEUP["D"]))
        n_games = int((games["date"] == day).sum()) if games is not None else None
        nights.append(dict(date=str(day.date()), games=n_games, skaters=len(sk), open=dict(F=open_f, D=open_d, UTIL=open_u),
                           me=round(float(base_daily[d]), 1), opp=round(float(opp_daily[d]), 1)))

    return dict(
        week=matchup.get("week"), opp=opp_name, ends=matchup.get("ends") or str((week_end - pd.Timedelta(days=1)).date()),
        score=dict(me=me_now, opp=opp_now),
        proj=dict(me_left=round(me_left, 1), opp_left=round(opp_left, 1),
                  me_final=round(me_now + me_left, 1), opp_final=round(opp_now + opp_left, 1),
                  win=round(_win(me_now, opp_now, me_left, opp_left), 3)),
        with_plan=dict(me_left=round(plan_left, 1), me_final=round(me_now + plan_left, 1),
                       win=round(_win(me_now, opp_now, plan_left, opp_left), 3)) if plan else None,
        adds=dict(used=used, cap=ACQUISITIONS_PER_WEEK, left=ACQUISITIONS_PER_WEEK - (used or 0), known=used is not None),
        adds_ok=adds_ok,
        first=first, plan=plan, nights=nights,
        roster=[rows[i]["name"] for i in mine_idx],
        rules=dict(week_min=WEEK_MIN, ros_floor=WEEK_ROS_FLOOR, var_per_point=VAR_PER_POINT),
    )
