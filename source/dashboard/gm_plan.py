"""The weekly GM plan: scouts this week's fantasy opponent and books the adds for a few set visits.

  python dashboard/gm_plan.py [--start 2027-01-02] [--data dashboard/data.json] [--json out.json]

build.py calls page() on every build: it is the only source of add suggestions on the page (since 2027-01-01).
One plan for the whole matchup instead of fresh advice on every screen. Visits are Monday, Thursday and Sunday, before
the day's first game, because ESPN gives a player added after the first puck drop to the NEXT day. At each visit every
free agent is tried against every player who may be dropped; a swap scores
    lineup points over the next 7 days (days after the next visit count 20%) + a small share of the long-term difference
and is booked if it gains BAR or more, at most 3 a visit and 7 a matchup.

Drop rules: the 15 best skaters stay. Another healthy skater is only dropped for one who scores at least as much on both the season and the model. A
skater who is out past the horizon, beyond the one the IR spot holds, may go for a healthy one (the injury rule). A
goalie is only swapped for a goalie, and only in the one spot that streams (the three best stay), so the limit of four holds.

settle() keeps a booked move from one day to the next unless there is a reason to change it, and says what the reason is.
Settings come from research/gm_plan_replay.py (reports/gm-plan-2027-01-01.md). Don't change them without re-running it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import opponent  # noqa: E402
from adddrop import lineup_points  # noqa: E402
from planner import allowed, skater_worth, slot_points  # noqa: E402

TZ = ZoneInfo("America/Toronto")
VISITS = (0, 3, 6)      # Monday, Thursday, Sunday
H, DECAY, LATER, BAR, KEEP, HURT_KEEP, KEEP_CAP = 7, .95, .2, .3, .03, .3, 12.0
PER_VISIT, WEEKLY, MIN_GP, MIN_GS = 3, 7, 10, 5
CORE, CORE_G = 15, 3               # healthy skaters who are never dropped; the 3 lowest spots stream
SMALL = 1.5             # a healthy swap worth less than this by either count is shown as optional
CHANGE_BAR = 1.5        # a booked move is only replaced if the new one is at least this much better
OUT = {"Out", "IR", "Injured Reserve", "Suspension", "Suspended"}
SHARED = Path("/mnt/project-files/fantasy-model")
# The booked plan must outlast a throwaway copy of the code, so it is kept in the project folder (GMDESK_STORE overrides).
STATE = Path(os.environ.get("GMDESK_STORE") or (SHARED if SHARED.is_dir() else HERE.parent)) / "gm_plan" / "state.json"
VAR = 3.0               # variance of a score per expected point (week.py)


def get(url):
    import requests
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    return r.json()


def first_pucks(start: date, end: date) -> dict[str, datetime]:
    """Day -> start of its first NHL game, Toronto time: the deadline for an add to count that day."""
    out, d = {}, start
    while d <= end:
        for w in get(f"https://api-web.nhle.com/v1/schedule/{d}")["gameWeek"]:
            for g in w["games"]:
                t = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00")).astimezone(TZ)
                k = str(t.date())
                out[k] = min(t, out.get(k, t))
        d += timedelta(7)
    return out


def return_dates() -> dict[str, str]:
    """ESPN's estimated return date for every listed player."""
    out = {}
    for t in get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries")["injuries"]:
        for i in t["injuries"]:
            r = (i.get("details") or {}).get("returnDate")
            if r and i["status"] not in ("Active",):
                out[i["athlete"]["displayName"]] = r
    return out


def add_counts_on(now: datetime, pucks: dict[str, datetime]) -> str:
    """The first day a player added at `now` can play for you."""
    p = pucks.get(str(now.date()))
    return str(now.date() if p is None or now < p else now.date() + timedelta(1))


class Board:
    """Expected points for every player and day."""

    def __init__(self, rows, sched, days, back, forms):
        self.rows, self.days = rows, days
        self.kind = np.array([r["kind"] for r in rows])
        self.V, self.p = np.zeros((len(rows), len(days))), np.zeros((len(rows), len(days)))
        self.out_until = [back.get(r["name"], str((days[0] + pd.Timedelta(days=14)).date())) if r.get("injury") in OUT else "" for r in rows]
        games = {(t, d): (o, h) for t, d, o, h in zip(sched["team"], sched["date"], sched["opp"], sched["home"])}
        for i, r in enumerate(rows):
            if not r.get("model"):
                continue
            for j, d in enumerate(days):
                g = games.get((r["model_team"], d))
                if not g or str(d.date()) < self.out_until[i]:
                    continue
                if r["kind"] == "G":
                    v = r.get("proj_fp_start") or 0.0
                    self.V[i, j] = opponent.adjusted(v, g[1], *forms[g[0]]) if g[0] in forms else v
                    self.p[i, j] = r.get("start_share") or 0.0
                else:
                    self.V[i, j], self.p[i, j] = r.get("rate") or 0.0, .95

    def worth(self, i):
        """Points per team game: a goalie's rate already carries his learned share of starts."""
        return max(self.rows[i].get("rate") or 0.0, 0.0) if self.kind[i] == "G" else skater_worth(self.rows[i])

    def skaters(self, ix, a=0, b=None):
        ix = [i for i in ix if self.kind[i] != "G"]
        v = (self.V * self.p)[ix][:, a:b]
        return lineup_points(v, self.kind[ix], np.zeros(v.shape[1]))

    def goalies(self, ix, a=0, b=None):
        ix = [i for i in ix if self.kind[i] == "G"]
        return slot_points(self.V[ix][:, a:b], self.p[ix][:, a:b])

    def daily(self, ix):
        return self.skaters(ix) + self.goalies(ix)

    def hurt(self, i, j):
        return bool(self.out_until[i]) and self.out_until[i] > str((self.days[j] + pd.Timedelta(days=H)).date())


def book(b: Board, roster: list[int], fa: list[int], visits: list[int], left: dict[str, int], to_go: int,
         fixed: list[dict] = (), room: int = PER_VISIT) -> list[dict]:
    """The moves, in order. visits: day numbers. left: Monday of the week -> adds left in it.
    fixed: moves booked earlier (day, add, drop). They are made first, at the first visit on or after their day, and
    scored afresh; new ones only fill the room they leave. room: the moves allowed at the first visit."""
    rows, me, moves = b.rows, list(roster), []
    third = {k: sorted((b.worth(i) for i in fa if b.kind[i] == k), reverse=True)[2] for k in "FDG"}
    edge = lambda i: max(0.0, b.worth(i) - third[b.kind[i]]) * to_go * .45
    taken, core, named, waiting = set(), set(), None, sorted(fixed, key=lambda m: m["day"])
    ids = {r["name"]: i for i, r in reversed(list(enumerate(rows)))}
    for n, t in enumerate(visits):
        nxt = visits[n + 1] if n + 1 < len(visits) else t + 3
        end = min(t + H, len(b.days))
        w = np.array([DECAY ** (u - t) * (LATER if u >= nxt else 1) for u in range(t, end)])
        if b.days[t].isocalendar().week != named:       # the core is named at the week's first visit
            named = b.days[t].isocalendar().week
            core = set(sorted((i for i in me if b.kind[i] != "G"), key=lambda i: -(b.worth(i) + .5 * (rows[i].get("espn_ppg") or 0)))[:CORE])
            core |= set(sorted((i for i in me if b.kind[i] == "G"), key=b.worth, reverse=True)[:CORE_G])
        mon = str((b.days[t] - pd.Timedelta(days=b.days[t].weekday())).date())
        due = [m for m in waiting if m["day"] <= str(b.days[t].date())]
        waiting = [m for m in waiting if m not in due]
        later = {ids[m[k]] for m in waiting for k in ("add", "drop")}   # spoken for by a move booked for a later visit
        for _ in range(room if n == 0 else PER_VISIT):
            if left.get(mon, 0) <= 0:
                break
            sk0, g0, best = b.skaters(me, t, end), b.goalies(me, t, end), None
            low = [i for i in me if b.kind[i] == "G" and i not in core]
            pair = (ids[due[0]["add"]], ids[due.pop(0)["drop"]]) if due else None
            for a in [pair[0]] if pair else fa:
                r = rows[a]
                if pair is None and (a in me or a in taken or a in later or (r.get("espn_gp") or 0) < (MIN_GS if r["kind"] == "G" else MIN_GP) or not b.V[a, t:end].any()):
                    continue
                for d in [pair[1]] if pair else (low if b.kind[a] == "G" else [i for i in me if b.kind[i] != "G"]):
                    hurt = b.hurt(d, t)
                    if pair is None and (d in later or b.kind[a] != "G" and not hurt and (d in core or not allowed(r, rows[d]))):
                        continue
                    keep = edge(a) * KEEP - edge(d) * (HURT_KEEP if hurt else KEEP)
                    if pair is None and keep < -KEEP_CAP:
                        continue
                    new = [a if i == d else i for i in me]
                    per = (b.goalies(new, t, end) - g0) if b.kind[a] == "G" else (b.skaters(new, t, end) - sk0)
                    if b.kind[a] != b.kind[d] and "G" in (b.kind[a], b.kind[d]):
                        per = b.daily(new)[t:end] - sk0 - g0
                    s = float(per @ w) + keep
                    if (pair or s >= BAR) and (best is None or s > best[0]):
                        best = (s, a, d, float(per[:nxt - t].sum()), hurt, float(per.sum()))
            if best is None:
                break
            s, a, d, gain, hurt, gain7 = best
            on = lambda i: [str(b.days[u].date()) for u in range(t, min(nxt, len(b.days))) if b.V[i, u]]
            moves.append(dict(day=str(b.days[t].date()), add=rows[a]["name"], drop=rows[d]["name"], kind=str(b.kind[a]), score=round(s, 1),
                              gain=round(gain, 1), gain7=round(gain7, 1), games=on(a), drop_games=on(d), hurt=hurt, back=b.out_until[d] or None))
            me = [a if i == d else i for i in me]
            taken.add(d)
            left[mon] -= 1
    return moves


def settle(old: list[dict], new: list[dict], today: str, rostered: set[str], free: set[str], out: set[str]) -> tuple[list[dict], list[str]]:
    """Keep yesterday's booked moves unless something real changed. Returns (plan, what changed and why)."""
    plan, notes, used, coming = [], [], set(), set(rostered)
    for m in old:
        if m["add"] in rostered:
            notes.append(f"Done: {m['add']} is on your team.")
            continue
        why = (f"{m['add']} is no longer a free agent" if m["add"] not in free else f"{m['add']} is hurt" if m["add"] in out else
               f"{m['drop']} is no longer on your team" if m["drop"] not in coming else
               "it no longer adds points" if m["score"] <= 0 else
               "it was a small one and its day has passed" if m.get("small") and m["day"] < today else None)
        if m["day"] < today and not why:
            m = dict(m, day=today, late=True)
        rival = next((x for x in new if x["drop"] == m["drop"] and x["add"] != m["add"]), None)
        if not why and rival and rival["score"] >= m["score"] + CHANGE_BAR:
            why = f"{rival['add']} is now {rival['score'] - m['score']:.1f} points better"
        if why:
            notes.append(f"Changed: {m['add']} for {m['drop']} is off, because {why}.")
            continue
        plan.append(m)
        coming = coming - {m["drop"]} | {m["add"]}
        used |= {m["add"], m["drop"]}
    for m in new:
        if m["add"] not in used and m["drop"] not in used:
            plan.append(m)
            used |= {m["add"], m["drop"]}
    return sorted(plan, key=lambda m: m["day"]), notes


def win(a, b):
    from math import erf, sqrt
    return .5 * (1 + erf((a - b) / sqrt(2 * VAR * max(a + b, 1e-9))))


def side(b: Board, ix, days) -> dict:
    d = b.daily(ix)
    g = b.goalies(ix)
    playing = lambda k: [int(sum(b.V[i, j] > 0 for i in ix if b.kind[i] == k)) for j in days]
    return dict(total=round(float(d[days].sum()), 1), goalies=round(float(g[days].sum()), 1), skaters=round(float((d - g)[days].sum()), 1),
                nights=[round(float(d[j]), 1) for j in days], F=playing("F"), D=playing("D"))


def scout(b: Board, mine, opp, days, trans, name) -> dict:
    """The opponent: points by night, goalies likely to start, who is hurt, best players, recent moves."""
    rows = b.rows
    nets = [dict(name=rows[i]["name"], starts=round(float(sum(b.p[i, j] for j in days if b.V[i, j] > 0)), 1),
                 nights=[str(b.days[j].date()) for j in days if b.V[i, j] > 0], per_start=rows[i].get("proj_fp_start")) for i in opp if b.kind[i] == "G"]
    hurt = [dict(name=rows[i]["name"], status=rows[i]["injury"], back=b.out_until[i]) for i in opp if b.out_until[i]]
    ev = (b.V * b.p)
    top = sorted(((round(float(ev[i, days].sum()), 1), rows[i]["name"], int((b.V[i, days] > 0).sum())) for i in opp if b.kind[i] != "G"), reverse=True)[:5]
    since = str(b.days[0].date() - timedelta(28))
    mv = [t for t in trans if t["team"].strip().replace("’", "'") == name and t["ts"] >= since and t["add"]]
    return dict(name=name, me=side(b, mine, days), opp=side(b, opp, days), goalies=nets, hurt=hurt, top=top, adds_28d=len(mv),
                last_adds=[dict(on=t["ts"][:10], add=t["add"], drop=t["drop"]) for t in mv[:3]])


def make(data: dict, sched: pd.DataFrame, start: str, opp_name: str, trans, adds_left: dict[str, int], week_start: str, back=None, forms=None) -> dict:
    mine, fas = data["mine"], [r for r in data["free_agents"] if r.get("state") != "waivers"]
    opp = [r for r in data["search"]["league"] if r["owner"].strip() == opp_name]
    rows = mine + fas + opp
    d0 = pd.Timestamp(start)
    wk = pd.Timestamp(week_start)
    days = [d0 + pd.Timedelta(days=i) for i in range((wk - d0).days + 14)]
    b = Board(rows, sched, days, back or {}, forms or opponent.load_form(d0.year if d0.month >= 9 else d0.year - 1))
    act = [i for i in range(len(mine)) if mine[i].get("slot") != "IR"]
    ix_opp = [i for i in range(len(mine) + len(fas), len(rows)) if rows[i].get("slot") != "IR"]
    visits = [j for j, d in enumerate(days) if d < wk + pd.Timedelta(days=7) and (j == 0 or d.weekday() in VISITS)]
    fa = [i for i in range(len(mine), len(mine) + len(fas)) if rows[i].get("model") and rows[i].get("injury") not in OUT]
    moves = book(b, act, fa, visits, dict(adds_left), max(1, (sched["date"].max() - d0).days))
    idx = {r["name"]: i for i, r in reversed(list(enumerate(rows)))}
    week = [j for j, d in enumerate(days) if wk <= d < wk + pd.Timedelta(days=7)]
    me, per = list(act), {}
    for j in range(len(days)):
        for m in moves:
            if m["day"] == str(days[j].date()):
                me = [idx[m["add"]] if i == idx[m["drop"]] else i for i in me]
        per[j] = float(b.daily(me)[j])
    s = scout(b, act, ix_opp, week, trans, opp_name)
    planned = round(sum(per[j] for j in week), 1)
    return dict(start=start, week=week_start, moves=moves, scout=s, with_plan=planned, nights_with_plan=[round(per[j], 1) for j in week],
                win=dict(hold=round(win(s["me"]["total"], s["opp"]["total"]), 2), plan=round(win(planned, s["opp"]["total"]), 2)),
                visits=[str(days[j].date()) for j in visits])


def moves_points(b: Board, act, moves, idx) -> list[float]:
    """Expected points for every day with the moves made on their days."""
    me, out = list(act), []
    for j, d in enumerate(b.days):
        for m in moves:
            if m["day"] == str(d.date()):
                me = [idx[m["add"]] if i == idx[m["drop"]] else i for i in me]
        out.append(float(b.daily(me)[j]))
    return out


def page(mine: list[dict], fas: list[dict], league: dict[str, list[dict]], sched: pd.DataFrame, matchup: dict, trans: list[dict],
         used: int, now: datetime | None = None, pucks=None, back=None, forms=None, state: Path | None = None) -> dict:
    """The plan for the page: what is booked for the rest of this matchup and the next one, kept from the last build.

    mine: the roster with any add that ESPN has accepted but not yet shown. used: adds already made this matchup.
    Saves the booked moves in STATE, so the next build changes them only for a reason (settle)."""
    now = now or datetime.now(TZ)
    state = state or STATE
    today = now.date()
    monday = today - timedelta(today.weekday())
    nxt_mon = monday + timedelta(7)
    pucks = first_pucks(monday, nxt_mon + timedelta(6)) if pucks is None else pucks
    back = return_dates() if back is None else back
    start = date.fromisoformat(add_counts_on(now, pucks))
    saved = json.loads(state.read_text()) if state.exists() else {}
    old = [dict(m) for m in saved.get("moves", [])]
    done = [m for m in saved.get("done", []) if m["day"] >= str(monday)]

    fas = [r for r in fas if r.get("state") != "waivers"]
    nxt = matchup.get("next") or {}
    opps = {k: [r for r in league.get(v or "", []) if r.get("slot") != "IR"] for k, v in (("now", matchup.get("opp")), ("next", nxt.get("opp")))}
    rows = mine + fas + opps["now"] + opps["next"]
    days = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range((nxt_mon - start).days + 14)]
    b = Board(rows, sched, days, back, forms or opponent.load_form(start.year if start.month >= 9 else start.year - 1))
    act = [i for i, r in enumerate(mine) if r.get("slot") != "IR"]
    idx = {r["name"]: i for i, r in reversed(list(enumerate(rows)))}
    fa = [i for i in range(len(mine), len(mine) + len(fas)) if rows[i].get("model") and rows[i].get("injury") not in OUT]
    to_go = max(1, (sched["date"].max() - days[0]).days)
    left = {str(monday): max(0, WEEKLY - used), str(nxt_mon): WEEKLY}

    # Mon, Thu and Sun are visits. Another day only takes moves that are overdue, or starts a brand new plan.
    rostered = {r["name"] for r in mine}
    for m in old:
        if m["add"] in rostered:
            done.append(dict(m, made=str(today)))
    old = [m for m in old if m["add"] not in rostered]
    overdue = [m for m in old if m["day"] <= str(start) and not (m.get("small") and m["day"] < str(start))]
    regular = start.weekday() in VISITS
    made = sum(m["day"] == str(start) for m in done)
    room = PER_VISIT if not saved else max(len(overdue), PER_VISIT - made) if regular else len(overdue)
    visits = [j for j, d in enumerate(days) if d.date() < nxt_mon + timedelta(7) and (d.weekday() in VISITS or j == 0 and room)]
    plan = lambda fixed: book(b, act, fa, visits, dict(left), to_go, fixed, room if visits and visits[0] == 0 else PER_VISIT)

    free, out = {rows[i]["name"] for i in range(len(mine), len(mine) + len(fas))}, {r["name"] for r in fas if r.get("injury") in OUT}
    ok = settle([dict(m, score=1.0) for m in old], [], str(start), rostered, free, out)[0]      # still possible at all
    scored = {(m["add"], m["drop"]): m for m in plan(ok)}
    fresh_ = plan([])
    _, notes = settle([dict(m, score=scored.get((m["add"], m["drop"]), m)["score"]) for m in old], fresh_, str(start), rostered, free, out)
    off = {n.split(" is off,")[0].removeprefix("Changed: ") for n in notes}
    keep = [m for m in ok if f"{m['add']} for {m['drop']}" not in off]
    moves = plan(keep)

    hold, per = moves_points(b, act, [], idx), moves_points(b, act, moves, idx)
    this = [j for j, d in enumerate(days) if d.date() < nxt_mon]
    after = [j for j, d in enumerate(days) if nxt_mon <= d.date() < nxt_mon + timedelta(7)]
    say = lambda d: pucks[d].strftime("%a %b %-d, %-I:%M %p") if d in pucks else pd.Timestamp(d).strftime("%a %b %-d") + ", no games"
    keys = ("team", "pos", "kind", "espn_ppg", "espn_gp", "rate", "proj_fp_start", "injury")
    for m in moves:
        m.update(worth=max(m["gain"], m["gain7"]), span="by the next visit" if m["gain"] > m["gain7"] else "over the next 7 days",
                 small=not m["hurt"] and max(m["score"], m["gain7"]) < SMALL)
        m.update(week="this" if m["day"] < str(nxt_mon) else "next", deadline=say(m["day"]), deadline_at=pucks[m["day"]].isoformat() if m["day"] in pucks else None,
                 add_row={k: rows[idx[m["add"]]].get(k) for k in keys}, drop_row={k: rows[idx[m["drop"]]].get(k) for k in keys})
    log = [x for x in saved.get("log", []) if x["on"] >= str(today - timedelta(7))] + [dict(on=str(today), text=n) for n in notes]
    ix = lambda rs: [idx[r["name"]] for r in rs]
    res = dict(start=str(start), made_at=now.isoformat(timespec="minutes"), moves=moves, done=done, log=log[-12:], used=used, left=left[str(monday)],
               this=dict(opp=matchup.get("opp"), gain=round(sum(per[j] - hold[j] for j in this), 1), scout=scout(b, act, ix(opps["now"]), this, trans, matchup.get("opp")) if this and opps["now"] else None),
               next=None, visits=[dict(day=str(days[j].date()), deadline=say(str(days[j].date()))) for j in visits])
    if opps["next"] and after:
        s = scout(b, act, ix(opps["next"]), after, trans, nxt["opp"])
        # The roster that starts next week already has this week's moves, so "hold" is the lineup as it stands today.
        p = sum(per[j] for j in after)
        res["next"] = dict(opp=nxt["opp"], week=nxt.get("week"), starts=str(nxt_mon), scout=s, me=round(s["me"]["total"], 1), with_plan=round(p, 1),
                           nights=[dict(date=str(days[j].date()), me=round(hold[j], 1), plan=round(per[j], 1), opp=s["opp"]["nights"][k]) for k, j in enumerate(after)],
                           win=dict(hold=round(win(s["me"]["total"], s["opp"]["total"]), 2), plan=round(win(p, s["opp"]["total"]), 2)))
    state.parent.mkdir(parents=True, exist_ok=True)
    slim = ("day", "add", "drop", "kind", "score", "gain", "gain7", "worth", "span", "small", "deadline", "deadline_at", "hurt", "back")
    state.write_text(json.dumps(dict(made_at=res["made_at"], start=str(start), moves=[{k: m.get(k) for k in slim} for m in moves], done=done, log=log[-12:]), indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data.json"))
    ap.add_argument("--start")
    ap.add_argument("--week", required=True, help="Monday of the matchup to plan")
    ap.add_argument("--opp", required=True)
    ap.add_argument("--left", type=int, default=WEEKLY, help="adds left in the week of --start")
    ap.add_argument("--sched", default="/mnt/project-files/fantasy-model/shadow/sched.csv")
    ap.add_argument("--json")
    a = ap.parse_args()
    week = date.fromisoformat(a.week)
    pucks = first_pucks(datetime.now(TZ).date(), week + timedelta(6))
    start = a.start or add_counts_on(datetime.now(TZ), pucks)
    mon = str(date.fromisoformat(start) - timedelta(date.fromisoformat(start).weekday()))
    trans = json.loads((HERE / "espn" / "transactions.json").read_text())["rows"]
    out = make(json.loads(Path(a.data).read_text()), pd.read_csv(a.sched, parse_dates=["date"]), start, a.opp, trans,
               {a.week: WEEKLY} | {mon: a.left}, a.week, return_dates())
    out["deadlines"] = {v: pucks[v].strftime("%a %-I:%M %p") for v in out["visits"] if v in pucks}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
