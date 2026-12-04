"""Daily lineup advice for the GM Desk dashboard ("Today's lineup").

For each day (Toronto date) it picks the best legal ESPN lineup from the current roster:
9 F, 5 D, 1 UTIL (any skater), 2 G, the rest on the bench. Skaters are ranked by the
project's model rate (pts/gm under league scoring); goalies are ranked by how sure we are
that they start tonight (confirmed > likely > projected > unknown > backup), then by model
pts/start. It also lists who has no game, who is hurt, what to change in ESPN, and
conflicts such as your goalie facing a team that has your skaters on it.

Live sources (same as the game-day alerts, via ../gameday/gameday.py): NHL schedule,
Daily Faceoff starting goalies, ESPN probable goalies, ESPN injury news. Any source that
fails is listed in the output; the lineup is still built from what is left.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gameday"))
import gameday as gd  # noqa: E402

TZ = gd.TZ
SLOTS = {"F": 9, "D": 5, "UTIL": 1, "G": 2}
OUT_STATUS = {"OUT", "IR", "INJURY_RESERVE", "SUSPENSION", "SUSPENDED", "O", "SSPD"}
DTD_STATUS = {"DAY_TO_DAY", "DAY-TO-DAY", "DTD", "QUESTIONABLE"}
CLOSE = 0.2  # model gap (pts/gm) below which a start/sit call is close to a coin flip (lineup audit 2026-11-14)
# Goalie start confidence tiers, best first. Used only for ordering, never shown as a probability.
TIER = {"confirmed": 5, "likely": 4, "projected": 3, "unknown": 2, "backup": 1, "not_starting": 0, "no_game": -1}
TIER_TEXT = {"confirmed": "Confirmed starter", "likely": "Likely starter", "projected": "Projected to start, not confirmed",
             "unknown": "Starter not announced yet", "backup": "Projected backup", "not_starting": "Not starting",
             "no_game": "No game"}


def _last(n):
    return gd.norm(n).split()[-1:] if n else []


def _status(p):
    return (p.get("injury") or "Active").upper().replace(" ", "_")


def _f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def skater_value(p):
    """Model pts/gm, or ESPN season pts/gm when the model has no row for him."""
    if p.get("model") and p.get("rate") is not None:
        return p["rate"], "model"
    return (p.get("espn_ppg") or 0.0), "season"


def goalie_value(p):
    if p.get("model") and p.get("proj_fp_start") is not None:
        return p["proj_fp_start"], "model"
    return (p.get("espn_ppg") or 0.0), "season"


def goalie_status(p, starters):
    """(tier, text, source) for one of our goalies from Daily Faceoff + ESPN probables."""
    s = starters.get(p["team"])
    if not s or not s.get("goalie"):
        return "unknown", "No starter listed yet", None
    mine = _last(s["goalie"]) == _last(p["name"])
    st = (s.get("status") or "Unconfirmed").lower()
    src = s.get("by")
    if s.get("disagree") and st != "confirmed":
        return "unknown", f"Sources disagree ({s['disagree']})", src
    if mine:
        if st == "confirmed":
            return "confirmed", f"Confirmed by {src}", src
        if st == "likely":
            return "likely", f"Likely per {src}", src
        return "projected", f"Projected by {src}, not confirmed", src
    if st == "confirmed":
        return "not_starting", f"{s['goalie']} is confirmed instead ({src})", src
    return "backup", f"{src} projects {s['goalie']} instead (not confirmed)", src


def live_sources(date, errors, used):
    games = gd.safe(gd.nhl_games, date, errors=errors, label="NHL schedule") or []
    if games:
        used.append("NHL schedule")
    df = gd.safe(gd.dailyfaceoff, date, errors=errors, label="Daily Faceoff goalies")
    starters = dict(df[1]) if df else {}
    if df:
        used.append("Daily Faceoff goalies")
    ep = gd.safe(gd.espn_probables, date, errors=errors, label="ESPN probable goalies") or {}
    if ep:
        used.append("ESPN probable goalies")
    for t, e in ep.items():
        s = starters.get(t)
        e_conf = (e.get("status") or "").lower() == "confirmed"
        if not s or not s.get("goalie"):
            starters[t] = {"goalie": e["goalie"], "status": "Confirmed" if e_conf else "Unconfirmed", "by": "ESPN"}
            continue
        same = _last(e["goalie"]) == _last(s["goalie"])
        if e_conf and s["status"] != "Confirmed":
            s.update(goalie=e["goalie"], status="Confirmed", by="ESPN")
        elif not same and s["status"] != "Confirmed" and not e_conf:
            s["disagree"] = f"Daily Faceoff: {s['goalie']}, ESPN: {e['goalie']}"
    return games, starters


def plan_day(mine, date, label, now, news, errors_all):
    errors, used = [], []
    games, starters = live_sources(date, errors, used)
    errors_all += errors
    by_team = {}
    for g in games:
        by_team[g["away"]] = (g, g["home"], False)
        by_team[g["home"]] = (g, g["away"], True)

    players = []
    for p in mine:
        q = dict(name=p["name"], team=p["team"], pos=p["pos"], kind=p["kind"], slot=p["slot"],
                 injury=p.get("injury") or "Active", season=p.get("espn_ppg"), gp=p.get("espn_gp") or 0)
        gm = by_team.get(p["team"])
        q["plays"] = gm is not None
        if gm:
            g, opp, home = gm
            q.update(opp=opp, vs=("vs " if home else "@ ") + opp, start=g["start"].strftime("%-I:%M %p"),
                     locked=g["start"] <= now or g.get("state") not in (None, "FUT", "PRE"))
        st = _status(p)
        n = news.get(gd.norm(p["name"])) if news else None
        q["news"] = n["short"] if n and n.get("short") and n["short"].lower() not in ("out", "day-to-day") else None
        q["out"] = st in OUT_STATUS or p["slot"] == "IR"
        # ESPN news in the last 36 hours that says he won't play counts as out even if ESPN's status lags
        if n and n.get("date") and n["date"] >= now - dt.timedelta(hours=36) and gd.OUT_WORDS.search(n.get("short") or "") and not q["out"]:
            q["out"], q["injury"] = True, "Out (news)"
        q["dtd"] = st in DTD_STATUS
        if p["kind"] == "G":
            v, src = goalie_value(p)
            q.update(value=v, value_src=src, share=p.get("start_share"))
            tier, why, _ = goalie_status(p, starters) if q["plays"] else ("no_game", "No game", None)
            q.update(tier=tier, gstatus=why)
        else:
            v, src = skater_value(p)
            q.update(value=v, value_src=src)
        players.append(q)

    can_score = lambda q: q["plays"] and not q["out"]
    lineup = {k: [] for k in SLOTS}
    taken = set()
    for kind in ("F", "D"):
        pool = sorted((q for q in players if q["kind"] == kind and can_score(q)), key=lambda q: -q["value"])
        lineup[kind] = pool[:SLOTS[kind]]
        taken |= {q["name"] for q in lineup[kind]}
    rest = sorted((q for q in players if q["kind"] != "G" and can_score(q) and q["name"] not in taken), key=lambda q: -q["value"])
    lineup["UTIL"] = rest[:1]
    taken |= {q["name"] for q in lineup["UTIL"]}
    gpool = sorted((q for q in players if q["kind"] == "G" and can_score(q) and q["tier"] not in ("not_starting",)),
                   key=lambda q: (-TIER[q["tier"]], -q["value"]))
    # two goalies from one NHL team: only one can start, so prefer a goalie from another team at the same tier
    chosen = []
    for q in gpool:
        if len(chosen) == SLOTS["G"]:
            break
        if any(c["team"] == q["team"] for c in chosen) and any(x["team"] != q["team"] and TIER[x["tier"]] >= TIER[q["tier"]]
                                                               for x in gpool if x not in chosen and x is not q):
            continue
        chosen.append(q)
    lineup["G"] = chosen
    taken |= {q["name"] for q in chosen}

    benched_g = [q for q in players if q["kind"] == "G" and can_score(q) and q.get("tier") == "not_starting"]
    sits = [q for q in players if can_score(q) and q["name"] not in taken and q not in benched_g]  # plays tonight but no room
    idle = [q for q in players if not q["plays"] and not q["out"]]
    hurt = [q for q in players if q["out"]]
    open_slots = {k: SLOTS[k] - len(v) for k, v in lineup.items()}

    # what to change in ESPN, against the lineup ESPN has right now
    active = lambda q: q["slot"] not in ("Bench", "IR")
    put_in = [q for q in players if q["name"] in taken and not active(q)]
    # Bench only as many active players as are needed to make room, per slot type (G vs skater),
    # worst first: hurt, then no game, then lowest projection.
    changes = [dict(action="start", name=q["name"], why=_start_why(q)) for q in put_in]
    for grp in ("G", "S"):
        need = sum(1 for q in put_in if (q["kind"] == "G") == (grp == "G"))
        cands = [q for q in players if active(q) and q["name"] not in taken and (q["kind"] == "G") == (grp == "G")]
        cands.sort(key=lambda q: (0 if q["out"] else 1 if not q["plays"] or q.get("tier") == "not_starting" else 2, q["value"]))
        for i, q in enumerate(cands):
            if i < need or (q["plays"] and not q["out"] and q.get("tier") != "not_starting"):
                why = ("He is listed " + q["injury"] + " and won't score." if q["out"]
                       else "No game today." if not q["plays"]
                       else f"Not starting tonight ({q['gstatus']})." if q.get("tier") == "not_starting"
                       else "He plays, but the players ahead of him project more today.")
                changes.append(dict(action="bench", name=q["name"], why=why))

    for q in [q for q in players if q["slot"] == "IR" and not q["out"]]:
        changes.append(dict(action="activate", name=q["name"], why="ESPN lists him healthy but he is on your IR slot."))
    ir_used = any(q["slot"] == "IR" for q in players)
    hurt_active = [q for q in players if q["out"] and active(q)]
    if hurt_active and ir_used:
        changes.append(dict(action="note", name="IR spot is full",
                            why=f"{_join([q['name'] for q in hurt_active])} {'are' if len(hurt_active) > 1 else 'is'} hurt but can't go on IR while "
                                f"{_join([q['name'] for q in players if q['slot'] == 'IR'])} is there. A hurt player in an active slot only "
                                "costs you on a night when a healthy player needs that spot, and this page tells you to bench him then."))

    # close calls: the last player in vs the best player left out, same slot type
    close = []
    for kind in ("F", "D"):
        ins = [q for q in lineup[kind] + lineup["UTIL"] if q["kind"] == kind]
        outs = [q for q in sits if q["kind"] == kind]
        if ins and outs:
            a, b = min(ins, key=lambda q: q["value"]), max(outs, key=lambda q: q["value"])
            gap = a["value"] - b["value"]
            if gap < CLOSE:
                pick = a if (a["season"] or 0) >= (b["season"] or 0) else b
                close.append(dict(a=a["name"], b=b["name"], gap=round(gap, 2), text=(
                    f"{a['name']} ({_f(a['value'])} model, {_f(a['season'])} season pts/gm) vs {b['name']} "
                    f"({_f(b['value'])} model, {_f(b['season'])} season). Only {gap:.2f} apart, which is close to a coin flip "
                    f"(the higher number wins about 52-55% of nights at gaps under 0.2). "
                    + ("The lineup above already favours the one scoring more this season." if pick is a
                       else f"If you'd rather go with this season's scoring, start {b['name']} instead."))))

    gin = lineup["G"]
    gout = [q for q in sits if q["kind"] == "G"]
    if gin and gout:
        a = min(gin, key=lambda q: (TIER[q["tier"]], q["value"]))
        b = max(gout, key=lambda q: (TIER[q["tier"]], q["value"]))
        if a["tier"] == b["tier"] and a["value"] - b["value"] < 0.5:
            close.append(dict(a=a["name"], b=b["name"], gap=round(a["value"] - b["value"], 2), text=(
                f"Both are {TIER_TEXT[a['tier']].lower()}s. {a['name']}: {_f(a['value'])} model pts/start, {_f(a['season'])} this season "
                f"({a['gp']} starts). {b['name']}: {_f(b['value'])} model, {_f(b['season'])} this season ({b['gp']} starts). "
                "One goalie start swings by about 5 points either way, so a gap this small is a toss-up.")))
    conflicts = _conflicts(lineup, players, by_team, extra_g=[q for q in gout if TIER[q["tier"]] >= TIER["projected"]])
    return dict(
        date=date, label=label, day=dt.date.fromisoformat(date).strftime("%a %b %-d"),
        games=[dict(away=g["away"], home=g["home"], start=g["start"].strftime("%-I:%M %p"),
                    locked=g["start"] <= now or g.get("state") not in (None, "FUT", "PRE")) for g in games],
        lineup={k: [_pub(q) for q in v] for k, v in lineup.items()}, open_slots=open_slots,
        sits=[_pub(q) for q in sorted(sits, key=lambda q: -q["value"])],
        idle=[_pub(q) for q in sorted(idle, key=lambda q: (q["kind"], -q["value"]))] + [_pub(q) for q in benched_g],
        hurt=[_pub(q) for q in hurt],
        goalies=[_pub(q) for q in sorted((q for q in players if q["kind"] == "G"), key=lambda q: (-TIER[q["tier"]], -q["value"]))],
        changes=changes, close=close, conflicts=conflicts,
        playing=sum(1 for q in players if can_score(q)),
        sources=used, errors=errors,
    )


def _start_why(q):
    if q["kind"] == "G":
        return f"{q['gstatus']}. {q['vs']} at {q['start']}."
    return f"Plays {q['vs']} at {q['start']}."


def _pub(q):
    keep = ("name", "team", "pos", "kind", "slot", "injury", "season", "gp", "plays", "opp", "vs", "start", "locked",
            "value", "value_src", "dtd", "out", "news", "tier", "gstatus", "share")
    out = {k: q.get(k) for k in keep if k in q}
    if out.get("value") is not None:
        out["value"] = round(out["value"], 2)
    return out


def _conflicts(lineup, players, by_team, extra_g=()):
    """Your goalie facing a team you have skaters on; your two goalies facing each other; two goalies on one team."""
    starters = [q for k in ("F", "D", "UTIL") for q in lineup[k]]
    out = []
    for g in list(lineup["G"]) + list(extra_g):
        benched = g not in lineup["G"]
        opp = g.get("opp")
        mine = [s for s in starters if s["team"] == opp]
        if mine:
            sk_total = sum(s["value"] for s in mine)
            names = [s["name"] for s in mine]
            out.append(dict(kind="goalie_vs_skaters", goalie=g["name"], opp=opp, skaters=names,
                title=f"{g['name']} faces {opp}, where you have {_join(names)}",
                text=(("He is on your bench tonight for other reasons; this matchup is not a reason to sit anyone. " if benched
                       else "Start them all. ") + f"Each player's expected points simply add up: {g['name']} {_f(g['value'])} pts a start, "
                      + ", ".join(f"{s['name']} {_f(s['value'])}" for s in mine)
                      + f" = about {g['value'] + sk_total:.1f} together. When one of your skaters scores on your goalie, the skater gets "
                        "+2 for the goal (+0.1 for the shot) and the goalie gets −2 and misses a 0.2 save, so that goal is roughly a wash, "
                        "not a loss. Everything else still counts for you: their shots, hits, blocks and assists, and his saves (0.2 each) "
                        "and a win (4). Benching any of them only throws those points away. Sit one only if a bench player who is "
                        "not in this game projects just as much.")))
    gs = lineup["G"]
    if len(gs) == 2 and gs[0].get("opp") == gs[1]["team"]:
        out.append(dict(kind="goalies_face_off", goalie=gs[0]["name"], opp=gs[1]["team"], skaters=[gs[1]["name"]],
            title=f"Your two goalies face each other ({gs[0]['name']} vs {gs[1]['name']})",
            text=("Only one can get the win (4 pts), but both collect saves (0.2 each), and expected points still add up. "
                  "Start both if both are confirmed and no other goalie of yours starts tonight.")))
    teams = {}
    for q in players:
        if q["kind"] == "G" and q["plays"] and not q["out"]:
            teams.setdefault(q["team"], []).append(q)
    for t, qs in teams.items():
        if len(qs) > 1:
            qs = sorted(qs, key=lambda q: -TIER[q["tier"]])
            sure = qs[0]["tier"] in ("confirmed", "likely")
            out.append(dict(kind="same_team_goalies", goalie=qs[0]["name"], opp=t, skaters=[q["name"] for q in qs[1:]],
                title=f"{_join([q['name'] for q in qs])} both play for {t}",
                text=(f"Only one can start. {qs[0]['name']} is the {qs[0]['tier']} starter ({qs[0]['gstatus']}), so start him and sit "
                      f"{_join([q['name'] for q in qs[1:]])}, who scores nothing as the backup." if sure else
                      "Only one can start, and neither is confirmed yet. The lineup uses the projected starter; "
                      "the game-day alerts will tell you if the other one gets the net.")))
    return out


def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def build(mine, now=None, days=2):
    """Lineup plans for today and the next day(s), Toronto dates. Today is skipped once all its games have started."""
    now = now or dt.datetime.now(TZ)
    errors = []
    news = gd.safe(gd.espn_injury_news, errors=errors, label="ESPN injury news") or {}
    out = []
    for i in range(days):
        d = (now + dt.timedelta(days=i)).date().isoformat()
        label = "Today" if i == 0 else "Tomorrow" if i == 1 else (now + dt.timedelta(days=i)).strftime("%A")
        out.append(plan_day(mine, d, label, now, news, errors))
    return dict(built=now.isoformat(timespec="minutes"), days=out,
                news_ok=bool(news), errors=sorted(set(errors)))
