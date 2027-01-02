#!/usr/bin/env python3
"""Game-day lineup alerts for Styles Farm (ESPN H2H points, league 707615099, team 5).

Subcommands
  plan  [--date YYYY-MM-DD]
        NHL schedule for the day (Toronto date) and the alert run times:
        "early" 90 min before the first puck drop of each wave of games,
        "final" 25 min before each cluster of start times (most goalies are only
        confirmed at warmups, ~30 min before puck), and one "wrap" run after the
        last wave to catch players who left a game early.
  check [--date YYYY-MM-DD] [--roster FILE] [--goalies FILE] [--transcript FILE] [--out DIR]
        Reads Daily Faceoff starting goalies and the ESPN roster / free-agent goalies
        (raw Flaim JSON; by default pulled from the newest session transcript),
        writes alert.md + alert.json and prints the alert. First line of stdout is
        ACTION_NEEDED: yes|no.
        Live sources: Daily Faceoff starting goalies + team line combinations (morning
        skate lines, scratches, game-time decisions), ESPN scoreboard probable goalies,
        ESPN injury news, NHL schedule / boxscore / shift charts (in-game early exits).
        --state FILE remembers which early-exit alerts were already sent.

Only the standard library is used. Stats are season totals scored with league rules.
"""
import argparse, datetime as dt, glob, json, os, re, sys, unicodedata, urllib.request
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Toronto")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
ACTIVE_BAD = {"OUT", "DAY-TO-DAY", "DTD", "IR", "INJURY_RESERVE", "SUSPENSION", "SUSPENDED"}
STREAM_MIN = 2.0  # pts/gm a free-agent goalie needs before a one-night stream is suggested
ALIAS = {"TB": "TBL", "NJ": "NJD", "LA": "LAK", "SJ": "SJS", "WAS": "WSH", "MON": "MTL",
         "UTAH": "UTA", "UHC": "UTA", "CLB": "CBJ", "NAS": "NSH", "CAL": "CGY", "VEG": "VGK"}


def team(t):
    t = (t or "").upper().strip()
    return ALIAS.get(t, t)


def norm(name):
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s).strip()


def get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def today():
    return dt.datetime.now(TZ).date().isoformat()


# ---------------- data sources ----------------
def nhl_games(date):
    d = json.loads(get(f"https://api-web.nhle.com/v1/schedule/{date}"))
    out = []
    for day in d.get("gameWeek", []):
        if day.get("date") != date:
            continue
        for g in day.get("games", []):
            start = dt.datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00")).astimezone(TZ)
            out.append({"away": team(g["awayTeam"]["abbrev"]), "home": team(g["homeTeam"]["abbrev"]),
                        "start": start, "state": g.get("gameState"), "id": g.get("id")})
    return sorted(out, key=lambda g: g["start"])


def dailyfaceoff(date):
    html = get(f"https://www.dailyfaceoff.com/starting-goalies/{date}")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError("Daily Faceoff page layout changed: no __NEXT_DATA__ block")
    pp = json.loads(m.group(1))["props"]["pageProps"]
    starters = {}  # team -> info
    for g in pp.get("data") or []:
        for side in ("home", "away"):
            t = team(g.get(f"{side}TeamAbbreviation"))
            starters[t] = {
                "goalie": g.get(f"{side}GoalieName"),
                "status": g.get(f"{side}NewsStrengthName") or "Unconfirmed",
                "detail": (g.get(f"{side}NewsDetails") or "").strip(),
                "source": g.get(f"{side}NewsSourceName"),
                "updated": g.get(f"{side}NewsCreatedAt"),
                "slug": g.get(f"{side}TeamSlug"),
                "by": "Daily Faceoff",
            }
    return pp.get("date"), starters


def safe(fn, *args, errors=None, label=""):
    """Run an optional source; record the failure instead of crashing the check."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 - any network/layout failure
        if errors is not None:
            errors.append(f"{label or fn.__name__}: {type(e).__name__}: {e}"[:200])
        return None


def next_data(html):
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError("page layout changed: no __NEXT_DATA__ block")
    return json.loads(m.group(1))["props"]["pageProps"]


def dfo_lines(slug):
    """Daily Faceoff line combinations for one team (beat-reporter lines from morning skate / warmups)."""
    c = next_data(get(f"https://www.dailyfaceoff.com/teams/{slug}/line-combinations"))["combinations"]
    players = {}
    for p in c.get("players") or []:
        k = norm(p.get("name"))
        grp = p.get("groupIdentifier") or ""
        cur = players.setdefault(k, {"name": p.get("name"), "groups": set(), "injury": None, "gtd": False, "news": None})
        cur["groups"].add(grp)
        cur["injury"] = cur["injury"] or p.get("injuryStatus")
        cur["gtd"] = cur["gtd"] or bool(p.get("gameTimeDecision"))
        ln = p.get("latestNews") or {}
        if ln.get("details"):
            cur["news"] = (ln.get("createdAt"), ln["details"].strip())
    upd = c.get("updatedAt")
    return {"updated": dt.datetime.fromisoformat(upd.replace("Z", "+00:00")) if upd else None,
            "source": c.get("sourceName"), "players": players}


def espn_probables(date):
    """ESPN scoreboard probable goalies: team -> {goalie, status (Confirmed/Expected)}."""
    d = json.loads(get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates=" + date.replace("-", "")))
    out = {}
    for e in d.get("events") or []:
        for c in (e.get("competitions") or [])[:1]:
            for t in c.get("competitors") or []:
                for p in (t.get("probables") or [])[:1]:
                    st = p.get("status")
                    st = st.get("name") if isinstance(st, dict) else st
                    out[team(t["team"]["abbreviation"])] = {"goalie": (p.get("athlete") or {}).get("displayName"),
                                                            "status": st or "Expected"}
    return out


OUT_WORDS = re.compile(r"\b(won't play|will not play|won't dress|will not dress|ruled out|is out|will be out|"
                       r"scratch|not in the lineup|out of the lineup|miss(es)? (sunday|monday|tuesday|wednesday|"
                       r"thursday|friday|saturday|tonight|today)|unavailable|placed on (ir|injured reserve|ltir|long-term))\b", re.I)
GTD_WORDS = re.compile(r"\b(game-time decision|questionable|doubtful|uncertain|will be evaluated|did not practice|"
                       r"missed (morning )?skate|didn't skate)\b", re.I)


def espn_injury_news():
    """ESPN league-wide injury list: norm name -> {status, short, date}."""
    d = json.loads(get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"))
    out = {}
    for t in d.get("injuries") or []:
        for i in t.get("injuries") or []:
            a = i.get("athlete") or {}
            when = i.get("date")
            out[norm(a.get("displayName"))] = {
                "status": i.get("status"), "short": (i.get("shortComment") or "").strip(),
                "date": dt.datetime.fromisoformat(when.replace("Z", "+00:00")) if when else None}
    return out


def nhl_finished_or_live(date):
    """Games on date that have started: list of {id, away, home, state}."""
    d = json.loads(get(f"https://api-web.nhle.com/v1/score/{date}"))
    return [{"id": g["id"], "away": team(g["awayTeam"]["abbrev"]), "home": team(g["homeTeam"]["abbrev"]),
             "state": g.get("gameState"),
             "start": dt.datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))} for g in d.get("games") or []
            if g.get("gameState") in ("LIVE", "CRIT", "OFF", "FINAL")]


STARTED = ("LIVE", "CRIT", "OFF", "FINAL")


def _strength(code, scorer_home):
    """'pp', 'sh' or 'ev' for a goal from the NHL situationCode (away G, away skaters, home skaters, home G).
    A pulled goalie's extra attacker does not make it a power play: 6-on-5 with an empty net is even strength."""
    try:
        ag, a, h, hg = (int(c) for c in code)
    except (TypeError, ValueError):
        return "ev"
    a -= 1 if ag == 0 else 0
    h -= 1 if hg == 0 else 0
    mine, theirs = (h, a) if scorer_home else (a, h)
    return "pp" if mine > theirs else "sh" if mine < theirs else "ev"


def game_label(pbp):
    st = pbp.get("gameState")
    pd = pbp.get("periodDescriptor") or {}
    clock = pbp.get("clock") or {}
    if st in ("OFF", "FINAL"):
        last = (pbp.get("gameOutcome") or {}).get("lastPeriodType") or pd.get("periodType")
        return "Final" + ("/OT" if last == "OT" else "/SO" if last == "SO" else "")
    n, typ = pd.get("number") or 1, pd.get("periodType")
    per = "OT" if typ == "OT" else "SO" if typ == "SO" else {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"P{n}")
    if clock.get("inIntermission"):
        return f"{per} intermission"
    return f"{per} {clock.get('timeRemaining') or ''}".strip()


def live_box(game_id):
    """Box score of a started game with the stats ESPN scores. Returns {state, label, final, players}.
    players maps (team, normalized full name) to {name, goalie, G, A, PPP, SHP, SOG, HIT, BLK} for skaters
    and {name, goalie, W, GA, SV, SO, OTL, started} for goalies. PPP/SHP come from the play-by-play
    (the box score only has power-play goals)."""
    pbp = json.loads(get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"))
    box = json.loads(get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/boxscore"))
    home_id = pbp["homeTeam"]["id"]
    abbr = {pbp["homeTeam"]["id"]: team(pbp["homeTeam"]["abbrev"]), pbp["awayTeam"]["id"]: team(pbp["awayTeam"]["abbrev"])}
    names = {r["playerId"]: (abbr.get(r["teamId"]), f"{r['firstName']['default']} {r['lastName']['default']}") for r in pbp.get("rosterSpots") or []}
    special = {}
    for e in pbp.get("plays") or []:
        if e.get("typeDescKey") != "goal" or (e.get("periodDescriptor") or {}).get("periodType") == "SO":
            continue
        dd = e.get("details") or {}
        kind = _strength(e.get("situationCode"), dd.get("eventOwnerTeamId") == home_id)
        if kind == "ev":
            continue
        for k in ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId"):
            if dd.get(k):
                c = special.setdefault(dd[k], {"pp": 0, "sh": 0})
                c[kind] += 1
    final = pbp.get("gameState") in ("OFF", "FINAL")
    players = {}
    for side in ("awayTeam", "homeTeam"):
        grp = (box.get("playerByGameStats") or {}).get(side) or {}
        for r in (grp.get("forwards") or []) + (grp.get("defense") or []):
            tm, nm = names.get(r["playerId"], (None, r["name"]["default"]))
            sp = special.get(r["playerId"], {"pp": 0, "sh": 0})
            players[(tm, norm(nm))] = dict(name=nm, goalie=False, G=r.get("goals", 0), A=r.get("assists", 0), PPP=sp["pp"],
                                           SHP=sp["sh"], SOG=r.get("sog", 0), HIT=r.get("hits", 0), BLK=r.get("blockedShots", 0),
                                           toi=r.get("toi"))
        for r in grp.get("goalies") or []:
            tm, nm = names.get(r["playerId"], (None, r["name"]["default"]))
            dec = r.get("decision")
            mates = [x for x in grp.get("goalies") or [] if x is not r and _sec(x.get("toi") or "0:00") > 0]
            so = final and dec == "W" and not r.get("goalsAgainst") and not mates
            players[(tm, norm(nm))] = dict(name=nm, goalie=True, W=int(dec == "W"), OTL=int(dec == "O"), GA=r.get("goalsAgainst", 0),
                                           SV=r.get("saves", 0), SO=int(so), started=bool(r.get("starter")), toi=r.get("toi"),
                                           decision=dec)
    return dict(state=pbp.get("gameState"), label=game_label(pbp), final=final, players=players)


def _sec(s):
    m, sec = (s or "0:00").split(":")
    return int(m) * 60 + int(sec)


def early_exits(game, min_gap=10 * 60):
    """Skaters whose last shift ended >= min_gap of game time before the latest shift in the game.

    Uses NHL shift charts. Live, they lag the game clock by several minutes (8 game-minutes on
    2026-11-29), so the gap is measured against the latest charted shift, not the clock.
    The caller decides how big a gap is alarming. Returns list of
    {name, team, last_min, toi_min, game_min, game_id, state}."""
    d = json.loads(get(f"https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={game['id']}"))
    last, toi, who = {}, {}, {}
    for s in d.get("data") or []:
        if s.get("typeCode") != 517 or not s.get("endTime"):
            continue
        t = (int(s["period"]) - 1) * 1200 + _sec(s["endTime"])
        k = (team(s["teamAbbrev"]), norm(f"{s['firstName']} {s['lastName']}"))
        who[k] = f"{s['firstName']} {s['lastName']}"
        last[k] = max(last.get(k, 0), t)
        toi[k] = toi.get(k, 0) + _sec(s.get("duration"))
    if not last:
        return []
    gmax = max(last.values())
    if gmax < 20 * 60:
        return []
    out = []
    for k, t in last.items():
        if gmax - t >= min_gap:
            out.append({"name": who[k], "team": k[0], "key": k[1], "last_min": t // 60, "toi_min": toi[k] // 60,
                        "game_min": gmax // 60, "game_id": game["id"], "state": game["state"]})
    return out


def transcript_results(path=None):
    """Newest Flaim get_roster(team 5) and get_free_agents(G) results in the session transcript."""
    files = [path] if path else sorted(glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl")),
                                       key=os.path.getmtime, reverse=True)
    for f in files:
        uses, roster, goalies = {}, None, None
        for line in open(f, encoding="utf-8"):
            try:
                o = json.loads(line)
            except ValueError:
                continue
            msg = o.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, list):
                continue
            for x in content:
                if x.get("type") == "tool_use" and "Flaim" in x.get("name", ""):
                    uses[x["id"]] = (x["name"], x.get("input", {}))
                elif x.get("type") == "tool_result" and x.get("tool_use_id") in uses:
                    name, inp = uses[x["tool_use_id"]]
                    c = x.get("content")
                    if isinstance(c, list):
                        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
                    try:
                        data = json.loads(c)
                    except (TypeError, ValueError):
                        continue
                    if name.endswith("get_roster") and str(inp.get("team_id")) == "5":
                        roster = data
                    elif name.endswith("get_free_agents") and str(inp.get("position", "")).upper() == "G":
                        goalies = data
        if roster or goalies:
            return roster, goalies
    return None, None


def load(path):
    if not path:
        return None
    s = open(path, encoding="utf-8").read()
    return json.loads(s)


# ---------------- scoring (league rules) ----------------
def fpts(stats, is_goalie):
    s = stats or {}
    g = lambda k: float(s.get(k) or 0)
    if is_goalie:
        return 4 * g("W") - 2 * g("GA") + 0.2 * g("SV") + 3 * g("SO") + 1 * g("OTL")
    return 2 * g("G") + g("A") + 0.5 * g("PPP") + 0.5 * g("SHP") + 0.1 * g("SOG") + 0.1 * g("HIT") + 0.5 * g("BLK")


def player_row(p):
    is_g = p.get("position") == "G"
    st = p.get("stats") or {}
    gp = int(st.get("GP") or 0)
    pts = p.get("seasonPoints")
    if pts is None:
        pts = fpts(st, is_g)
    ppg = round(pts / gp, 2) if gp else None
    return {"name": p.get("name"), "team": team(p.get("proTeam") or p.get("team")), "pos": p.get("position"),
            "slot": p.get("lineupSlot"), "injury": (p.get("injuryStatus") or "Active"), "gp": gp,
            "gs": int(st.get("GS") or 0), "pts": round(pts, 1), "ppg": ppg, "goalie": is_g}


def fmt(r):
    if r["ppg"] is None:
        return f"{r['name']} ({r['team']}, no games yet)"
    extra = f", {r['gs']} start{'s' if r['gs'] != 1 else ''}" if r["goalie"] else ""
    return f"{r['name']} ({r['team']}, {r['ppg']:.2f} pts/gm over {r['gp']} GP{extra})"


# ---------------- commands ----------------
def waves(games, gap_h=2.5):
    """Group games into waves: a new wave starts when a game starts > gap_h after the current wave's first game."""
    out = []
    for g in games:
        if not out or (g["start"] - out[-1][0]["start"]).total_seconds() > gap_h * 3600:
            out.append([g])
        else:
            out[-1].append(g)
    return out


def cmd_plan(a):
    date = a.date or today()
    games = nhl_games(date)
    res = {"date": date, "games": len(games), "runs": []}

    def add(kind, run, first, gs):
        res["runs"].append({"kind": kind, "run_at": run.strftime("%Y-%m-%dT%H:%M:00") + "[America/Toronto]",
                            "first_puck": first.strftime("%H:%M"),
                            "games": [f"{g['away']}@{g['home']} {g['start']:%H:%M}" for g in gs]})

    for w in waves(games):
        add("early", w[0]["start"] - dt.timedelta(minutes=90), w[0]["start"], w)
    # final runs: 25 min before each cluster of start times (starts within 25 min of the cluster's first).
    # Daily Faceoff history (Nov 8-28, 302 starters): a third were only confirmed 20-30 min before puck,
    # including 29 of 40 afternoon starters, so the 90-minute run alone misses them.
    for c in waves(games, gap_h=25 / 60):
        add("final", c[0]["start"] - dt.timedelta(minutes=25), c[0]["start"], c)
    if games:
        # wrap run: catch players who left a game early, while there is still time to react tomorrow.
        last = games[-1]["start"]
        wrap = last + dt.timedelta(hours=2, minutes=40)
        cap = last.replace(hour=23, minute=50)
        if wrap > cap:
            wrap = cap
        if wrap - last >= dt.timedelta(hours=1, minutes=30):
            add("wrap", wrap, games[0]["start"], [g for g in games if g["start"] < wrap])
    res["runs"].sort(key=lambda r: r["run_at"])
    print(json.dumps(res, indent=1))


def pickup_deadline(games, now):
    """(can a player added now play today?, the day's first puck drop). ESPN locks adds and drops at the first scheduled
    game of the day; a later add only joins the team the next day (support.espn.com 360000088011; seen 2027-01-01)."""
    first = min((g["start"] for g in games), default=None)
    return first is None or now < first, first


PLAN_STATE = "/mnt/project-files/fantasy-model/gm_plan/state.json"


def plan_moves(date, rostered, now, games, path=PLAN_STATE):
    """The weekly GM plan's moves still to make: (due today and in time, everything open). ([], None) without a plan."""
    try:
        moves = [m for m in json.load(open(path))["moves"] if m["add"] not in rostered]
    except (OSError, ValueError, KeyError):
        return [], None
    in_time, _ = pickup_deadline(games, now)
    return [m for m in moves if m["day"] <= date and in_time and not (m.get("small") and m["day"] < date)], moves


def cmd_check(a):
    date = a.date or today()
    now = dt.datetime.now(TZ)
    if a.roster or a.goalies:
        roster_raw, fa_raw = load(a.roster), load(a.goalies)
    else:
        roster_raw, fa_raw = transcript_results(a.transcript)
    if not roster_raw:
        print("ACTION_NEEDED: no\nERROR: no ESPN roster found (call Flaim get_roster team_id 5 first)")
        sys.exit(2)
    roster = [player_row(p) for p in roster_raw["data"]["roster"]]
    fa = [player_row(p) for p in ((fa_raw or {}).get("data", {}).get("freeAgents") or [])]

    games = nhl_games(date)
    upcoming = [g for g in games if g["start"] > now or a.all_games]
    playing = {}
    for g in upcoming:
        playing[g["away"]] = g
        playing[g["home"]] = g
    errors, used = [], []
    df = safe(dailyfaceoff, date, errors=errors, label="Daily Faceoff starting goalies")
    df_date, starters = df if df else (None, {})
    if df:
        used.append("Daily Faceoff goalies")
    # ESPN probables: a second, independent starter source. Fills gaps and upgrades to Confirmed
    # when ESPN has confirmation first; disagreements between confirmed sources are reported.
    disagree = []
    ep = safe(espn_probables, date, errors=errors, label="ESPN probable goalies") or {}
    if ep:
        used.append("ESPN probables")
    for t, e in ep.items():
        s = starters.get(t)
        e_conf = (e["status"] or "").lower() == "confirmed"
        if not s or not s.get("goalie"):
            starters[t] = {"goalie": e["goalie"], "status": "Confirmed" if e_conf else "Unconfirmed",
                           "detail": "", "source": None, "updated": None, "slug": (s or {}).get("slug"), "by": "ESPN"}
            continue
        same = norm(e["goalie"]).split()[-1:] == norm(s["goalie"]).split()[-1:]
        if s["status"] != "Confirmed" and e_conf:
            if not same:
                disagree.append(f"{t}: ESPN has {e['goalie']} confirmed, Daily Faceoff projects {s['goalie']} ({s['status']}).")
            s.update(goalie=e["goalie"], status="Confirmed", by="ESPN")
        elif s["status"] == "Confirmed" and e_conf and not same:
            disagree.append(f"{t}: Daily Faceoff confirms {s['goalie']}, ESPN confirms {e['goalie']}. Check before lock.")
    if not starters:
        print("ACTION_NEEDED: no\nERROR: no starting-goalie source reachable: " + "; ".join(errors))
        sys.exit(3)

    actions, notes = [], []

    def start_of(r):
        g = playing.get(r["team"])
        return g["start"].strftime("%-I:%M %p") if g else None

    def df_for(r):
        s = starters.get(r["team"])
        if not s:
            return None, "no starting-goalie entry (Daily Faceoff or ESPN)"
        mine = norm(s["goalie"]) == norm(r["name"]) or norm(s["goalie"]).split()[-1:] == norm(r["name"]).split()[-1:]
        return mine, s

    # ---- my goalies ----
    my_g = [r for r in roster if r["goalie"]]
    active_g = [r for r in my_g if r["slot"] not in ("Bench", "IR")]
    bench_g = [r for r in my_g if r["slot"] == "Bench"]
    starting_bench = []
    for r in my_g:
        if r["team"] not in playing:
            if r in active_g:
                notes.append(f"{fmt(r)} is in a G slot but {r['team']} has no game left today.")
            continue
        mine, s = df_for(r)
        when = start_of(r)
        if mine is None:
            notes.append(f"{fmt(r)}: {s}; starter unknown for {when} game.")
            continue
        st = s["status"]
        if mine and r in bench_g and st in ("Confirmed", "Likely"):
            starting_bench.append(r)
        if not mine and r in active_g:
            line = f"{fmt(r)} is in a G slot, but {s['by']} has {s['goalie']} starting for {r['team']} ({st}, {when})."
            notes.append(line + ("" if st in ("Confirmed", "Likely") else " Not confirmed yet."))
        elif mine and r in active_g:
            notes.append(f"{fmt(r)} starts at {when} ({st}).")
    idle_active = [r for r in active_g if r["team"] not in playing or
                   (df_for(r)[0] is False and starters[r["team"]]["status"] in ("Confirmed", "Likely"))]
    for r in starting_bench:
        s = starters[r["team"]]
        msg = f"Bench goalie {fmt(r)} is {s['status'].lower()} to start at {start_of(r)}."
        if idle_active:
            msg += " Swap him in for " + " or ".join(x["name"] for x in idle_active) + "."
            actions.append(msg)
        else:
            notes.append(msg + " Both G slots already have starters.")

    # ---- free-agent goalies starting today ----
    fa_by = {}
    for r in fa:
        fa_by.setdefault(norm(r["name"]).split()[-1] + "|" + r["team"], r)
    my_worst = min((r for r in my_g if r["ppg"] is not None and r["gs"] >= 5), key=lambda r: r["ppg"], default=None)
    open_slots = max(0, 2 - sum(1 for r in active_g if r not in idle_active) - len([x for x in starting_bench]))
    fa_flags = []
    for t, s in starters.items():
        if t not in playing or not s["goalie"]:
            continue
        r = fa_by.get(norm(s["goalie"]).split()[-1] + "|" + t)
        if not r:
            continue
        good = r["ppg"] is not None and r["gs"] >= 5 and (my_worst is None or r["ppg"] > my_worst["ppg"])
        # long-term upgrade only if he also carries the volume (starts) of the goalie he replaces
        lasting = good and (my_worst is None or r["gs"] >= 0.7 * my_worst["gs"])
        fa_flags.append((r, s, good, lasting))
    fa_flags.sort(key=lambda x: -(x[0]["ppg"] or -99))
    in_time, first_puck = pickup_deadline(games, now)
    if not in_time and fa_flags:
        notes.append(f"Pickups made now only count from tomorrow: today's first game started at {first_puck:%-I:%M %p}. Don't suggest an add for tonight.")
        fa_flags = []
    by = f" Add him before {first_puck:%-I:%M %p}, when the day's first game starts; after that he only counts from tomorrow." if first_puck else ""
    seen = set()
    if a.state and os.path.exists(a.state):
        try:
            seen = set(json.load(open(a.state)).get("early_exit", []))
        except (ValueError, OSError):
            pass
    new_seen = []
    due, planned = plan_moves(date, {r["name"] for r in roster}, now, games, a.plan or PLAN_STATE)
    main = [m for m in due if not m.get("small")]
    keys = [f"plan|{date}|{m['add']}" for m in main]
    if main and set(keys) <= seen:      # one reminder a day is enough
        notes.append("Weekly plan moves still open: " + "; ".join(f"{m['add']} for {m['drop']}" for m in main) + " (already alerted).")
    elif main:
        new_seen += keys
        actions.append(f"Weekly plan, before {first_puck:%-I:%M %p} (the day's first game): " if first_puck else "Weekly plan, today: ")
        actions[-1] += "; ".join(f"add {m['add']}, drop {m['drop']} ({m['worth']:+.1f} points {m['span']})" for m in main) + "."
        both = [m["drop"].split(" ", 1)[-1] for m in main if any(m["drop"] in x for x in actions[:-1])]
        if both:
            actions[-1] += f" Once that's done, ignore the other tip here about {' and '.join(both)}."
    if planned is not None and fa_flags:
        # One plan: an alert never offers an add that isn't in it. A confirmed starter it doesn't use is only a note.
        sure = [r for r, s, good, _ in fa_flags if s["status"] == "Confirmed" and good and r["name"] not in {m["add"] for m in planned}]
        if sure and open_slots:
            notes.append("Confirmed free-agent goalies the weekly plan doesn't use: " + ", ".join(fmt(r) for r in sure[:3]) + ". No add needed.")
        fa_flags = []
    for r, s, good, lasting in fa_flags:
        when = start_of(r)
        if s["status"] != "Confirmed":
            if good:
                notes.append(f"Free agent {fmt(r)} is {s['status'].lower() if s['status'] != 'Unconfirmed' else 'projected but NOT confirmed'} to start at {when}.")
            continue
        if lasting and my_worst:
            actions.append(f"Free agent {fmt(r)} is **confirmed** to start at {when} and is a better goalie this season than your weakest, "
                           f"{fmt(my_worst)}. Add {r['name']}, drop {my_worst['name']}.{by}")
        elif lasting:
            actions.append(f"Free agent {fmt(r)} is **confirmed** to start at {when}. Worth adding.{by}")
        elif open_slots and r["ppg"] is not None and r["ppg"] >= STREAM_MIN and r["gs"] >= 3:
            why = (f" He averages more per game than {my_worst['name']} ({my_worst['ppg']:.2f}) but has far fewer starts "
                   f"({r['gs']} vs {my_worst['gs']}), so treat it as a one-night stream, not a long-term swap." if good and my_worst
                   else " Treat it as a one-night stream.")
            actions.append(f"You have {open_slots} G slot{'s' if open_slots > 1 else ''} with no starter today. Free agent {fmt(r)} is "
                           f"**confirmed** to start at {when}.{why} Only if you have an add to spare and a low-value bench spot to drop.{by}")

    # ---- injuries in active slots ----
    for r in roster:
        if r["slot"] in ("Bench", "IR") or r["goalie"]:
            continue
        inj = r["injury"].upper()
        if inj in ACTIVE_BAD and r["team"] in playing:
            g = playing.get(r["team"])
            plays = f"{r['team']} plays at {start_of(r)}" if g else f"{r['team']} has no game left today"
            bench_ok = [b for b in roster if b["slot"] == "Bench" and not b["goalie"] and b["injury"].upper() not in ACTIVE_BAD
                        and b["team"] in playing and (b["pos"] == "D") == (r["pos"] == "D")]
            sub = ""
            if bench_ok and g:
                best = max(bench_ok, key=lambda b: b["ppg"] or 0)
                sub = f" Healthy bench option who plays today: {fmt(best)}."
            line = f"{fmt(r)} is **{r['injury']}** in an active slot; {plays}.{sub}"
            (actions if (inj != "DAY-TO-DAY" and g) else notes).append(
                line + (" Day-to-day players often play: check news before game time." if inj == "DAY-TO-DAY" else ""))
    ir = [r for r in roster if r["slot"] == "IR" and r["injury"].upper() == "ACTIVE"]
    for r in ir:
        actions.append(f"{fmt(r)} is on your IR slot but ESPN lists him healthy. Move him back to the lineup.")
    flagged = {r["name"] for r in roster if r["injury"].upper() in ACTIVE_BAD}

    def bench_sub(r):
        ok = [b for b in roster if b["slot"] == "Bench" and not b["goalie"] and b["injury"].upper() not in ACTIVE_BAD
              and b["team"] in playing and (b["pos"] == "D") == (r["pos"] == "D") and b["name"] not in scratched]
        if not ok:
            return ""
        return f" Healthy bench option who plays today: {fmt(max(ok, key=lambda b: b['ppg'] or 0))}."

    # ---- late scratches: Daily Faceoff team lines (beat reporters at morning skate / warmups) + ESPN injury news ----
    scratched = set()
    news = safe(espn_injury_news, errors=errors, label="ESPN injury news") or {}
    if news:
        used.append("ESPN injury news")
    lines_cache = {}

    def lines_for(t):
        if t not in lines_cache:
            slug = (starters.get(t) or {}).get("slug")
            lines_cache[t] = safe(dfo_lines, slug, errors=errors, label=f"Daily Faceoff lines {t}") if slug else None
        return lines_cache[t]

    fresh_after = now - dt.timedelta(hours=12)  # older lines are usually from the previous game
    scratch_items = []  # (player row, reason, certain)
    for r in roster:
        if r["slot"] == "IR" or r["goalie"] or r["team"] not in playing or r["name"] in flagged:
            continue
        out_why, gtd_why = None, None
        n = news.get(norm(r["name"]))
        if n and n["date"] and n["date"] >= now - dt.timedelta(hours=36):
            if OUT_WORDS.search(n["short"]):
                out_why = f"ESPN injury news ({n['date'].astimezone(TZ):%a %-I:%M %p}): \"{n['short']}\""
            elif GTD_WORDS.search(n["short"]):
                gtd_why = f"ESPN injury news: \"{n['short']}\""
        L = lines_for(r["team"])
        if L and not out_why:
            k = norm(r["name"])
            p = L["players"].get(k) or next((v for kk, v in L["players"].items()
                                             if kk.split()[-1:] == k.split()[-1:]), None)
            fresh = L["updated"] and L["updated"] >= fresh_after
            when = f"{L['updated'].astimezone(TZ):%-I:%M %p}" if L["updated"] else "?"
            src = f"Daily Faceoff lines via {L['source'] or 'team reporter'}, updated {when}"
            if p and ("ir" in p["groups"] or (p["injury"] or "").lower() in ("ir", "out", "ltir", "suspended")):
                out_why = f"{src}: listed {p['injury'] or 'IR'}"
            elif fresh and not (p and p["groups"] & {"f1", "f2", "f3", "f4", "d1", "d2", "d3"}):
                out_why = f"not in today's lines ({src})"
            elif p and p["gtd"]:
                gtd_why = f"game-time decision ({src})"
        if out_why:
            scratched.add(r["name"])
            scratch_items.append((r, out_why, True))
        elif gtd_why:
            scratch_items.append((r, gtd_why, False))
    if any(lines_cache.values()):
        used.append("Daily Faceoff team lines")
    for r, why, certain in scratch_items:
        active = r["slot"] not in ("Bench", "IR")
        if certain and active:
            actions.append(f"{fmt(r)} looks **out tonight** ({r['team']} at {start_of(r)}): {why}. "
                           f"ESPN still shows him {r['injury']}.{bench_sub(r)}")
        elif active:
            notes.append(f"{fmt(r)} is a possible scratch ({r['team']} at {start_of(r)}): {why}.")

    # ---- in-game: my players who left a game early (today's started games and yesterday's) ----
    mine_by = {(r["team"], norm(r["name"])): r for r in roster}
    mine_last = {}
    for r in roster:
        mine_last.setdefault((r["team"], norm(r["name"]).split()[-1]), r)
    started = []
    for d in (date, (dt.date.fromisoformat(date) - dt.timedelta(days=1)).isoformat()):
        started += safe(nhl_finished_or_live, d, errors=errors, label=f"NHL scores {d}") or []
    my_teams = {r["team"] for r in roster if r["slot"] != "IR"}
    exits_checked = 0
    for g in started:
        if not ({g["away"], g["home"]} & my_teams):
            continue
        ex = safe(early_exits, g, errors=errors, label=f"NHL shift chart {g['id']}")
        if ex is None:
            continue
        exits_checked += 1
        hits = {}
        for e in ex:
            r = mine_by.get((e["team"], e["key"])) or mine_last.get((e["team"], e["key"].split()[-1]))
            if r and r["slot"] != "IR":
                hits[r["name"]] = (r, e)
        # ESPN injury entries updated after puck drop are the fastest in-game signal
        for r in roster:
            n = news.get(norm(r["name"]))
            if (r["slot"] != "IR" and r["team"] in (g["away"], g["home"]) and n and n["date"]
                    and g["start"] <= n["date"] <= g["start"] + dt.timedelta(hours=4) and r["name"] not in hits):
                hits[r["name"]] = (r, None)
        for r, e in hits.values():
            n = news.get(norm(r["name"]))
            espn_now = n and n["date"] and g["start"] <= n["date"] <= g["start"] + dt.timedelta(hours=4)
            gap = (e["game_min"] - e["last_min"]) if e else 0
            if e and gap < 15 and not espn_now:
                continue  # short gaps alone are normal (penalties, late-game benching)
            key = f"{g['id']}|{r['name']}"
            live = g["state"] in ("LIVE", "CRIT")
            opp = g["home"] if r["team"] == g["away"] else g["away"]
            parts = []
            if e:
                parts.append(f"{'has not taken a shift since' if live else 'took his last shift at'} minute "
                             f"{e['last_min']} of {e['game_min']} charted vs {opp} ({e['toi_min']} min TOI"
                             f"{', game in progress' if live else ''})")
            if espn_now:
                parts.append(f"ESPN changed his injury status to {n['status']} at {n['date'].astimezone(TZ):%-I:%M %p}"
                             + (f" (\"{n['short']}\")" if n["short"] and n["short"].lower() != (n["status"] or "").lower() else ""))
            if not e and not espn_now:
                continue
            msg = (f"{fmt(r)} " + "; ".join(parts) + ". Possible injury, misconduct or benching: "
                   "check news and set your next lineup around it.")
            if key in seen:
                notes.append(msg + " (already alerted)")
            else:
                actions.append(msg)
                new_seen.append(key)
    if exits_checked:
        used.append("NHL shift charts")
    if a.state and new_seen:
        os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
        json.dump({"early_exit": sorted(seen | set(new_seen))[-200:]}, open(a.state, "w"), indent=1)
    for x in disagree:
        notes.append("Starter sources disagree: " + x)

    first = upcoming[0]["start"].strftime("%-I:%M %p") if upcoming else None
    head = (f"**Game-day check, {dt.date.fromisoformat(date):%a %b %-d}** "
            f"({len(upcoming)} game{'s' if len(upcoming) != 1 else ''} left today"
            + (f", first at {first} Toronto)" if first else ")"))
    body = [head, ""]
    if actions:
        body += ["**Do now in ESPN**"] + [f"- {x}" for x in actions] + [""]
    if notes:
        body += ["**Worth knowing**"] + [f"- {x}" for x in notes] + [""]
    unconf = [t for t in playing if starters.get(t, {}).get("status") != "Confirmed"]
    body.append(f"Starters: {len(playing) - len(unconf)} of {len(playing)} teams confirmed. "
                f"Sources: {', '.join(used) or 'none'}. Stats: ESPN season totals under league scoring. "
                "Remember the 7-adds-per-matchup limit.")
    if errors:
        body.append("Unavailable this run: " + "; ".join(errors))
    text = "\n".join(body)
    out = {"date": date, "action_needed": bool(actions), "actions": actions, "notes": notes,
           "games_left": len(upcoming), "unconfirmed_teams": sorted(unconf), "df_date": df_date,
           "sources": used, "errors": errors}
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "alert.md"), "w").write(text + "\n")
        json.dump(out, open(os.path.join(a.out, "alert.json"), "w"), indent=1)
    print(f"ACTION_NEEDED: {'yes' if actions else 'no'}")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan"); p.add_argument("--date")
    c = sp.add_parser("check")
    c.add_argument("--date"); c.add_argument("--roster"); c.add_argument("--goalies")
    c.add_argument("--transcript"); c.add_argument("--out")
    c.add_argument("--state", help="JSON file remembering early-exit alerts already sent")
    c.add_argument("--all-games", action="store_true", help="include games already started")
    c.add_argument("--plan", help="the weekly plan's state file (default: the shared folder's)")
    a = ap.parse_args()
    {"plan": cmd_plan, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
