"""Build the Styles Farm GM dashboard (dashboard/index.html).

    python dashboard/build.py                # as of today
    python dashboard/build.py --date 2026-11-14

Inputs
  dashboard/espn/roster.json            your ESPN roster (compact or raw Flaim get_roster JSON)
  dashboard/espn/free_agents_*.json     ESPN free agents (raw Flaim get_free_agents JSON, or compact rows)
  NHL game data via the fmodel package (cached in data/), MoneyPuck season summary (xG, PP time)
  Scout reports for the Moves tab via scout.py (last 5 games, Daily Faceoff lines, shooting luck, schedule)

Output
  dashboard/data.json   everything the page shows
  dashboard/index.html  template.html with data.json embedded (self-contained, opens offline)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fmodel.cli import _week_bounds, build_table  # noqa: E402
from fmodel.config import GOALIE_WEIGHTS, SKATER_WEIGHTS  # noqa: E402
from fmodel.players import find, norm  # noqa: E402
from fmodel.schedule import games_in_window  # noqa: E402

ESPN = HERE / "espn"
SK_W = {"G": SKATER_WEIGHTS["goals"], "A": SKATER_WEIGHTS["assists"], "PPP": SKATER_WEIGHTS["ppPoints"],
        "SHP": SKATER_WEIGHTS["shPoints"], "SOG": SKATER_WEIGHTS["shots"], "HIT": SKATER_WEIGHTS["hits"],
        "BLK": SKATER_WEIGHTS["blockedShots"]}
G_W = {"W": GOALIE_WEIGHTS["wins"], "GA": GOALIE_WEIGHTS["goalsAgainst"], "SV": GOALIE_WEIGHTS["saves"],
       "SO": GOALIE_WEIGHTS["shutouts"], "OTL": GOALIE_WEIGHTS["otLosses"]}
TEAM_FIX = {"TB": "TBL", "NJ": "NJD", "SJ": "SJS", "LA": "LAK", "UTAH": "UTA", "WSH": "WSH"}


def kind_of(pos: str) -> str:
    return "G" if pos == "G" else "D" if pos == "D" else "F"


def espn_ppg(stats: dict, pos: str):
    """League-scored season points per game (per start for goalies) from ESPN totals."""
    if not stats:
        return None, 0
    if pos == "G":
        gs = stats.get("GS") or 0
        pts = sum(w * (stats.get(k) or 0) for k, w in G_W.items())
        return (round(pts / gs, 2) if gs else None), int(gs)
    gp = stats.get("GP") or 0
    pts = sum(w * (stats.get(k) or 0) for k, w in SK_W.items())
    return (round(pts / gp, 2) if gp else None), int(gp)


def load_roster() -> list[dict]:
    d = json.loads((ESPN / "roster.json").read_text())
    out = []
    if "data" in d:  # raw Flaim get_roster
        for p in d["data"]["roster"]:
            ppg, gp = espn_ppg(p.get("stats", {}), p["position"])
            out.append(dict(name=p["name"], team=p["proTeam"], pos=p["position"], slot=p["lineupSlot"],
                            injury=p.get("injuryStatus") or "", espn_ppg=ppg, espn_gp=gp, owned=p.get("percentOwned")))
        return out
    for row in d["skaters"]:
        r = dict(zip(d["skater_cols"], row))
        ppg, gp = espn_ppg(r, r["pos"])
        out.append(dict(name=r["name"], team=r["team"], pos=r["pos"], slot=r["slot"], injury=r["injury"],
                        espn_ppg=ppg, espn_gp=gp))
    for row in d["goalies"]:
        r = dict(zip(d["goalie_cols"], row))
        ppg, gp = espn_ppg(r, "G")
        out.append(dict(name=r["name"], team=r["team"], pos="G", slot=r["slot"], injury=r["injury"],
                        espn_ppg=ppg, espn_gp=gp))
    return out


def load_matchup() -> dict | None:
    d = json.loads((ESPN / "roster.json").read_text())
    return d.get("matchup")


import fresh  # noqa: E402  pull times from espn/pulls.json, availability cross-check, 24 h Add gate


def fa_files() -> list[Path]:
    """Free-agent pulls: the main pull (top 100 by ownership) and, only when pulls.json says they were pulled
    with it, the per-position pages (100 each at C, LW, RW, D; 50+ G) that reach players outside the top 100.
    File times are never used: copying the folder resets them (how days-old pages slipped in before 12-09)."""
    main = sorted(ESPN.glob("free_agents_*.json"))
    if not main:
        return []
    scan = sorted((ESPN / "scan").glob("fa_*.json")) if fresh.use_scan() else []
    return main + scan


TAKEN_OUT: list[str] = []  # free agents dropped by the availability cross-check in this build


def load_trans() -> list[dict]:
    tx = ESPN / "transactions.json"
    return json.loads(tx.read_text()).get("rows") or [] if tx.exists() else []


def pending_swaps(roster: list[dict]) -> list[tuple[str, str]]:
    """(add, drop) for your moves ESPN has accepted but not shown yet: an add made after the day's first game joins the
    team the next day, and until then get_roster still lists the player he replaces (Will Smith, 2027-01-01)."""
    have, out = {norm(r["name"]) for r in roster}, []
    since = (datetime.now(timezone.utc) - pd.Timedelta(days=3)).isoformat()
    for t in load_trans():
        if t["team"].strip() == "Styles Farm" and t["ts"] >= since and len(t["add"]) == len(t["drop"]) == 1:
            if norm(t["add"][0]) not in have and norm(t["drop"][0]) in have:
                out.append((t["add"][0], t["drop"][0]))
    return out


def weekly_plan(mine, fas, league, sched, old: dict | None) -> dict | None:
    """The weekly GM plan (gm_plan.py). If it can't be made, the last one stays, marked old."""
    try:
        import gm_plan
        import week
        m = load_matchup() or {}
        now = datetime.now(gm_plan.TZ)
        monday = pd.Timestamp(now.date()) - pd.Timedelta(days=now.weekday())
        return gm_plan.page(mine, fas, league, sched, m, load_trans(), week._adds_used(load_trans(), monday) or 0, now)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("Weekly plan not updated:", e, file=sys.stderr)
        return old and dict(old, stale=True)


def load_free_agents(only: set[str] | None = None) -> list[dict]:
    """ESPN's free agents. only: these names instead, even if they are taken (players on their way to your team)."""
    seen, out = set(), []
    taken = {} if only else fresh.taken()
    if only is None:
        TAKEN_OUT.clear()
    for f in fa_files():
        d = json.loads(f.read_text())
        rows = d["data"]["freeAgents"] if isinstance(d, dict) else d
        for p in rows:
            if isinstance(p, dict) and (p.get("acquisitionState") or "free_agent") not in ("free_agent", "waivers"):
                continue  # rostered somewhere in the league
            if isinstance(p, list):  # compact: name, team, pos, injury, gp, season pts, ppg, owned%
                name, team, pos, inj, gp, _pts, ppg, owned = p
                rec = dict(name=name, team=team, pos=pos, injury=inj, espn_ppg=ppg, espn_gp=gp, owned=owned,
                           state="free_agent")
            else:
                ppg, gp = espn_ppg(p.get("stats", {}), p["position"])
                rec = dict(name=p["name"], team=p.get("proTeam") or p.get("team"), pos=p["position"],
                           injury=p.get("injuryStatus") or "", espn_ppg=ppg if ppg is not None else p.get("pointsPerGame"),
                           espn_gp=gp, owned=p.get("percentOwned"), state=p.get("acquisitionState") or "")
            key = norm(rec["name"])
            if key in seen or only and key not in only:
                continue
            if fresh.norm(rec["name"]) in taken:  # claimed after the free-agent pull (league rosters / transactions say so)
                seen.add(key)
                TAKEN_OUT.append(f"{rec['name']} ({taken[fresh.norm(rec['name'])]})")
                continue
            seen.add(key)
            out.append(rec)
    return out


def moneypuck(season_start: int) -> pd.DataFrame | None:
    """Per-player xG and PP time from MoneyPuck's season summary. None if unreachable."""
    url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season_start}/regular/skaters.csv"
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        print("MoneyPuck unavailable:", e, file=sys.stderr)
        return None
    mp = pd.read_csv(io.StringIO(r.text))
    allsit = mp[mp["situation"] == "all"].set_index("playerId")
    pp = mp[mp["situation"] == "5on4"].set_index("playerId")
    out = pd.DataFrame({
        "mp_name": allsit["name"], "mp_team": allsit["team"], "mp_gp": allsit["games_played"],
        "ixg": allsit["I_F_xGoals"], "goals": allsit["I_F_goals"], "icetime": allsit["icetime"],
        "xgf_pct": allsit["onIce_xGoalsPercentage"],
    })
    out["pp_toi_gp"] = (pp["icetime"].reindex(out.index) / 60.0) / out["mp_gp"].clip(lower=1)
    out["ixg60"] = out["ixg"] / (out["icetime"] / 3600.0).clip(lower=1e-9)
    out["g_minus_xg"] = out["goals"] - out["ixg"]
    return out


def num(x, d=2):
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return round(float(x), d)


def player_row(rec: dict, table: pd.DataFrame, mp: pd.DataFrame | None, nxt: pd.Series, today: pd.Series | None = None) -> dict:
    team = TEAM_FIX.get(rec["team"], rec["team"])
    m = find(table, f"{rec['name']} ({team})")
    if m is None:
        m = find(table, rec["name"])
    k = kind_of(rec["pos"])
    if m is not None and (m["kind"] == "G") != (k == "G"):
        m = None
    row = dict(rec, kind=k, team=team, model=m is not None)
    if m is None:
        return row
    row.update(
        model_team=m["team"], pid=int(m["playerId"]), games_today=int(today.get(m["team"], 0)) if today is not None else None, gp=int(m["gp"] or 0), games_week=int(m["games_week"]), games_next=int(nxt.get(m["team"], 0)),
        games_ros=int(m["games_ros"]), proj_week=num(m["proj_week"]), proj_ros=num(m["proj_ros"], 1), flag=m["flag"] or "",
    )
    if k == "G":
        row.update(rate=num(m["proj_fp_start"] * m["share_ros"], 3), proj_fp_start=num(m["proj_fp_start"]),
                   season_fp_start=num(m["fp_per_start_season"]), start_share=num(m["start_share"]),
                   share_week=num(m["share_week"], 3), share_ros=num(m["share_ros"], 3),
                   sv_now=num(m["sv_cur_pct"], 3), sv_true=num(m["sv_proj"], 3),
                   proj_next=num(m["proj_fp_start"] * m["share_ros"] * nxt.get(m["team"], 0)))
    else:
        row.update(rate=num(m["proj_fpg"]), season_fpg=num(m["fpg_season"]), avail=num(m["avail"]),
                   avail_week=num(m["avail_week"], 3), avail_ros=num(m["avail_ros"], 3), dressed_last=bool(m["dressed_last"]),
                   toi=num(m["toi_proj"], 1), toi_change=num(m["toi_change"], 1), sh_z=num(m["sh_z"]),
                   next_opp=m.get("next_opp") or "",
                   proj_next=num(m["proj_fpg"] * m["avail_ros"] * nxt.get(m["team"], 0)))
        if mp is not None and int(m["playerId"]) in mp.index:
            a = mp.loc[int(m["playerId"])]
            row.update(ixg60=num(a["ixg60"]), g_minus_xg=num(a["g_minus_xg"], 1), pp_toi=num(a["pp_toi_gp"]),
                       xgf_pct=num(a["xgf_pct"] * 100, 1))
    return row


def pull_dates() -> dict:
    """When each ESPN input was really pulled (espn/pulls.json; None when unknown, never a file time)."""
    return fresh.check()["pulled"]


PAGES_REPO = "https://github.com/catchymangos/styles-farm-gm-desk"
# On-demand "Refresh lineup" scheduled task the page's button fires (Claude Code Remote fire_trigger).
REFRESH_TRIGGER = (HERE / "refresh_trigger.txt").read_text().strip() if (HERE / "refresh_trigger.txt").exists() else None


def write_page(data: dict) -> None:
    """data.json, index.html (artifact) and site/index.html (GitHub Pages) from one data dict."""
    data["refresh_trigger"] = REFRESH_TRIGGER
    (HERE / "data.json").write_text(json.dumps(data, indent=1, default=lambda o: None))
    html = (HERE / "template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, default=lambda o: None).replace("</", "<\\/"))
    (HERE / "index.html").write_text(html)
    # Standalone copy for GitHub Pages (catchymangos/styles-farm-gm-desk): the Claude artifact host adds the
    # document skeleton itself, a plain web host does not.
    (HERE / "site").mkdir(exist_ok=True)
    (HERE / "site" / "index.html").write_text(
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<meta name="robots" content="noindex,nofollow">\n</head>\n<body style="margin:0">\n' + html + '\n</body>\n</html>\n')


ESPN_FIELDS = ("team", "pos", "slot", "injury", "espn_ppg", "espn_gp", "owned")


def starts_view(mine: list[dict]) -> dict | None:
    """Projected goalie starters and skater counts for this week and next; None if the NHL schedule is unreachable."""
    try:
        import starts
        return starts.build(mine)
    except Exception as e:  # noqa: BLE001
        print("Goalie starts view unavailable:", e, file=sys.stderr)
        return None


def paper_team(day: str, mine: list[dict], fas: list[dict], sched: pd.DataFrame | None = None) -> None:
    """Shadow mode for the add planner (shadow.py). Never shown on the page; a failure never stops a build."""
    try:
        import lineup as lu
        import shadow
        kept = shadow.STATE.parent / "sched.csv"
        if sched is not None:
            kept.parent.mkdir(exist_ok=True)
            sched[sched["date"] >= pd.Timestamp(day)][["team", "date", "opp", "home"]].to_csv(kept, index=False)
        elif not kept.exists():
            return
        errors: list[str] = []
        games, starters = lu.live_sources(day, errors, [])
        now = datetime.now(timezone.utc)
        started = {t for g in games if g["start"] <= now for t in (g["home"], g["away"])}
        taken = fresh.taken()
        claimed = {r["name"] for r in fas if fresh.norm(r["name"]) in taken}
        entry = shadow.run(mine, [r for r in fas if r["name"] not in claimed], pd.read_csv(kept, parse_dates=["date"]), day, starters, started, taken)
        print(f"Paper team: {len(entry['moves'])} moves today, {entry['adds_used']} adds this week (shadow only)")
    except Exception as e:  # noqa: BLE001
        print("Paper team not updated:", e, file=sys.stderr)


def ROOT_STORE() -> Path:
    import shadow
    return shadow.STORE


def lineup_only(a) -> None:
    """Intraday refresh (game-day checks and the page's Refresh button). Keeps the last full build's model
    numbers and free-agent pull; swaps in the fresh ESPN roster (slots, injuries, adds/drops), the matchup
    score if roster.json has one, and rebuilds Today's lineup from live sources. Only a player new to the
    roster since that build needs the NHL model table (slower, ~3 min cold)."""
    print("New ESPN pulls stamped:", ", ".join(fresh.autostamp()) or "none")
    data = json.loads((HERE / "data.json").read_text())
    old = {norm(r["name"]): r for r in data["mine"] + (data.get("incoming") or [])}
    espn_roster = load_roster()
    new = [r for r in espn_roster if norm(r["name"]) not in old]
    rows = {}
    if new:
        as_of = pd.Timestamp(a.date)
        table, ctx = build_table(as_of, a.refresh)
        nxt = games_in_window(ctx["sched"], ctx["week_end"], ctx["week_end"] + pd.Timedelta(days=7))
        today = games_in_window(ctx["sched"], as_of.normalize(), as_of.normalize() + pd.Timedelta(days=1))
        season_start = as_of.year if as_of.month >= 9 else as_of.year - 1
        mp = moneypuck(season_start)
        rows = {norm(r["name"]): player_row(r, table, mp, nxt, today) for r in new}
    mine = []
    for r in espn_roster:
        k = norm(r["name"])
        if k in old:
            row = dict(old[k])
            row.update({f: r.get(f) for f in ESPN_FIELDS if f in r})
            row["team"] = TEAM_FIX.get(row["team"], row["team"])
        else:
            row = rows[k]
        mine.append(row)
    names = {norm(r["name"]) for r in mine}
    data["free_agents"] = [r for r in data["free_agents"] if norm(r["name"]) not in names]
    # Availability recheck on every refresh: if anyone the page offers as an Add has been claimed since the
    # free-agent pull, the plan, search calls and stream picks are stale, so rebuild them in full.
    taken = fresh.taken()
    fn = fresh.norm
    offered = {fn(r["name"]) for r in data["free_agents"]}
    S = data.get("search") or {}
    offered |= {fn(st.get("add") or "") for st in S.get("plan") or [] if isinstance(st, dict)}
    for n in ((S.get("meta") or {}).get("nightly") or {}).get("nights") or []:
        if n.get("add"):
            offered.add(fn(n["add"]))
    offered |= {fn(m.get("add") or "") for m in (data.get("week") or {}).get("plan") or []}
    mine_names = {fn(r["name"]) for r in mine}
    plan, sched_file = data.get("plan"), ROOT_STORE() / "shadow" / "sched.csv"
    offered |= {fn(m["add"]) for m in (plan or {}).get("moves") or []} - mine_names
    gone = sorted(k for k in offered if k and k in taken)
    if gone:
        print(f"Availability changed since the free-agent pull ({', '.join(gone)}): running the full build.")
        return True
    data["fresh"] = fresh.check()
    if plan and data["fresh"]["adds_ok"] and sched_file.exists():
        # Mark what he has done and move what is overdue. New or different moves need the full build, so every screen agrees.
        have = {norm(r["name"]) for r in mine}
        coming = [r for r in data.get("incoming") or [] if norm(r["name"]) not in have and norm(r.get("replaces")) in have]
        swaps = pending_swaps(mine)
        if {norm(a) for a, _ in swaps} != {norm(r["name"]) for r in coming}:
            print("A new add joins tomorrow: running the full build.")
            return True
        out = {norm(r["replaces"]) for r in coming}
        league = {}
        for r in S.get("league") or []:
            league.setdefault(r["owner"], []).append(r)
        new_plan = weekly_plan([r for r in mine if norm(r["name"]) not in out] + coming, data["free_agents"], league,
                               pd.read_csv(sched_file, parse_dates=["date"]), plan)
        pair = lambda p: {(m["add"], m["drop"]) for m in p["moves"]}
        if pair(new_plan) - pair(plan):
            print("The weekly plan changed: running the full build.")
            return True
        data["plan"], data["incoming"] = new_plan, coming
    data["mine"] = mine
    m = load_matchup()
    if m:
        data["matchup"] = m
    try:
        import lineup as lu
        data["lineup"] = lu.build(mine)
    except Exception as e:  # noqa: BLE001
        print("Lineup advice unavailable (kept the previous one):", e, file=sys.stderr)
    data["starts"] = starts_view(mine) or data.get("starts")
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    data["lineup_refreshed"] = now
    data["roster_pulled"] = data["fresh"]["pulled"]["roster"]
    write_page(data)
    if data["fresh"]["adds_ok"]:
        paper_team(a.date, mine, data["free_agents"])
    dropped = sorted(set(old) - names)
    print(f"Lineup refresh: {len(mine)} rostered ({len(new)} new: {', '.join(r['name'] for r in new) or 'none'}; "
          f"gone: {', '.join(old[k]['name'] for k in dropped) or 'none'}); matchup {'updated' if m else 'kept'}; "
          f"moves still use the free-agent pull from {data.get('espn_pulled')}")
    if not data["fresh"]["adds_ok"]:
        print("ADDS BLOCKED:", " ".join(data["fresh"]["problems"]))
    if not a.no_pages:
        print(push_pages(f"{a.date} lineup refresh"))
    return False


def push_pages(as_of: str) -> str:
    """Copy site/index.html into the GitHub Pages repo and push it. Never raises: returns what happened."""
    import shutil
    import subprocess
    home = Path.home()
    repo = next((d for d in (Path("/home/user/styles-farm-gm-desk"), home / "styles-farm-gm-desk") if (d / ".git").exists()), None)
    try:
        if repo is None:
            repo = home / "styles-farm-gm-desk"
            subprocess.run(["git", "clone", "--depth", "1", PAGES_REPO, str(repo)], check=True, capture_output=True, text=True, timeout=600)
        git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True, timeout=300)
        # Session clones sit on a claude/* working branch, so build the commit on top of origin/main and
        # push that commit to main explicitly (a plain "push origin main" sends a stale local main and fails).
        git("fetch", "origin", "main")
        git("checkout", "-q", "-B", "pages-publish", "origin/main")
        shutil.copy(HERE / "site" / "index.html", repo / "index.html")
        if not git("status", "--porcelain", "index.html").stdout.strip():
            return "GitHub Pages: no change"
        git("add", "index.html")
        git("-c", "user.name=Claude", "-c", "user.email=noreply@anthropic.com", "commit", "-q", "-m", f"Daily refresh {as_of}")
        git("-c", "push.negotiate=true", "push", "origin", "HEAD:refs/heads/main")
        return "GitHub Pages: pushed (https://catchymangos.github.io/styles-farm-gm-desk/)"
    except Exception as e:  # noqa: BLE001
        err = getattr(e, "stderr", "") or str(e)
        return f"GitHub Pages: NOT updated ({err.strip()[:300]}). Attach repo catchymangos/styles-farm-gm-desk with push access and rerun with --pages-only."


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="as-of date, default today in Toronto")
    ap.add_argument("--refresh", action="store_true", help="re-download this season's NHL games first")
    ap.add_argument("--no-pages", action="store_true", help="skip pushing the page to GitHub Pages")
    ap.add_argument("--pages-only", action="store_true", help="only push the existing site/index.html to GitHub Pages")
    ap.add_argument("--lineup-only", action="store_true",
                    help="fast intraday refresh: fresh espn/roster.json (+ matchup) and live lineup sources on top of the last full build's data.json")
    a = ap.parse_args(argv)
    if a.date is None:  # Toronto date: evening intraday refreshes run after midnight UTC
        from zoneinfo import ZoneInfo
        a.date = str(datetime.now(ZoneInfo("America/Toronto")).date())
    if a.pages_only:
        print(push_pages(a.date))
        return
    if a.lineup_only and not lineup_only(a):
        return
    print("New ESPN pulls stamped:", ", ".join(fresh.autostamp()) or "none")
    as_of = pd.Timestamp(a.date)
    table, ctx = build_table(as_of, a.refresh)
    week_end = ctx["week_end"]
    nxt = games_in_window(ctx["sched"], week_end, week_end + pd.Timedelta(days=7))
    today = games_in_window(ctx["sched"], as_of.normalize(), as_of.normalize() + pd.Timedelta(days=1))
    season_start = int(str(table["last_date"].max().year if as_of.month >= 9 else as_of.year - 1))
    season_start = as_of.year if as_of.month >= 9 else as_of.year - 1
    mp = moneypuck(season_start)

    mine = [player_row(r, table, mp, nxt, today) for r in load_roster()]
    my_names = {norm(r["name"]) for r in mine}
    fresh_check = fresh.check()
    fas = [player_row(r, table, mp, nxt, today) for r in load_free_agents() if norm(r["name"]) not in my_names]
    # Players already added who join tomorrow: every plan is made with the roster as it will be.
    swaps = pending_swaps(mine)
    incoming = []
    for r in load_free_agents({norm(a) for a, _ in swaps}) if swaps else []:
        d = next(d for a, d in swaps if norm(a) == norm(r["name"]))
        slot = next(x["slot"] for x in mine if norm(x["name"]) == norm(d))
        incoming.append(player_row(r, table, mp, nxt, today) | dict(slot=slot, replaces=d))
    gone = {norm(r["replaces"]) for r in incoming}
    mine_next = [r for r in mine if norm(r["name"]) not in gone] + incoming
    if incoming:
        print("Joining tomorrow:", "; ".join(f"{r['name']} for {r['replaces']}" for r in incoming))
    if TAKEN_OUT:
        print("Left out, no longer available:", "; ".join(TAKEN_OUT))
    if not fresh_check["adds_ok"]:  # hard gate: no Add call from a stale list (Sameer, 12-09: never > 24 h)
        print("ADDS BLOCKED:", " ".join(fresh_check["problems"]), file=sys.stderr)
        fas = []

    try:  # daily lineup advice; live sources may fail, the rest of the page still builds
        import lineup as lu
        day_plan = lu.build(mine)
    except Exception as e:  # noqa: BLE001
        print("Lineup advice unavailable:", e, file=sys.stderr)
        day_plan = None

    teams = {}
    if (ESPN / "league" / "others.json").exists():
        import trades as tr
        teams = tr.load_league(table, mp, nxt, mine_next)

    try:  # scouting evidence for the Moves tab and the player search (last games, role, luck, scoring mix)
        import scout
        everyone = [r for r in mine + incoming + fas + [p for t, rs in teams.items() if t != "Styles Farm" for p in rs] if r.get("model")]
        scout_data = scout.build(mine, fas, table, ctx, as_of, only=everyone)
    except Exception as e:  # noqa: BLE001
        print("Scout reports unavailable:", e, file=sys.stderr)
        scout_data = None

    last = json.loads((HERE / "data.json").read_text()).get("plan") if (HERE / "data.json").exists() else None
    plan = weekly_plan(mine_next, fas, teams, ctx["sched"], last) if fresh_check["adds_ok"] else last and dict(last, stale=True)

    try:  # player search: a recommendation for every player in today's ESPN pull
        import search
        search_data = search.build(mine_next, fas, teams, table, ctx, as_of, pulled=pull_dates(), weekly=(plan or {}).get("moves"))
        for r in incoming:
            search_data["recs"][r["replaces"]] = dict(verdict="Leaving", tone="info", headline=f"{r['name']} takes his spot when ESPN updates your roster tomorrow.",
                                                      why=[], extra=[], side="mine")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("Player search unavailable:", e, file=sys.stderr)
        search_data = None

    try:  # "This week": matchup projection, adds left and a stream plan for the nights left (week.py)
        import week
        # The projection only: the moves come from the weekly plan, so the screens can't disagree.
        week_data = week.build(mine_next, fas, teams, ctx["sched"], week_end, as_of, load_matchup(), load_trans() or None, adds_ok=False)
        if week_data:
            week_data["adds_ok"] = fresh_check["adds_ok"]
            week_data["roster"] = [r["name"] for r in mine + incoming]
            if plan and plan["this"]["gain"]:
                P = week_data["proj"]
                left = P["me_left"] + plan["this"]["gain"]
                now_ = week_data["score"]
                week_data["with_plan"] = dict(me_left=round(left, 1), me_final=round(now_["me"] + left, 1), win=round(week._win(now_["me"], now_["opp"], left, P["opp_left"]), 3))
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("This week block unavailable:", e, file=sys.stderr)
        week_data = None

    try:  # breakout watch: whose role is changing, and why
        from fmodel import breakout
        radar = breakout.view(breakout.watch(table, as_of), mine, fas)
    except Exception as e:  # noqa: BLE001
        print("Breakout watch unavailable:", e, file=sys.stderr)
        radar = None

    data = dict(
        built=datetime.now(timezone.utc).isoformat(timespec="minutes"),
        as_of=str(as_of.date()),
        week_end=str((week_end - pd.Timedelta(days=1)).date()),
        next_week=[str(week_end.date()), str((week_end + pd.Timedelta(days=6)).date())],
        espn_pulled=fresh_check["pulled"]["free_agents"],
        fresh=fresh_check, taken_out=list(TAKEN_OUT),
        xg_source="MoneyPuck season summary" if mp is not None else None,
        matchup=load_matchup(),
        scoring=dict(skaters=SK_W, goalies=G_W),
        mine=mine, free_agents=fas, trades=(search_data or {}).pop("offers", []), lineup=day_plan, scout=scout_data, search=search_data, radar=radar,
        starts=starts_view(mine), week=week_data, plan=plan, incoming=incoming,
    )
    data["lineup_refreshed"] = data["built"]
    write_page(data)
    if fresh_check["adds_ok"]:
        paper_team(a.date, mine, fas, ctx["sched"])
        try:
            import lineup as lu
            import snapshot
            snapshot.save(a.date, mine, fas, teams, scout_data, lu.gd.safe(lu.gd.espn_injury_news))
        except Exception as e:  # noqa: BLE001
            print("Daily snapshot not saved:", e, file=sys.stderr)
    unmatched = [r["name"] for r in mine + fas if not r.get("model")]
    print(f"Built dashboard: {len(mine)} rostered, {len(fas)} free agents; no model data for: {', '.join(unmatched) or 'none'}")
    if not a.no_pages:
        print(push_pages(str(as_of.date())))


if __name__ == "__main__":
    main()
