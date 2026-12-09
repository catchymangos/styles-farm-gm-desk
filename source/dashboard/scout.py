"""Scouting evidence for the players a move could involve (dashboard Moves tab and the add/drop report).

For each candidate (everyone on your roster plus the top free agents at each position) this collects:
  games    the last 5 games (goalies: starts) under league scoring, from the NHL game rows fmodel caches
  form     last 5 / last 10 / season pts per game and ice time, ice time last season
  role     Daily Faceoff line and power-play unit with linemates, MoneyPuck 5-on-4 minutes and team rank
  shoot    shooting % now vs his prior three seasons, expected sh% (MoneyPuck xG per shot) now vs then, goals minus xG
  mix      where his fantasy points come from (G, A, PPP, SHP, SOG, HIT, BLK)
  sched    games left this week and next week with opponents, rest-of-season games
  risk     games played vs team games, ESPN injury status, model availability
A source that fails is listed in `errors` and the rest still builds. Nothing is estimated: missing data is None.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "gameday"))

from fmodel.config import CURRENT_SEASON, DATA_DIR, SKATER_WEIGHTS, prev_season  # noqa: E402
from fmodel.data import load_seasons  # noqa: E402
from fmodel.players import norm  # noqa: E402

PRIOR = [prev_season(CURRENT_SEASON, n) for n in (3, 2, 1)]
MP_DIR = DATA_DIR / "moneypuck"
W = SKATER_WEIGHTS
DFO_SLUG = {
    "ANA": "anaheim-ducks", "BOS": "boston-bruins", "BUF": "buffalo-sabres", "CAR": "carolina-hurricanes",
    "CBJ": "columbus-blue-jackets", "CGY": "calgary-flames", "CHI": "chicago-blackhawks", "COL": "colorado-avalanche",
    "DAL": "dallas-stars", "DET": "detroit-red-wings", "EDM": "edmonton-oilers", "FLA": "florida-panthers",
    "LAK": "los-angeles-kings", "MIN": "minnesota-wild", "MTL": "montreal-canadiens", "NJD": "new-jersey-devils",
    "NSH": "nashville-predators", "NYI": "new-york-islanders", "NYR": "new-york-rangers", "OTT": "ottawa-senators",
    "PHI": "philadelphia-flyers", "PIT": "pittsburgh-penguins", "SEA": "seattle-kraken", "SJS": "san-jose-sharks",
    "STL": "st-louis-blues", "TBL": "tampa-bay-lightning", "TOR": "toronto-maple-leafs", "UTA": "utah-mammoth",
    "VAN": "vancouver-canucks", "VGK": "vegas-golden-knights", "WPG": "winnipeg-jets", "WSH": "washington-capitals",
}
FA_PER_KIND = 15  # free agents per position that get a full report (the moves and their alternatives come from these)


def r2(x, d=2):
    try:
        if x is None or pd.isna(x):
            return None
    except (TypeError, ValueError):
        return None
    return round(float(x), d)


def mmss(sec):
    if sec is None or pd.isna(sec):
        return None
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


# ---------------- sources ----------------
def moneypuck_season(start_year: int, current: bool) -> pd.DataFrame:
    """MoneyPuck season summary (skaters), cached in data/moneypuck/. The current season refreshes after 12 h."""
    MP_DIR.mkdir(parents=True, exist_ok=True)
    p = MP_DIR / f"skaters_{start_year}.csv"
    if p.exists() and not p.read_text(errors="ignore")[:8].startswith("playerId"):
        p.unlink()  # a cached licence page from an earlier blocked request
    if not p.exists() or (current and time.time() - p.stat().st_mtime > 12 * 3600):
        url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{start_year}/regular/skaters.csv"
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        if not r.text.startswith("playerId"):  # MoneyPuck answers some requests with an HTML licence page; never cache it
            raise ValueError(f"MoneyPuck {start_year}: got a web page instead of the CSV")
        p.write_text(r.text)
    return pd.read_csv(p)


def dfo_team(slug: str) -> dict:
    """Daily Faceoff line combinations: player -> {line, pp, pk, mates}, plus when and who reported them."""
    import gameday as gd
    c = gd.next_data(gd.get(f"https://www.dailyfaceoff.com/teams/{slug}/line-combinations"))["combinations"]
    groups: dict[str, list[str]] = {}
    for p in c.get("players") or []:
        groups.setdefault(p.get("groupIdentifier") or "", []).append(p.get("name"))
    out = {}
    for grp, names in groups.items():
        for n in names:
            d = out.setdefault(norm(n), {"line": None, "mates": [], "pp": None, "pk": None, "ir": False})
            if grp[:1] in ("f", "d") and grp[1:].isdigit():
                d["line"] = ("F" if grp[0] == "f" else "D") + grp[1:]
                d["mates"] = [m for m in names if m != n]
            elif grp in ("pp1", "pp2"):
                d["pp"] = grp.upper()
            elif grp in ("pk1", "pk2"):
                d["pk"] = grp.upper()
            elif grp == "ir":
                d["ir"] = True
    return {"players": out, "updated": c.get("updatedAt"), "source": c.get("sourceName")}


# ---------------- per player ----------------
def skater_games(rows: pd.DataFrame, n=5) -> list[dict]:
    out = []
    for _, g in rows.tail(n).iloc[::-1].iterrows():
        out.append(dict(date=str(g["date"].date()), opp=("vs " if g["home"] == "H" else "@ ") + str(g["opp"]),
                        g=int(g["goals"]), a=int(g["assists"]), ppp=int(g["ppPoints"]), sog=int(g["shots"]),
                        hit=None if pd.isna(g["hits"]) else int(g["hits"]),
                        blk=None if pd.isna(g["blockedShots"]) else int(g["blockedShots"]),
                        toi=mmss(g["toi"]), fp=r2(g["fpts"], 1)))
    return out


def goalie_games(rows: pd.DataFrame, n=5) -> list[dict]:
    out = []
    for _, g in rows[rows["gamesStarted"] > 0].tail(n).iloc[::-1].iterrows():
        dec = "W" if g["wins"] else "OTL" if g["otLosses"] else "L"
        sa = int(g["shotsAgainst"])
        out.append(dict(date=str(g["date"].date()), opp=str(g["opp"]), dec=dec, sa=sa, sv=int(g["saves"]),
                        ga=int(g["goalsAgainst"]), svp=r2(g["saves"] / sa, 3) if sa else None,
                        so=bool(g["shutouts"]), fp=r2(g["fpts"], 1)))
    return out


def sched_for(sched: pd.DataFrame, team: str, start, end) -> list[dict]:
    w = sched[(sched["team"] == team) & (sched["date"] >= start) & (sched["date"] < end)].sort_values("date")
    return [dict(date=str(d.date()), opp=("vs " if h else "@ ") + o) for d, o, h in zip(w["date"], w["opp"], w["home"])]


def skater_report(row: dict, sk: pd.DataFrame, mp: dict, lines: dict, ctx: dict, as_of) -> dict:
    pid = row["playerId"]
    cur = sk[(sk["playerId"] == pid) & (sk["season"] == CURRENT_SEASON)].sort_values("date")
    prior = sk[(sk["playerId"] == pid) & (sk["season"].isin(PRIOR))]
    last = sk[(sk["playerId"] == pid) & (sk["season"] == PRIOR[-1])]
    gp = len(cur)
    rep: dict = {"kind": "skater", "gp": gp, "games": skater_games(cur)}
    fp = lambda d: r2(d["fpts"].mean()) if len(d) else None
    toi = lambda d: r2(d["toi"].mean() / 60, 1) if len(d) and d["toi"].notna().any() else None
    rep["form"] = dict(l5=fp(cur.tail(5)), l10=fp(cur.tail(10)), season=fp(cur), toi_l5=toi(cur.tail(5)),
                       toi_season=toi(cur), toi_last=toi(last), gp_last=len(last),
                       sog_l5=r2(cur.tail(5)["shots"].mean(), 1), sog_season=r2(cur["shots"].mean(), 1))
    # where the points come from (per game, league scoring)
    if gp:
        tot = {k: float(cur[c].sum()) for k, c in (("G", "goals"), ("A", "assists"), ("PPP", "ppPoints"), ("SHP", "shPoints"),
                                                   ("SOG", "shots"), ("HIT", "hits"), ("BLK", "blockedShots"))}
        wmap = {"G": W["goals"], "A": W["assists"], "PPP": W["ppPoints"], "SHP": W["shPoints"], "SOG": W["shots"],
                "HIT": W["hits"], "BLK": W["blockedShots"]}
        rep["mix"] = {k: dict(n=int(v), pg=r2(v * wmap[k] / gp)) for k, v in tot.items()}
    # shooting luck
    g, s = cur["goals"].sum(), cur["shots"].sum()
    gb, sb = prior["goals"].sum(), prior["shots"].sum()
    sh = dict(g=int(g), sog=int(s), pct=r2(g / s, 3) if s else None, base=r2(gb / sb, 3) if sb >= 50 else None,
              base_sog=int(sb), base_gp=len(prior))
    m_now, m_then = mp.get("now"), mp.get("then")
    if m_now is not None and pid in m_now.index:
        a = m_now.loc[pid]
        sh.update(xg=r2(a["xg"], 1), xpct=r2(a["xg"] / a["sog"], 3) if a["sog"] else None, g_minus_xg=r2(a["goals"] - a["xg"], 1),
                  pp_toi=r2(a["pp_toi"], 2))
        rank = mp.get("pp_rank", {}).get(pid)
        if rank:
            sh.update(pp_rank=rank[0], pp_team=rank[1])
    if m_then is not None and pid in m_then.index and m_then.loc[pid, "sog"] >= 50:
        b = m_then.loc[pid]
        sh.update(xpct_base=r2(b["xg"] / b["sog"], 3))
    rep["shoot"] = sh
    # role from Daily Faceoff
    L = lines.get(row["team"])
    if L:
        p = L["players"].get(norm(row["name"]))
        rep["role"] = dict(found=p is not None, updated=L["updated"], source=L["source"],
                           **({k: p[k] for k in ("line", "mates", "pp", "pk", "ir")} if p else {}))
    rep["sched"] = sched_info(row, ctx, as_of)
    team_gp = ctx["team_gp"].get(row["team"])
    rep["risk"] = dict(gp=gp, team_gp=team_gp, missed=(team_gp - gp) if team_gp is not None and team_gp >= gp else None,
                       avail=row.get("avail"), injury=row.get("injury") or "")
    return rep


def goalie_report(row: dict, gk: pd.DataFrame, tm: pd.DataFrame, ctx: dict, as_of) -> dict:
    pid = row["playerId"]
    cur = gk[(gk["playerId"] == pid) & (gk["season"] == CURRENT_SEASON)].sort_values("date")
    prior = gk[(gk["playerId"] == pid) & (gk["season"].isin(PRIOR))]
    st = cur[cur["gamesStarted"] > 0]
    sa, sv = cur["shotsAgainst"].sum(), cur["saves"].sum()
    sab, svb = prior["shotsAgainst"].sum(), prior["saves"].sum()
    team = row["team"]
    tg = tm[(tm["season"] == CURRENT_SEASON) & (tm["team"] == team)].sort_values("date")
    last10 = set(tg.tail(10)["gameId"])
    starts10 = int(st["gameId"].isin(last10).sum())
    rep = {"kind": "goalie", "gp": len(st), "games": goalie_games(cur)}
    rep["form"] = dict(l5=r2(st.tail(5)["fpts"].mean()) if len(st) else None, season=r2(st["fpts"].mean()) if len(st) else None,
                       starts_l10=starts10, team_l10=len(last10), wins=int(cur["wins"].sum()), starts=len(st))
    rep["shoot"] = dict(svp=r2(sv / sa, 3) if sa else None, svp_base=r2(svb / sab, 3) if sab >= 300 else None,
                        sa=int(sa), sa_base=int(sab))
    team_rec = dict(w=int(tg["win"].sum()), gp=len(tg))
    rep["team"] = team_rec
    rep["sched"] = sched_info(row, ctx, as_of)
    rep["risk"] = dict(gp=len(st), team_gp=len(tg), injury=row.get("injury") or "", start_share=row.get("start_share"))
    return rep


def sched_info(row, ctx, as_of) -> dict:
    sched, wk_end = ctx["sched"], ctx["week_end"]
    t = row.get("model_team") or row["team"]
    return dict(week=sched_for(sched, t, as_of.normalize(), wk_end),
                next=sched_for(sched, t, wk_end, wk_end + pd.Timedelta(days=7)), ros=row.get("games_ros"))


# ---------------- entry point ----------------
def candidates(mine: list[dict], fas: list[dict]) -> list[dict]:
    out = [r for r in mine if r.get("model")]
    for kind in ("F", "D", "G"):
        pool = [r for r in fas if r.get("model") and r["kind"] == kind and r.get("proj_ros") is not None]
        out += sorted(pool, key=lambda r: -r["proj_ros"])[:FA_PER_KIND]
    return out


def build(mine: list[dict], fas: list[dict], table: pd.DataFrame, ctx: dict, as_of, only: list[dict] | None = None) -> dict:
    """{"players": {name: report}, "errors": [...], "sources": [...]} for the move candidates
    (or for exactly the player rows in `only`)."""
    as_of = pd.Timestamp(as_of)
    errors, sources = [], ["NHL game logs (api.nhle.com)"]
    t = load_seasons(PRIOR + [CURRENT_SEASON])
    sk, gk, tm = t["skaters"], t["goalies"], t["teams"]
    sk = sk[sk["date"] <= as_of + pd.Timedelta(days=1)]
    ctx = dict(ctx, team_gp=tm[(tm["season"] == CURRENT_SEASON) & (tm["date"] <= as_of + pd.Timedelta(days=1))].groupby("team").size().to_dict())
    cands = only if only is not None else candidates(mine, fas)

    # MoneyPuck: xG per shot now and over the prior three seasons, PP minutes and team PP rank
    mp: dict = {}
    try:
        start = CURRENT_SEASON // 10000
        now = moneypuck_season(start, True)
        prior = []
        for k in (3, 2, 1):  # past seasons only set the shooting baseline; one failing must not cost the current season
            try:
                prior.append(moneypuck_season(start - k, False))
            except Exception as e:  # noqa: BLE001
                errors.append(f"MoneyPuck {start - k}: {type(e).__name__}: {e}"[:200])
        then = pd.concat(prior) if prior else now.iloc[0:0]

        def agg(df):
            a = df[df["situation"] == "all"].groupby("playerId").agg(xg=("I_F_xGoals", "sum"), goals=("I_F_goals", "sum"),
                                                                    sog=("I_F_shotsOnGoal", "sum"), gp=("games_played", "sum"),
                                                                    team=("team", "last"))
            return a
        a_now = agg(now)
        pp = now[now["situation"] == "5on4"].groupby("playerId")["icetime"].sum() / 60.0
        a_now["pp_toi"] = (pp.reindex(a_now.index).fillna(0) / a_now["gp"].clip(lower=1))
        rank = {}
        for team, grp in a_now[a_now["gp"] >= 5].groupby("team"):
            ordered = grp.sort_values("pp_toi", ascending=False)
            for i, pid in enumerate(ordered.index, 1):
                rank[pid] = (i, team)
        mp = dict(now=a_now, then=agg(then), pp_rank=rank)
        sources.append("MoneyPuck expected goals and power-play time")
    except Exception as e:  # noqa: BLE001
        errors.append(f"MoneyPuck: {type(e).__name__}: {e}"[:200])

    # Daily Faceoff lines for every team a candidate skater plays on
    lines = {}
    for team in sorted({r["team"] for r in cands if r["kind"] != "G"}):
        slug = DFO_SLUG.get(team)
        if not slug:
            continue
        try:
            lines[team] = dfo_team(slug)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Daily Faceoff lines {team}: {type(e).__name__}: {e}"[:200])
    if lines:
        sources.append("Daily Faceoff line combinations")

    players = {}
    for r in cands:
        try:
            m = table[(table["name"] == r["name"]) & (table["team"] == r.get("model_team", r["team"]))]
            if m.empty:
                m = table[table["name"] == r["name"]]
            if m.empty:
                continue
            row = dict(r, playerId=int(m.iloc[0]["playerId"]))
            players[r["name"]] = (goalie_report(row, gk, tm, ctx, as_of) if r["kind"] == "G"
                                  else skater_report(row, sk, mp, lines, ctx, as_of))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{r['name']}: {type(e).__name__}: {e}"[:200])
    return {"players": players, "errors": errors, "sources": sources, "built": str(as_of.date())}


# ---------------- plain-text version (add/drop report) ----------------
def _f3(v):
    return "-" if v is None else f"{v:.3f}"


def _p(v, d=1):
    return "-" if v is None else f"{v * 100:.{d}f}%"


def text_report(name: str, rep: dict | None) -> list[str]:
    """Markdown lines for one player: role, form and luck, last games."""
    if not rep:
        return [f"- {name}: no game data this build.\n"]
    f, L = rep["form"], []
    if rep["kind"] == "goalie":
        s = rep["shoot"]
        L.append(f"- **{name}**: {f['l5']} pts/start last {min(5, f['starts'])} starts, {f['season']} season; "
                 f"started {f['starts_l10']} of the team's last {f['team_l10']}; SV% {_f3(s['svp'])} vs {_f3(s['svp_base'])} prior 3 seasons.\n")
        L.append("  | Date | Opp | Dec | SA | SV | GA | Pts |\n  |---|---|---|---|---|---|---|\n")
        L += [f"  | {g['date']} | {g['opp']} | {g['dec']} | {g['sa']} | {g['sv']} | {g['ga']} | {g['fp']} |\n" for g in rep["games"]]
        return L
    s, ro = rep["shoot"], rep.get("role") or {}
    mates = " and ".join(ro.get("mates") or [])
    role = ((f"line {ro['line']}" + (f" with {mates}" if mates else "")) if ro.get("line") else "no line listed") \
        + (f", {ro['pp']}" if ro.get("pp") else ", no PP unit") if ro.get("found") else "lines unavailable"
    luck = ("running hot" if (s.get("g_minus_xg") or 0) >= 3 else "due for more" if (s.get("g_minus_xg") or 0) <= -3 else "about right") \
        if s.get("g_minus_xg") is not None else "no xG data"
    L.append(f"- **{name}**: {f['toi_l5']} min last 5 ({f['toi_season']} season, {f['toi_last']} last season); {role}"
             f"; 5-on-4 {s.get('pp_toi', '-')} min/gm. Form {f['l5']} last 5, {f['l10']} last 10, "
             f"{f['season']} season. Sh% {_p(s['pct'])} vs {_p(s['base'])} prior; expected {_p(s.get('xpct'))}; "
             f"{s['g']} G on {s.get('xg', '-')} xG ({luck}).\n")
    L.append("  | Date | Opp | G | A | PPP | SOG | HIT | BLK | TOI | Pts |\n  |---|---|---|---|---|---|---|---|---|---|\n")
    L += [f"  | {g['date']} | {g['opp']} | {g['g']} | {g['a']} | {g['ppp']} | {g['sog']} | {g['hit']} | {g['blk']} | {g['toi']} | {g['fp']} |\n"
          for g in rep["games"]]
    return L
