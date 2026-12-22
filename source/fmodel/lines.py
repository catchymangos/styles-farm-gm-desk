"""Who each skater shares the ice with, and the week he is moved up to a better power-play unit.

Source: NHL shift charts (the HTML time-on-ice reports when a chart is empty, which happens for part of 2026-27).
The one signal that held up on seasons not used to find it is `pp_promoted`: in his last 3 games a skater played
half or more of his team's power-play time, up from under 35% before, next to better scorers than before.
Everything else here (even-strength linemates, new coach) showed little or nothing: reports/linemates-coach-2026-12-22.md

  python -m fmodel.lines --collect        fetch shift charts for new games of the current season
  python -m fmodel.lines --now            skaters promoted as of today
  python -m fmodel.lines --table          rebuild data/lines/weekly.csv.gz for every season collected
"""
from __future__ import annotations

import html
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import requests

from .config import CURRENT_SEASON, DATA_DIR
from .nhlapi import USER_AGENT, WEB_BASE, STATS_BASE

LINES_DIR = DATA_DIR / "lines"
RECENT = 3                      # games that count as "now"
LOW, HIGH, BETTER = 0.35, 0.50, 0.05
MIN_CHART_ROWS = 400            # a full chart has 650 or more
WEEKLY_COLS = ["evq_new", "evq_old", "ev_new_mates", "ppq_new", "ppq_old", "pp_new_mates", "pps_new", "pps_old",
               "pp_promoted", "pp_demoted", "coach_days"]


# ------------------------------------------------------------------ collecting
def _get(http, url, as_json=True):
    for attempt in range(5):
        try:
            r = http.get(url, timeout=40)
            if r.status_code == 200:
                return r.json() if as_json else r.text
            if r.status_code == 404:
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.5 * 2 ** attempt)
    return None


def _sec(t: str) -> int:
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def parse_report(text: str, ids: dict) -> list[tuple]:
    """(playerId, period, start, end) from an HTML time-on-ice report; ids maps sweater number to playerId."""
    out, pid = [], None
    for m in re.finditer(r'playerHeading[^>]*>\s*(\d+)\s|<tr class="\s*(?:odd|even)Color">(.*?)</tr>', text, re.S):
        if m.group(1):
            pid = ids.get(int(m.group(1)))
            continue
        c = [html.unescape(x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", m.group(2), re.S)]
        if pid and len(c) >= 5 and c[0].isdigit() and "/" in c[2] and "/" in c[3]:
            period = 4 if c[1] == "OT" else int(c[1]) if c[1].isdigit() else 9
            try:
                out.append((pid, period, _sec(c[2].split("/")[0].strip()), _sec(c[3].split("/")[0].strip())))
            except ValueError:
                pass
    return out


def _report_shifts(http, game):
    pbp = _get(http, f"{WEB_BASE}/gamecenter/{game}/play-by-play")
    out, year = [], game // 1000000
    for side, k in (("H", "homeTeam"), ("V", "awayTeam")):
        text = pbp and _get(http, f"https://www.nhl.com/scores/htmlreports/{year}{year + 1}/T{side}{game % 1000000:06d}.HTM", False)
        if not text:
            return []
        ids = {r["sweaterNumber"]: r["playerId"] for r in pbp["rosterSpots"] if r["teamId"] == pbp[k]["id"]}
        out += [(p, pbp[k]["abbrev"], *rest) for p, *rest in parse_report(text, ids)]
    return out


def shared_ice(game: int, shifts: list[tuple], skaters: set) -> list[tuple]:
    """(game, team, p1, p2, seconds together at 5v5, on the power play); p1 == p2 is the player's own total."""
    shifts = [s for s in shifts if s[2] <= 4]
    who = sorted({(s[1], s[0]) for s in shifts})
    ix = {w: i for i, w in enumerate(who)}
    on = np.zeros((len(who), 4 * 1200), np.float32)
    for p, t, per, a, b in shifts:
        if b > a:
            on[ix[(t, p)], (per - 1) * 1200 + a:(per - 1) * 1200 + b] = 1
    team = np.array([w[0] for w in who])
    skater = np.array([w[1] in skaters for w in who], bool)
    teams, out = sorted(set(team)), []
    if len(teams) != 2:
        return []
    n = {t: on[(team == t) & skater].sum(0) for t in teams}
    for t, o in (teams, teams[::-1]):
        i = np.where((team == t) & skater)[0]
        ev = on[i][:, (n[t] == 5) & (n[o] == 5)]
        pp = on[i][:, (n[t] <= 5) & (n[t] > n[o]) & (n[o] >= 3)]
        ev, pp = ev @ ev.T, pp @ pp.T
        out += [(game, t, who[i[a]][1], who[i[b]][1], int(ev[a, b]), int(pp[a, b]))
                for a in range(len(i)) for b in range(a, len(i)) if a == b or ev[a, b] or pp[a, b]]
    return out


def _game(http, job):
    game, skaters = job
    d = _get(http, f"{STATS_BASE}/shiftcharts?cayenneExp=gameId={game}") or {}
    shifts = [(r["playerId"], r["teamAbbrev"], r["period"], _sec(r["startTime"]), _sec(r["endTime"]))
              for r in d.get("data", []) if r.get("typeCode") == 517 and r.get("startTime") and r.get("endTime")]
    if len(shifts) < MIN_CHART_ROWS:
        shifts = _report_shifts(http, game)
    info = (_get(http, f"{WEB_BASE}/gamecenter/{game}/right-rail") or {}).get("gameInfo", {})
    coach = [((info.get(k) or {}).get("headCoach") or {}).get("default") for k in ("homeTeam", "awayTeam")]
    return shared_ice(game, shifts, skaters), (game, *coach)


def collect(sk: pd.DataFrame, season: int, workers: int = 6) -> int:
    """Add games of `season` that are in the skater table but not collected yet. Returns how many were added."""
    LINES_DIR.mkdir(parents=True, exist_ok=True)
    fp, fc = LINES_DIR / f"pairs_{season}.csv.gz", LINES_DIR / f"coaches_{season}.csv"
    old = (pd.read_csv(fp), pd.read_csv(fc)) if fp.exists() and fc.exists() else (None, None)
    done = set(old[0]["gameId"]) if old[0] is not None else set()
    now = sk[sk["season"] == season]
    jobs = [(int(g), set(x)) for g, x in now[~now["gameId"].isin(done)].groupby("gameId")["playerId"]]
    if not jobs:
        return 0
    http = requests.Session()
    http.headers["User-Agent"] = USER_AGENT
    with ThreadPoolExecutor(workers) as ex:
        res = [r for r in ex.map(partial(_game, http), jobs) if r[0]]      # a game without shifts is retried next time
    pairs = pd.DataFrame([p for r in res for p in r[0]], columns=["gameId", "team", "p1", "p2", "ev", "pp"])
    coaches = pd.DataFrame([r[1] for r in res], columns=["gameId", "home", "away"])
    pd.concat([old[0], pairs]).to_csv(fp, index=False)
    pd.concat([old[1], coaches]).drop_duplicates("gameId", keep="last").to_csv(fc, index=False)
    return len(res)


def load(sk: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(mates, own, coaches) for one season; mates has each pair in both directions."""
    now = sk[sk["season"] == season]
    p = pd.read_csv(LINES_DIR / f"pairs_{season}.csv.gz")
    p["date"] = p["gameId"].map(now.drop_duplicates("gameId").set_index("gameId")["date"])
    own = p[p["p1"] == p["p2"]].rename(columns={"p1": "p"}).drop(columns="p2").sort_values(["date", "gameId"])
    own["team_pp"] = own.groupby(["gameId", "team"])["pp"].transform("sum") / 5
    o, cols = p[p["p1"] != p["p2"]], ["gameId", "date", "p", "m", "ev", "pp"]
    mates = pd.concat([o.rename(columns={"p1": "p", "p2": "m"})[cols], o.rename(columns={"p2": "p", "p1": "m"})[cols]])
    c = pd.read_csv(LINES_DIR / f"coaches_{season}.csv").set_index("gameId")
    h = now.drop_duplicates(["gameId", "team"])[["gameId", "date", "team", "home"]].copy()
    h["coach"] = np.where(h["home"] == "H", h["gameId"].map(c["home"]), h["gameId"].map(c["away"]))
    return mates, own, h[h["coach"].notna()].sort_values(["date", "gameId"])


# ------------------------------------------------------------------ features
def _top(d, col, k):
    d = d[d[col] > 0].sort_values(["p", col], ascending=[True, False])
    return d[d.groupby("p").cumcount() < k].groupby("p")["m"].agg(frozenset)


def changes(mates, own, coaches, players: pd.DataFrame, as_of) -> pd.DataFrame:
    """One row per skater in `players` (index playerId; grp, team, p_goals, p_assists, p_ppPoints), last 3 games
    against his earlier games this season, from games before `as_of` only. Suffix _new = last 3, _old = before."""
    as_of = pd.Timestamp(as_of)
    q = 2 * players["p_goals"] + players["p_assists"] + 0.5 * players["p_ppPoints"]     # projected offence per game
    fwd = players["grp"] == "F"
    own = own[(own["date"] < as_of) & own["p"].isin(players.index)]
    own = own.assign(new=own.groupby("p").cumcount(ascending=False) < RECENT)
    x = mates[mates["date"] < as_of].merge(own[["p", "gameId", "new"]], on=["p", "gameId"])
    x["q"] = x["m"].map(q).fillna(q[fwd].quantile(0.25))
    f = x["m"].map(fwd)
    x["fwd"] = f.where(f.notna(), True).astype(bool)
    out = pd.DataFrame(index=players.index)
    for sit, d, least, k in (("ev", x[x["fwd"]], 600, 2), ("pp", x, 120, 4)):
        g = pd.DataFrame({"p": d["p"], "new": d["new"], "w": d[sit], "wq": d[sit] * d["q"]}).groupby(["p", "new"]).sum()
        a = (g["wq"] / g["w"].where(g["w"] > least)).unstack()
        out[f"{sit}q_new"], out[f"{sit}q_old"] = a.get(True), a.get(False)
        s = d.groupby(["p", "m", "new"])[sit].sum().reset_index()
        new, old = (_top(s[s["new"] == v], sit, k).reindex(out.index) for v in (True, False))
        out[f"{sit}_new_mates"] = [len(n - o) if isinstance(n, frozenset) and isinstance(o, frozenset) else np.nan
                                   for n, o in zip(new, old)]
    s = own.groupby(["p", "new"])[["pp", "team_pp"]].sum()
    share = (s["pp"] / s["team_pp"].where(s["team_pp"] > 120)).unstack()
    out["pps_new"], out["pps_old"] = share.get(True), share.get(False)
    out["pp_promoted"] = ((out["pps_old"] < LOW) & (out["pps_new"] >= HIGH) & (out["ppq_new"] - out["ppq_old"] >= BETTER)).astype(int)
    out["pp_demoted"] = ((out["pps_old"] >= HIGH) & (out["pps_new"] < LOW)).astype(int)
    out["coach_days"] = players["team"].map(new_coaches(coaches, as_of))
    return out[WEEKLY_COLS]


def new_coaches(coaches: pd.DataFrame, as_of) -> dict:
    """Days since the first game of a coach who took over this season (2+ games in a row, so not a one-night stand-in)."""
    out = {}
    for t, x in coaches[coaches["date"] < as_of].groupby("team"):
        run = int((x["coach"][::-1] == x["coach"].iloc[-1]).cumprod().sum())
        before = x["coach"].iloc[:-run]
        if run >= 2 and len(before) >= 5 and x["coach"].iloc[-1] not in set(before):
            out[t] = (as_of - x["date"].iloc[-run]).days
    return out


def weekly(sk: pd.DataFrame, season: int, params) -> pd.DataFrame:
    """changes() for every week checkpoint of a season, keyed like pickup.checkpoints (playerId, season, week)."""
    from .backtest import week_starts
    from .config import prev_season
    data = load(sk, season)
    sub = sk[(sk["season"] <= season) & (sk["season"] >= prev_season(season, 4))]
    weeks = list(enumerate(week_starts(sk, season)))[1:]
    with ProcessPoolExecutor(4) as ex:
        return pd.concat(ex.map(partial(_week, sub, params, season, data), weeks), ignore_index=True)


def _week(sk, params, season, data, wk):
    d = changes(*data, _players(sk, wk[1], params), wk[1]).rename_axis("playerId").reset_index()
    d.insert(1, "season", season)
    d.insert(2, "week", wk[0])
    d.insert(3, "week_start", wk[1].date())
    return d


def _players(sk, as_of, params):
    from .pickup import features
    return features(sk, as_of, params).query("days_since <= 30")


def promoted_now(sk: pd.DataFrame, params, as_of=None) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of or sk["date"].max() + pd.Timedelta(days=1))
    pl = _players(sk, as_of, params)
    d = changes(*load(sk, CURRENT_SEASON), pl, as_of).join(pl[["team", "pos", "gp", "s0_fpts", "days_since"]])
    d.insert(0, "name", sk.drop_duplicates("playerId", keep="last").set_index("playerId")["name"].reindex(d.index))
    return d[(d["pp_promoted"] == 1) & (d["gp"] >= 10) & (d["days_since"] <= 10)].sort_values("s0_fpts", ascending=False)


if __name__ == "__main__":
    import sys

    from .cli import load_params
    from .pickup import _history
    sk_ = _history()
    if "--collect" in sys.argv:
        print("games added:", collect(sk_, CURRENT_SEASON))
    if "--table" in sys.argv:
        have = [s for s in sorted(sk_["season"].unique()) if (LINES_DIR / f"pairs_{s}.csv.gz").exists()]
        t = pd.concat([weekly(sk_, int(s), load_params()) for s in have]).round(4)
        t.to_csv(LINES_DIR / "weekly.csv.gz", index=False)
        print(len(t), "player-weeks,", int(t["pp_promoted"].sum()), "promotions")
    if "--now" in sys.argv:
        print(promoted_now(sk_, load_params()).round(2).to_string())
    if len(sys.argv) == 1:
        print(__doc__)
