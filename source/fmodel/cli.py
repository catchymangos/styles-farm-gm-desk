"""Command line entry point:  python -m fmodel <command> [options]

  fetch        download/refresh game data (cached)
  backtest     walk-forward weekly backtest vs baselines -> reports/backtest.md
  roster       your roster: pts/game, this week, rest of season, flags
  players      leaderboard / free agents (skips your roster and TAKEN list)
  compare      side-by-side for any players (keep/drop, start/sit)
  trade        rest-of-season and this-week value of a trade
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CURRENT_SEASON, ROOT, prev_season
from .data import load_seasons
from .flags import goalie_flags, skater_flags
from .model import Params, project_goalies, project_skaters
from .players import find, load_roster
from .schedule import games_in_window, team_schedule

REPORTS = ROOT / "reports"
HISTORY = [prev_season(CURRENT_SEASON, n) for n in (3, 2, 1)] + [CURRENT_SEASON]


def _week_bounds(d: pd.Timestamp):
    monday = d.normalize() - pd.Timedelta(days=d.weekday())
    return monday, monday + pd.Timedelta(days=7)


def load_params() -> Params:
    """Use the parameters chosen by the last backtest, if any."""
    import json
    f = REPORTS / "tuned_params.json"
    if f.exists():
        from .tune import make_params
        return make_params(json.loads(f.read_text()))
    return Params()


def _restack(ps: pd.DataFrame, sk: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Learned re-weighting of model, season-to-date and last season by games played (fmodel/stack.py).
    Keeps the raw model as proj_fpg_raw. No-op if the weights have not been fitted."""
    from .stack import apply, load_coefs
    coefs = load_coefs()
    ps = ps.copy()
    ps["proj_fpg_raw"] = ps["proj_fpg"]
    if not coefs:
        return ps
    hist = sk[sk["date"] < as_of]
    season = hist["season"].max()
    prev = hist[hist["season"] == prev_season(season)].groupby("playerId")["fpts"].agg(["mean", "count"])
    d = pd.DataFrame({"model": ps["proj_fpg"].to_numpy(), "season_avg": ps["fpg_season"].fillna(ps["proj_fpg"]).to_numpy(),
                      "gp": ps["gp"].fillna(0).to_numpy(),
                      "last_season": ps["playerId"].map(prev["mean"]).to_numpy(),
                      "gp_prev": ps["playerId"].map(prev["count"]).fillna(0).to_numpy()})
    from .stack import toi_trend
    d["dtoi"] = ps["playerId"].map(toi_trend(hist, season)).fillna(0).to_numpy()
    out = apply(d, coefs)
    ps["proj_fpg"] = np.where(d["gp"] >= 1, out, ps["proj_fpg"])
    return ps


def _pickup(ps: pd.DataFrame, sk: pd.DataFrame, as_of: pd.Timestamp, params: Params) -> pd.DataFrame:
    """Learned pts/gm and games-played forecast (fmodel/pickup.py) for everyone who has played this season.
    Adds avail_week and avail_ros; `avail` stays the plain share of recent games dressed. Players without a
    game this season keep the older projection."""
    from . import pickup
    coefs = pickup.load_coefs()
    ps = ps.copy()
    ps["avail_week"] = ps["avail_ros"] = ps["avail"]
    ps["dressed_last"] = False
    if not coefs:
        return ps
    d = pickup.features(sk, as_of, params, proj=ps)
    p = pickup.predict(d, coefs)
    who = ps["playerId"]
    ps["proj_fpg"] = who.map(p["rate"]).fillna(ps["proj_fpg"])
    for c in ("avail_week", "avail_ros"):
        ps[c] = who.map(p[c]).fillna(ps[c])
    ps["dressed_last"] = who.map(d["a1"]).fillna(0) > 0
    return ps


def _goalie_shares(pg: pd.DataFrame, gk: pd.DataFrame, tm: pd.DataFrame, as_of: pd.Timestamp, params: Params) -> pd.DataFrame:
    """Learned share of team games each goalie will start (fmodel/goalies.py): share_week for the next 7 days, share_ros
    for the rest of the season. `start_share` stays the plain share of the last 10. Goalies who have not played this
    season, or a missing weights file, keep the plain share."""
    from . import goalies
    coefs = goalies.load_coefs()
    pg = pg.copy()
    pg["share_week"] = pg["share_ros"] = pg["start_share"]
    if not coefs:
        return pg
    p = goalies.predict(goalies.features(gk, tm, as_of, params, proj=pg), coefs)
    for c in ("share_week", "share_ros"):
        pg[c] = pg["playerId"].map(p[c]).fillna(pg[c])
    return pg


def build_table(as_of: pd.Timestamp, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """One row per player: model projections + this-week and rest-of-season games."""
    t = load_seasons(HISTORY, refresh_current=refresh)
    sk, gk, tm = t["skaters"], t["goalies"], t["teams"]
    params = load_params()
    ps = skater_flags(project_skaters(sk, as_of, params), sk, as_of)
    ps = _pickup(_restack(ps, sk, as_of), sk, as_of, params)
    pg = _goalie_shares(goalie_flags(project_goalies(gk, tm, as_of, params)), gk, tm, as_of, params)
    # only players who have played this season or last are relevant
    teams = sorted(set(tm.loc[tm["season"] == CURRENT_SEASON, "team"]))
    sched = team_schedule(teams, CURRENT_SEASON)
    _, week_end = _week_bounds(as_of)
    wk = games_in_window(sched, as_of.normalize(), week_end)
    ros = games_in_window(sched, as_of.normalize(), pd.Timestamp("2100-01-01"))

    ps["kind"] = np.where(ps["grp"] == "D", "D", "F")
    ps["games_week"] = ps["team"].map(wk).fillna(0).astype(int)
    ps["games_ros"] = ps["team"].map(ros).fillna(0).astype(int)
    # opponent strength for this week's games
    from .model import opponent_index, opponent_multiplier
    oi = opponent_index(sk, as_of, params.opp_reg_games)
    wsch = sched[(sched["date"] >= as_of.normalize()) & (sched["date"] < week_end)]
    opps = wsch.groupby("team")["opp"].apply(list).to_dict()
    nxt = wsch.sort_values("date").groupby("team").first()
    ps["opp_mult"] = [opponent_multiplier(oi, opps.get(t, []), g, params.opp_weight)
                      for t, g in zip(ps["team"], ps["grp"])]
    ps["next_opp"] = ps["team"].map(lambda t: (("" if nxt.loc[t, "home"] else "@") + nxt.loc[t, "opp"]) if t in nxt.index else "")
    ps["proj_week"] = ps["proj_fpg"] * ps["opp_mult"] * ps["games_week"] * ps["avail_week"]
    ps["proj_ros"] = ps["proj_fpg"] * ps["games_ros"] * ps["avail_ros"]
    ps["value"] = ps["proj_fpg"]
    pg["kind"] = "G"
    pg["pos"] = "G"
    pg["games_week"] = pg["team"].map(wk).fillna(0).astype(int)
    pg["games_ros"] = pg["team"].map(ros).fillna(0).astype(int)
    pg["exp_starts_week"] = pg["games_week"] * pg["share_week"]
    pg["proj_week"] = pg["proj_fp_start"] * pg["exp_starts_week"]
    pg["proj_ros"] = pg["proj_fp_start"] * pg["games_ros"] * pg["share_ros"]
    pg["value"] = pg["proj_fp_start"] * pg["share_ros"]  # pts per team game
    cols = ["playerId", "name", "team", "pos", "kind", "last_date", "gp", "games_week", "games_ros",
            "proj_week", "proj_ros", "value", "flag"]
    sk_cols = cols + ["fpg_season", "proj_fpg", "avail", "avail_week", "avail_ros", "dressed_last", "toi_cur", "toi_proj", "goals_cur", "shots_cur",
                      "sh_pct_proj", "sh_z", "toi_change", "opp_mult", "next_opp"]
    g_cols = cols + ["gs", "fp_per_start_season", "proj_fp_start", "start_share", "share_week", "share_ros", "sv_cur_pct", "sv_proj", "sv_z"]
    table = pd.concat([ps[sk_cols], pg[g_cols]], ignore_index=True)
    recent = table["last_date"] >= as_of - pd.Timedelta(days=400)
    return table[recent].reset_index(drop=True), {"week_end": week_end, "sched": sched}


def _fmt_player(r: pd.Series) -> dict:
    if r["kind"] == "G":
        return {"Player": r["name"], "Tm": r["team"], "Pos": "G", "GS": int(r["gs"] or 0),
                "Season pts/start": _f(r["fp_per_start_season"]), "Model pts/start": _f(r["proj_fp_start"]),
                "Start share ahead": f"{r['share_ros']:.0%}", "Gms wk": int(r["games_week"]),
                "Proj wk": _f(r["proj_week"]), "Proj ROS": _f(r["proj_ros"], 0),
                "SV% now / true": f"{_f(r['sv_cur_pct'], 3)} / {_f(r['sv_proj'], 3)}", "Flag": r["flag"] or ""}
    return {"Player": r["name"], "Tm": r["team"], "Pos": r["pos"], "GP": int(r["gp"] or 0),
            "Season pts/gm": _f(r["fpg_season"]), "Model pts/gm": _f(r["proj_fpg"]),
            "Avail": f"{r['avail_ros']:.0%}", "TOI": _f(r["toi_proj"], 1), "Gms wk": int(r["games_week"]),
            "Next": r.get("next_opp", "") or "", "Opp adj": (f"{r['opp_mult'] - 1:+.0%}" if pd.notna(r.get("opp_mult")) and int(r["games_week"]) else ""),
            "Proj wk": _f(r["proj_week"]), "Proj ROS": _f(r["proj_ros"], 0), "Flag": r["flag"] or ""}


def _f(x, d=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _md(rows: list[dict]) -> str:
    if not rows:
        return "_none_\n"
    df = pd.DataFrame(rows)
    return df.to_markdown(index=False) + "\n" if hasattr(df, "to_markdown") else _plain_md(df)


def _plain_md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False))
    return head + body


def _emit(text: str, out: str | None):
    print(text)
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"\n[saved {p}]", file=sys.stderr)


def _resolve(table, names):
    found, missing = [], []
    for n in names:
        r = find(table, n)
        (found.append(r) if r is not None else missing.append(n))
    return found, missing


def cmd_fetch(a):
    t = load_seasons(HISTORY, refresh_current=True)
    for k, v in t.items():
        print(k, len(v), "rows;", v.groupby("season").size().to_dict())


def cmd_roster(a):
    as_of = pd.Timestamp(a.date)
    table, ctx = build_table(as_of, a.refresh)
    roster = load_roster(Path(a.roster))
    lines = [f"# Roster projections as of {as_of.date()} (week ends {(ctx['week_end'] - pd.Timedelta(days=1)).date()})\n",
             "Model pts/gm is the projected true rate under league scoring; Season pts/gm is the actual average so far.\n"]
    missing_all = []
    for slot in ["F", "D", "UTIL", "G", "BENCH", "IR"]:
        found, missing = _resolve(table, roster.get(slot, []))
        missing_all += missing
        lines.append(f"\n## {slot}\n")
        sk = [_fmt_player(r) for r in found if r["kind"] != "G"]
        gs = [_fmt_player(r) for r in found if r["kind"] == "G"]
        if sk:
            lines.append(_plain_md(pd.DataFrame(sk)))
        if gs:
            lines.append(_plain_md(pd.DataFrame(gs)))
    if missing_all:
        lines.append(f"\n**No data found for:** {', '.join(missing_all)} (check spelling or add (TEAM)).\n")
    _emit("".join(lines), a.out)


def cmd_players(a):
    as_of = pd.Timestamp(a.date)
    table, _ = build_table(as_of, a.refresh)
    roster = load_roster(Path(a.roster))
    exclude = set()
    if not a.include_rostered:
        names = [n for k, v in roster.items() for n in v]
        found, _ = _resolve(table, names)
        exclude = {int(r["playerId"]) for r in found}
    t = table[~table["playerId"].isin(exclude)]
    t = t[t["last_date"] >= as_of - pd.Timedelta(days=a.active_days)]
    if a.pos:
        t = t[t["kind"] == a.pos.upper()]
    sort = {"week": "proj_week", "ros": "proj_ros", "rate": "value"}[a.sort]
    t = t.sort_values(sort, ascending=False).head(a.top)
    title = f"# {'Free agents' if not a.include_rostered else 'Players'} by {a.sort} ({a.pos or 'all'}) as of {as_of.date()}\n\n"
    note = "" if not a.include_rostered else ""
    if not a.include_rostered:
        note = "_Excludes your roster and the TAKEN list in roster.toml; confirm availability in ESPN._\n\n"
    _emit(title + note + _plain_md(pd.DataFrame([_fmt_player(r) for _, r in t.iterrows()])), a.out)


def cmd_compare(a):
    as_of = pd.Timestamp(a.date)
    table, _ = build_table(as_of, a.refresh)
    found, missing = _resolve(table, a.names)
    txt = f"# Compare as of {as_of.date()}\n\n"
    sk = [_fmt_player(r) for r in found if r["kind"] != "G"]
    gs = [_fmt_player(r) for r in found if r["kind"] == "G"]
    txt += (_plain_md(pd.DataFrame(sk)) if sk else "") + ("\n" + _plain_md(pd.DataFrame(gs)) if gs else "")
    if missing:
        txt += f"\nNo data for: {', '.join(missing)}\n"
    _emit(txt, a.out)


def cmd_trade(a):
    as_of = pd.Timestamp(a.date)
    table, _ = build_table(as_of, a.refresh)
    give, m1 = _resolve(table, [s.strip() for s in a.give.split(",")])
    get, m2 = _resolve(table, [s.strip() for s in a.get.split(",")])
    if m1 or m2:
        print("No data for:", ", ".join(m1 + m2))
        return
    def tot(rs, k): return sum(float(r[k]) for r in rs)
    txt = f"# Trade check as of {as_of.date()}\n\n"
    txt += _plain_md(pd.DataFrame([{**_fmt_player(r), "Side": "give"} for r in give] +
                                  [{**_fmt_player(r), "Side": "get"} for r in get]))
    txt += (f"\nRest of season: give {tot(give, 'proj_ros'):.0f} pts, get {tot(get, 'proj_ros'):.0f} pts "
            f"(net {tot(get, 'proj_ros') - tot(give, 'proj_ros'):+.0f}).\n"
            f"This week: give {tot(give, 'proj_week'):.1f}, get {tot(get, 'proj_week'):.1f} "
            f"(net {tot(get, 'proj_week') - tot(give, 'proj_week'):+.1f}).\n"
            "Raw totals ignore lineup slots: a 2-for-1 also frees or costs a roster spot, "
            "so value the freed spot at the best free agent's projection (run `players`).\n")
    _emit(txt, a.out)


def cmd_backtest(a):
    from .tune import run_backtest_report
    run_backtest_report(Path(a.out or REPORTS / "backtest.md"), quick=a.quick)


def main(argv=None):
    p = argparse.ArgumentParser(prog="fmodel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--date", default=str(date.today()), help="as-of date (YYYY-MM-DD)")
        sp.add_argument("--roster", default=str(ROOT / "roster.toml"))
        sp.add_argument("--refresh", action="store_true", help="re-download this season's data")
        sp.add_argument("--out", help="also save the report to this file")

    sp = sub.add_parser("fetch"); sp.set_defaults(fn=cmd_fetch)
    sp = sub.add_parser("roster"); common(sp); sp.set_defaults(fn=cmd_roster)
    sp = sub.add_parser("players"); common(sp)
    sp.add_argument("--pos", choices=["F", "D", "G", "f", "d", "g"])
    sp.add_argument("--top", type=int, default=25)
    sp.add_argument("--sort", choices=["week", "ros", "rate"], default="ros")
    sp.add_argument("--active-days", type=int, default=21, help="only players who played in the last N days")
    sp.add_argument("--include-rostered", action="store_true")
    sp.set_defaults(fn=cmd_players)
    sp = sub.add_parser("compare"); common(sp); sp.add_argument("names", nargs="+"); sp.set_defaults(fn=cmd_compare)
    sp = sub.add_parser("trade"); common(sp)
    sp.add_argument("--give", required=True, help="comma-separated names")
    sp.add_argument("--get", required=True, help="comma-separated names")
    sp.set_defaults(fn=cmd_trade)
    sp = sub.add_parser("backtest"); sp.add_argument("--out"); sp.add_argument("--quick", action="store_true")
    sp.set_defaults(fn=cmd_backtest)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
