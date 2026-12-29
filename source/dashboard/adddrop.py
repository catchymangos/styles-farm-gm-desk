"""Add/drop scan: every live free agent against every droppable player on Styles Farm.

    python dashboard/adddrop.py                      # as of today, writes reports/adddrop-<date>.md
    python dashboard/adddrop.py --date 2026-12-02 --adds-used 2 --out-days 10

Availability comes ONLY from ESPN (never from the NHL table minus roster.toml, which is how a rostered
Werenski once showed up as a free agent):
  dashboard/espn/scan/roster.json     raw Flaim get_roster for team 5 (falls back to dashboard/espn/roster.json)
  dashboard/espn/scan/fa_*.json       raw Flaim get_free_agents pages (one per position: C, LW, RW, D, G)
  dashboard/espn/league/others.json   the other five rosters (used to flag model-relevant players that are
                                      on no roster and on no FA page: "verify in ESPN", never recommended)

Method
  Each player gets a value for every remaining day of the season: model pts/gm (fmodel, re-stacked) x
  availability on days his NHL team plays (goalies: pts/start x start share). Players listed IR/Out count 0
  for --out-days, then return. Players who dressed for their team's last game use the
  learned chance of dressing (fmodel/pickup.py); ESPN-active players not back yet count as 90%+ available.
  A roster is scored by a daily lineup simulation: each day, best 9 F + 5 D + 1 UTIL skater + 2 G of the
  players with a game, so bench depth only counts on nights a starter is idle. Every add x drop swap is
  scored as the change in lineup points over three horizons: rest of this matchup week, next week, and
  rest of season. That is what makes slot crunches, off-night value and IR timing visible.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from build import ESPN, TEAM_FIX, espn_ppg, player_row  # noqa: E402
from fmodel.cli import _week_bounds, build_table  # noqa: E402
from fmodel.config import LINEUP  # noqa: E402
from fmodel.players import norm  # noqa: E402
import scout  # noqa: E402

SCAN = ESPN / "scan"
REPORTS = HERE.parent / "reports"
OUT = {"IR", "Out", "O", "OUT", "Suspension", "SUSPENSION", "INJURY_RESERVE"}
MIN_GP, MIN_GS = 10, 5          # sample needed before a player can be the add or the drop
ROS_UPGRADE = 10.0              # rest-of-season gain for a long-term move
STREAM_WEEK = 2.0               # this/next-week gain for a stream
STREAM_ROS_FLOOR = -3.0         # a stream may not cost more than this rest of season
PPG_GUARD = 0.25                # add may score at most this much less than the drop this season (ESPN pts/gm)


# ---------- ESPN inputs ----------

def _raw_player(p: dict, state: str, slot: str = "") -> dict:
    ppg, gp = espn_ppg(p.get("stats", {}), p["position"])
    if ppg is None and p.get("pointsPerGame") is not None and gp:
        ppg = p["pointsPerGame"]
    return dict(name=p["name"], team=p.get("proTeam") or p.get("team"), pos=p["position"], slot=slot,
                injury=p.get("injuryStatus") or "", espn_ppg=ppg, espn_gp=gp, owned=p.get("percentOwned"),
                state=state)


def load_mine() -> list[dict]:
    # Always the daily roster pull (espn/roster.json). A separate scan/roster.json was days old on 12-09.
    d = json.loads((ESPN / "roster.json").read_text())
    if "data" in d:
        return [_raw_player(p, "mine", p["lineupSlot"]) for p in d["data"]["roster"]]
    from build import load_roster  # compact format
    return [dict(r, state="mine") for r in load_roster()]


def load_pool() -> tuple[list[dict], dict]:
    import fresh
    seen, out, meta = set(), [], {}
    taken = fresh.taken()  # claimed since the pull (league rosters / transactions)
    meta["pulled"] = fresh.check()["pulled"]["scan"] or "unknown"
    for f in sorted(SCAN.glob("fa_*.json")):
        d = json.loads(f.read_text())["data"]
        meta[d.get("position", f.stem)] = len(d["freeAgents"])
        for p in d["freeAgents"]:
            st = p.get("acquisitionState") or ""
            if st not in ("free_agent", "waivers"):
                continue
            k = norm(p["name"])
            if k in seen or k in taken:
                continue
            seen.add(k)
            out.append(_raw_player(p, st))
    return out, meta


def league_names() -> set[str]:
    f = ESPN / "league" / "others.json"
    if not f.exists():
        return set()
    d = json.loads(f.read_text())
    return {norm(r[0]) for t in d["teams"].values() for r in t["skaters"] + t["goalies"]}


# ---------- daily value matrix ----------

def _dress_chance(r: dict, days: pd.DatetimeIndex, out: bool):
    """Chance a skater dresses on each day: the learned forecast (fmodel/pickup.py), this week's for the first
    7 days and the rest-of-season one after. It was tested on players who dressed for their team's last game, so
    anyone out, or listed healthy but not back yet, keeps the plain 90%: games already missed are not held
    against him."""
    if out or not r.get("dressed_last") or r.get("avail_ros") is None:
        return 0.9 if out else max(r.get("avail") or 0.0, 0.9)
    return np.where(days < days[0] + pd.Timedelta(days=7), r["avail_week"], r["avail_ros"])


def start_chance(r: dict, days: pd.DatetimeIndex) -> np.ndarray:
    """Chance a goalie starts each of his team's games: the learned forecast (fmodel/goalies.py), this week's for the
    first 7 days and the rest-of-season one after. Rows without it use the share of his team's last 10 starts."""
    recent = r.get("start_share") or 0.0
    wk, ros = (recent if r.get(k) is None else r[k] for k in ("share_week", "share_ros"))
    return np.where(days < days[0] + pd.Timedelta(days=7), wk, ros)


def value_matrix(rows: list[dict], sched: pd.DataFrame, days: pd.DatetimeIndex, out_days: int,
                 overrides: dict[str, int] | None = None) -> np.ndarray:
    """V[i, d] = expected fantasy points player i adds on day d if in the lineup."""
    overrides = {norm(k): v for k, v in (overrides or {}).items()}
    plays = {t: set(g["date"]) for t, g in sched.groupby("team")}
    V = np.zeros((len(rows), len(days)))
    for i, r in enumerate(rows):
        if not r.get("model"):
            continue
        tdays = plays.get(r["model_team"], set())
        mask = np.array([d in tdays for d in days])
        miss = overrides.get(norm(r["name"]), out_days if r.get("injury") in OUT else 0)
        if r["kind"] == "G":
            per = r["rate"] or 0.0  # pts/start x rest-of-season start share = pts per team game
            if r.get("share_ros"):
                per = per / r["share_ros"] * start_chance(r, days)
        else:
            per = (r["rate"] or 0.0) * _dress_chance(r, days, bool(miss))
        V[i] = mask * per
        if miss:
            V[i, days < days[0] + pd.Timedelta(days=miss)] = 0.0
    return V


def goalie_points_confirmed(V: np.ndarray, share: np.ndarray, teams: list[str]) -> np.ndarray:
    """Expected daily points from the 2 goalie slots when you set goalies AFTER starters are confirmed.

    V[i, d] is goalie i's expected points per team game (pts/start x start share), so pts/start = V / share.
    share is one number per goalie, or one per goalie and day.
    Each night a goalie starts with probability share (two goalies from one NHL team never both start);
    you then play the best two who actually start. Averaging over every start/no-start combination gives
    more than "top two by expected value" whenever you hold 3+ goalies: the extra goalies fill the nights
    a top-two goalie sits. With 2 goalies on different teams both methods agree.
    """
    n, days = V.shape
    if n == 0:
        return np.zeros(days)
    sh = np.asarray(share, float)
    sh = np.clip(sh[:, None] if sh.ndim == 1 else sh, 0.01, 1.0)
    per_start = V / sh
    p = np.where(V > 0, sh, 0.0)
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(teams):
        groups.setdefault(t, []).append(i)
    # options per NHL team: one of its goalies starts, or none of yours does
    opts = []
    for idx in groups.values():
        none = 1.0 - p[idx].sum(axis=0)
        opts.append([(np.clip(none, 0, 1), None)] + [(p[i], i) for i in idx])
    total = np.zeros(days)
    import itertools
    for combo in itertools.product(*opts):
        prob = np.ones(days)
        starters = []
        for pr, i in combo:
            prob = prob * pr
            if i is not None:
                starters.append(per_start[i])
        if not starters:
            continue
        s = -np.sort(-np.vstack(starters), axis=0)
        total += prob * s[:LINEUP["G"]].sum(axis=0)
    return total


def lineup_points(V: np.ndarray, kinds: np.ndarray, g_points: np.ndarray | None = None) -> np.ndarray:
    """Daily best-lineup points (9 F, 5 D, 1 UTIL skater, 2 G) for one roster. Returns per-day totals.
    g_points, when given, replaces the goalie part (see goalie_points_confirmed)."""
    def top(k, n):
        sub = V[kinds == k]
        if sub.shape[0] == 0:
            return np.zeros(V.shape[1]), np.zeros(V.shape[1])
        s = -np.sort(-sub, axis=0)
        best = s[:n].sum(axis=0)
        nxt = s[n] if s.shape[0] > n else np.zeros(V.shape[1])
        return best, nxt
    f, f_next = top("F", LINEUP["F"])
    d, d_next = top("D", LINEUP["D"])
    g = g_points if g_points is not None else top("G", LINEUP["G"])[0]
    return f + d + g + np.maximum(f_next, d_next)


# ---------- guards ----------

def _sample_ok(r: dict) -> bool:
    return (r.get("espn_gp") or 0) >= (MIN_GS if r["kind"] == "G" else MIN_GP)


def _per(r: dict) -> str:
    return "per start" if r["kind"] == "G" else "per game"


def blockers(a: dict, d: dict) -> list[str]:
    """Reasons a move may not be recommended (it goes to the watch list instead). Full sentences without the
    final period, since the page and the report both quote them."""
    out = []
    pa, pd_ = a.get("espn_ppg"), d.get("espn_ppg")
    same = (a["kind"] == "G") == (d["kind"] == "G")
    if not _sample_ok(a):
        n = a.get("espn_gp") or 0
        out.append(f"{a['name']} has {'started' if a['kind'] == 'G' else 'played'} only {n} game{'s' if n != 1 else ''} "
                   f"this season, too few to trust (the bar is {MIN_GS if a['kind'] == 'G' else MIN_GP})")
    if same and pa is not None and pd_ is not None and pa < pd_ - PPG_GUARD:
        out.append(f"{d['name']} averages more fantasy points {_per(d)} this season than {a['name']} ({_f(pd_)} vs {_f(pa)})")
    if not _sample_ok(d) and same and pd_ is not None and (pa is None or pd_ >= pa):
        out.append(f"{d['name']} has {'started' if d['kind'] == 'G' else 'played'} only {d.get('espn_gp') or 0} games but averages "
                   f"{_f(pd_)} fantasy points {_per(d)}, so cutting him now is premature")
    if d.get("flag", "").startswith("BUY-LOW") and (pa is None or pd_ is None or pa < pd_ + PPG_GUARD):
        out.append(f"{d['name']} is shooting well below his three-year norm, so cutting him now sells low")
    return out


def cautions(a: dict, d: dict) -> list[str]:
    out = []
    if "G" in (a["kind"], d["kind"]):
        out.append("goalie projections barely beat chance in backtests (correlation about 0.1 per start), so check who is confirmed to start before acting")
    if a.get("flag", "").startswith("SELL-HIGH"):
        out.append(f"{a['name']}'s shooting percentage is well above his three-year norm, so expect fewer goals")
    if a.get("state") == "waivers":
        out.append(f"{a['name']} is on waivers: a 1-day claim, not an instant add")
    if a.get("injury") not in ("", "Active", "ACTIVE", None):
        out.append(f"ESPN lists {a['name']} as {a['injury']}")
    return out


# ---------- scan ----------

def scan(as_of: pd.Timestamp, out_days: int, refresh: bool, overrides: dict[str, int], plan_steps: int) -> dict:
    table, ctx = build_table(as_of, refresh)
    sched = ctx["sched"]
    week_end = ctx["week_end"]
    nxt = pd.Series(dtype=float)
    mine = [player_row(r, table, None, nxt) | {"slot": r["slot"], "state": "mine"} for r in load_mine()]
    my_keys = {norm(r["name"]) for r in mine}
    pool_raw, meta = load_pool()
    pool = [player_row(r, table, None, nxt) | {"state": r["state"]} for r in pool_raw if norm(r["name"]) not in my_keys]

    season_end = sched["date"].max() + pd.Timedelta(days=1)
    days = pd.date_range(as_of.normalize(), season_end - pd.Timedelta(days=1), freq="D")
    rows = mine + pool
    V = value_matrix(rows, sched, days, out_days, overrides)
    kinds = np.array([r["kind"] for r in rows])
    n_mine = len(mine)
    active = [i for i, r in enumerate(mine) if r.get("slot") != "IR"]
    ir_slot = [i for i, r in enumerate(mine) if r.get("slot") == "IR"]
    horizons = {
        "week": days < week_end,
        "next": (days >= week_end) & (days < week_end + pd.Timedelta(days=7)),
        "ros": np.ones(len(days), bool),
    }

    def score(idx):
        per_day = lineup_points(V[idx], kinds[idx])
        return {h: float(per_day[m].sum()) for h, m in horizons.items()}

    def all_moves(roster, adds):
        base = score(roster)
        out = []
        n_g = sum(kinds[j] == "G" for j in roster)
        for a in adds:
            for dr in roster:
                if kinds[dr] == "G" and kinds[a] != "G" and n_g <= LINEUP["G"]:
                    continue  # never leave fewer goalies than goalie slots
                s = score([j for j in roster if j != dr] + [a])
                out.append(dict(add=a, drop=dr, **{f"d_{h}": s[h] - base[h] for h in base}))
        return base, pd.DataFrame(out)

    adds = [a for a in range(n_mine, len(rows)) if rows[a].get("model")]
    base, mv = all_moves(active, adds)
    mv["blocked"] = [bool(blockers(rows[a], rows[d])) for a, d in zip(mv["add"], mv["drop"])]
    marg = {}
    for i in active:  # lineup points lost if he were simply removed
        s = score([j for j in active if j != i])
        marg[i] = {h: base[h] - s[h] for h in base}

    # sequential plan: take the best unblocked rest-of-season move, re-score the new roster, repeat
    plan, roster, left = [], list(active), list(adds)
    for _ in range(plan_steps):
        _, m = all_moves(roster, left)
        m = m[[not blockers(rows[a], rows[d]) for a, d in zip(m["add"], m["drop"])]]
        m = m[m["d_ros"] >= ROS_UPGRADE].sort_values("d_ros", ascending=False)
        if m.empty:
            break
        o = m.iloc[0]
        alts = m[(m["drop"] == o["drop"]) & (m["add"] != o["add"])].head(4)
        plan.append(o.to_dict() | {"alts": alts.to_dict("records")})
        roster = [j for j in roster if j != int(o["drop"])] + [int(o["add"])]
        left.remove(int(o["add"]))
    # streams are judged on top of the plan (the roster you'd actually have)
    _, post = all_moves(roster, left)
    post["blocked"] = [bool(blockers(rows[a], rows[d])) for a, d in zip(post["add"], post["drop"])]

    # players the model rates on no league roster and on no FA page: availability unknown
    taken = league_names() | my_keys | {norm(r["name"]) for r in pool_raw}
    recent = table[(table["last_date"] >= as_of - pd.Timedelta(days=14)) & (table["value"] >= 1.6)]
    unlisted = recent[~recent["name"].map(norm).isin(taken)].sort_values("value", ascending=False)
    try:  # scouting evidence for the players in the plan
        who = [rows[int(o[k])] for o in plan for k in ("add", "drop")]
        scout_rep = scout.build([], [], table, ctx, as_of, only=[w for w in who if w.get("model")])
    except Exception as e:  # noqa: BLE001
        print("Scout evidence unavailable:", e, file=sys.stderr)
        scout_rep = None
    return dict(scout=scout_rep, rows=rows, n_mine=n_mine, active=active, ir_slot=ir_slot, base=base, marg=marg, moves=mv,
                plan=plan, post=post, unlisted=unlisted.head(12), meta=meta, as_of=as_of, week_end=week_end, days=days)


# ---------- report ----------

def _f(x, d=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _who(r: dict) -> str:
    inj = "" if r.get("injury") in ("", "Active", "ACTIVE", None) else f" [{r['injury']}]"
    return f"{r['name']} ({r.get('model_team') or r['team']} {r['pos']}){inj}"


def _stats(r: dict) -> str:
    g = "GS" if r["kind"] == "G" else "GP"
    m = r.get("proj_fp_start") if r["kind"] == "G" else r.get("rate")
    unit = "/start" if r["kind"] == "G" else "/gm"
    extra = f", start share ahead {r['share_ros']:.0%}" if r["kind"] == "G" and r.get("share_ros") is not None else ""
    return f"ESPN {_f(r.get('espn_ppg'))}{unit} in {r.get('espn_gp') or 0} {g}, model {_f(m)}{unit}{extra}"


def render(r: dict, adds_used: int, adds_cap: int = 7) -> str:
    rows, mv = r["rows"], r["moves"]
    R = lambda i: rows[int(i)]  # noqa: E731
    wk_last = (r["week_end"] - pd.Timedelta(days=1)).date()
    L = [f"# Add/drop scan as of {r['as_of'].date()}\n\n",
         f"Current week runs to {wk_last}. Acquisitions used this week: {adds_used} of {adds_cap}. "
         f"Free-agent pages pulled: {', '.join(f'{k} {v}' for k, v in r['meta'].items())}. "
         "Gains are lineup points from a daily best-lineup simulation (9 F, 5 D, 1 UTIL, 2 G), "
         "so a bench player only counts on nights a starter sits.\n"]

    def line(o, keys):
        a, d = R(o["add"]), R(o["drop"])
        gains = ", ".join(f"{lbl} {o[k]:+.1f}" for k, lbl in keys)
        notes = blockers(a, d) + cautions(a, d)
        return (f"- **Add {_who(a)}, drop {d['name']}**: {gains}. {a['name']}: {_stats(a)}. "
                f"{d['name']}: {_stats(d)}." + (f" Check: {'; '.join(notes)}." if notes else "") + "\n")

    every = [("d_ros", "ROS"), ("d_week", "this wk"), ("d_next", "next wk")]

    L.append("\n## 1. Recommended plan (best move, re-scored after each)\n\n")
    for k, o in enumerate(r["plan"], 1):
        L.append(f"{k}. " + line(o, every)[2:])
        if o["alts"]:
            L.append("   Other adds for the same drop: " + "; ".join(
                f"{R(x['add'])['name']} ({R(x['add'])['pos']}, ESPN {_f(R(x['add']).get('espn_ppg'))} in "
                f"{R(x['add']).get('espn_gp') or 0} GP, ROS {x['d_ros']:+.0f})" for x in o["alts"]) + ".\n")
    if not r["plan"]:
        L.append("_No move clears +10 rest of season without a guard objection. Hold._\n")
    if r["plan"] and r.get("scout"):
        L.append("\n### Scout evidence for the plan (last 5 games under league scoring, role, luck)\n\n")
        for k, o in enumerate(r["plan"], 1):
            a, d = R(o["add"]), R(o["drop"])
            L.append(f"**{k}. {a['name']} for {d['name']}**\n\n")
            for p in (a, d):
                L.extend(scout.text_report(p["name"], r["scout"]["players"].get(p["name"])))
            L.append("\n")
        if r["scout"]["errors"]:
            L.append(f"_Scout sources unavailable: {'; '.join(r['scout']['errors'])}._\n")

    L.append("\n## 2. Your roster, weakest first (lineup points lost if removed)\n\n")
    L.append("| Player | Season | Rest of week | Next week | Rest of season | Flag |\n|---|---|---|---|---|---|\n")
    for i in sorted(r["active"], key=lambda i: r["marg"][i]["ros"]):
        p, m = R(i), r["marg"][i]
        L.append(f"| {_who(p)} | {_stats(p)} | {m['week']:.1f} | {m['next']:.1f} | {m['ros']:.0f} | {p.get('flag') or ''} |\n")
    irs = [R(i) for i in r["active"] if R(i).get("injury") in OUT]
    if irs:
        held = ", ".join(R(i)["name"] for i in r["ir_slot"]) or "empty"
        L.append(f"\nInjured players in active slots: {', '.join(p['name'] for p in irs)}. IR slot holds: {held}.\n")

    def best_per_add(df, key):
        return df.sort_values(key, ascending=False).drop_duplicates("add")

    ok = r["post"][~r["post"]["blocked"]]
    L.append("\n## 3. Streams on top of the plan (cost at most 3 points rest of season)\n")
    for key, lbl in (("d_week", "this week"), ("d_next", "next week")):
        st = best_per_add(ok[(ok[key] >= STREAM_WEEK) & (ok["d_ros"] >= STREAM_ROS_FLOOR)], key).head(5)
        L.append(f"\n**{lbl.capitalize()}**\n\n")
        L.extend(line(o, [(key, lbl), ("d_ros", "ROS")]) for _, o in st.iterrows())
        if st.empty:
            L.append(f"_None worth an acquisition {lbl}._\n")

    L.append("\n## 4. Blocked by a guard (model likes the swap; real stats or sample say wait)\n\n")
    w = best_per_add(mv[mv["blocked"] & (mv["d_ros"] >= ROS_UPGRADE)], "d_ros").head(6)
    L.extend(line(o, [("d_ros", "ROS")]) for _, o in w.iterrows())
    if w.empty:
        L.append("_None._\n")

    stash = [p for p in rows[r["n_mine"]:] if p.get("model") and p.get("injury") in OUT and p["kind"] != "G"
             and (p.get("rate") or 0) >= 1.8]
    L.append("\n## 5. Injured free agents worth an IR stash (model 1.80+ pts/gm)\n\n")
    for p in sorted(stash, key=lambda p: -(p.get("rate") or 0))[:5]:
        L.append(f"- {_who(p)}: {_stats(p)}. Needs a free IR slot.\n")
    if not stash:
        L.append("_None._\n")

    u = r["unlisted"]
    L.append("\n## 6. On no league roster and no free-agent page (check ESPN; never recommended)\n\n")
    L.append((", ".join(f"{n} ({t} {p}, model {v:.2f})" for n, t, p, v in
                        zip(u["name"], u["team"], u["pos"], u["value"])) if len(u) else "_None._") + "\n")
    L.append("\n_ESPN's undroppable list is not exposed through the connector: confirm each drop is allowed in ESPN._\n")
    return "".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=str(date.today()))
    ap.add_argument("--adds-used", type=int, default=0, help="acquisitions already used this matchup")
    ap.add_argument("--out-days", type=int, default=10, help="days an IR/Out player is assumed to miss")
    ap.add_argument("--injury", action="append", default=[], metavar="NAME=DAYS",
                    help="expected days out for one player (from injury news); 0 = healthy")
    ap.add_argument("--plan", type=int, default=3, help="max moves in the sequential plan")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", help="report path (default reports/adddrop-<date>.md)")
    ap.add_argument("--csv", help="also save the full add x drop matrix here")
    a = ap.parse_args(argv)
    overrides = {k.strip(): int(v) for k, v in (x.rsplit("=", 1) for x in a.injury)}
    steps = max(0, min(a.plan, 7 - a.adds_used))
    res = scan(pd.Timestamp(a.date), a.out_days, a.refresh, overrides, steps)
    txt = render(res, a.adds_used)
    out = Path(a.out or REPORTS / f"adddrop-{a.date}.md")
    out.write_text(txt)
    if a.csv:
        rows = res["rows"]
        m = res["moves"].assign(add=lambda d: d["add"].map(lambda i: rows[i]["name"]),
                                drop=lambda d: d["drop"].map(lambda i: rows[i]["name"]))
        m.sort_values("d_ros", ascending=False).to_csv(a.csv, index=False)
    print(txt)
    print(f"[saved {out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
