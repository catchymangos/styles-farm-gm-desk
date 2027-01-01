"""Player search for the GM Desk: a recommendation for any player you look up.

Called by build.py (no extra step). It answers, for every player in today's ESPN pull:
  your player      Keep / Replace (with the free agent named) / Hold on IR, plus what he could bring back in a trade
  free agent       Add (with the drop named) / Stream (this or next week) / Watch (a guard blocks it) / Stash / Pass
  other team's     Trade for (with a 1-for-1 or 2-for-1 offer) / Not a fit
  not in the pull  no verdict: stats only, "check ESPN" (availability never comes from the NHL table)

Method (the same as the add/drop scan, dashboard/adddrop.py)
  Every player gets a value for each remaining day of the season: model pts/gm x availability on days his
  team plays (goalies: pts/start x start share). A roster is scored by a daily best-lineup simulation
  (9 F, 5 D, 1 UTIL, 2 G), so a bench player only counts on nights a starter is idle. A move is the change
  in lineup points over three horizons: rest of this matchup week, next week, rest of season.
  Guards (adddrop.blockers): add needs 10 GP (5 GS), may not score more than 0.25 ESPN pts/gm less than the
  drop this season, never sell a BUY-LOW, and a strong small sample is not cut.
  Trades: my side and theirs are both scored with the same simulation. An offer must gain Styles Farm
  10+ rest-of-season points and must not make the other team's best lineup worse, both by the model and
  by this season's actual ESPN pts/gm (what the other manager sees). In a 2-for-1 Styles Farm fills the
  open spot with the best free agent; the other team drops its least valuable player.
Nothing is estimated: a number that is missing stays None and the text says so.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from adddrop import (OUT, ROS_UPGRADE, STREAM_ROS_FLOOR, STREAM_WEEK, blockers, cautions,  # noqa: E402
                     goalie_points_confirmed, lineup_points, start_chance, value_matrix)
from fmodel.config import LINEUP  # noqa: E402
from fmodel.players import norm  # noqa: E402

TRADE_MIN = 10.0      # rest-of-season gain an offer must bring Styles Farm
STASH_RATE = 1.8      # injured free agent worth an IR stash (model pts/gm), as in the add/drop report
OUT_DAYS = 10         # days an IR/Out player is assumed to miss (adddrop default)
FILL_CANDIDATES = 3   # free agents tried for the open spot a 2-for-1 leaves
PLAN_STEPS = 7        # moves assumed made before any other call (at most the 7 adds per matchup)
GOALIE_MAX = 4        # ESPN position limit in this league (get_league_info positionLimits: 4 goalies)
# How goalie slots are scored. "confirmed": you set goalies after starters are announced (the game-day alerts
# make that possible), so a 3rd/4th goalie fills the nights a top-two goalie sits. "expected": top two goalies
# by expected points each day, blind to who starts (the old method; undervalues goalie depth).
GOALIE_MODE = "confirmed"
STAR_GAP = 0.25       # in a 2-for-1 they must get one player within this many pts/gm of the one they give (no two-scrubs-for-a-star)


def _f(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _s(x, d=0):
    x = math.floor(abs(x) * 10 ** d + 0.5) / 10 ** d * (1 if x >= 0 else -1) + 0.0  # half away from zero, like the page
    return ("+" if x > 0 else "−" if x < 0 else "±") + f"{abs(x):.{d}f}"


def _last(n: str) -> str:
    return n.split(" ", 1)[1] if " " in n else n


def _unit(r):
    return "pts/start" if r["kind"] == "G" else "pts/gm"


def _gp(r):
    n = r.get("espn_gp") or 0
    return f"{n} {'start' if r['kind'] == 'G' else 'game'}{'' if n == 1 else 's'}"


def _season(r) -> str:
    """'1.84 pts/gm in 31 GP' from ESPN's own season totals under league scoring."""
    if r.get("espn_ppg") is None:
        return "no ESPN season stats"
    return f"{_f(r['espn_ppg'])} fantasy {_unit(r)} in {_gp(r)} this season"


def _model(r):
    return r.get("proj_fp_start") if r["kind"] == "G" else r.get("rate")


def _hurt(r):
    return r.get("injury") in OUT


def _conf(gain: float, a: dict, d: dict) -> str:
    """strong / lean / marginal, like the Moves cards. Goalie moves never above lean."""
    score = 2 if gain >= 40 else 1 if gain >= 20 else 0
    if a.get("espn_ppg") is not None and d.get("espn_ppg") is not None:
        score += 1 if a["espn_ppg"] >= d["espn_ppg"] else -1
    if (a.get("espn_gp") or 0) < 15:
        score -= 1
    if (a.get("flag") or "").startswith("SELL-HIGH"):
        score -= 1
    label = "strong" if score >= 3 else "lean" if score >= 1 else "marginal"
    if "G" in (a["kind"], d["kind"]) and label == "strong":
        label = "lean"
    return label


class Sim:
    """Daily best-lineup simulation over all rows (mine, free agents, other teams)."""

    def __init__(self, rows, sched, as_of, week_end, paper=False):
        season_end = sched["date"].max() + pd.Timedelta(days=1)
        self.days = pd.date_range(as_of.normalize(), season_end - pd.Timedelta(days=1), freq="D")
        src = rows
        if paper:  # what a human manager sees: this season's ESPN pts/gm instead of the model
            src = []
            for r in rows:
                q = dict(r)
                if r.get("model") and r.get("espn_ppg") is not None:
                    q["rate"] = r["espn_ppg"] * (r.get("share_ros") or r.get("start_share") or 0) if r["kind"] == "G" else r["espn_ppg"]
                src.append(q)
        self.V = value_matrix(src, sched, self.days, OUT_DAYS)
        self.kinds = np.array([r["kind"] for r in rows])
        self.share = np.array([start_chance(r, self.days) if r["kind"] == "G" else np.ones(len(self.days)) for r in rows])
        self.team = [r.get("model_team") or r.get("team") or "" for r in rows]
        self._g: dict = {}
        self.masks = {"week": np.asarray(self.days < week_end),
                      "next": np.asarray((self.days >= week_end) & (self.days < week_end + pd.Timedelta(days=7))),
                      "ros": np.ones(len(self.days), bool)}
        self._cache: dict = {}

    def score(self, idx) -> dict:
        key = tuple(sorted(idx))
        if key not in self._cache:
            per_day = lineup_points(self.V[list(key)], self.kinds[list(key)], self.goalies(key))
            self._cache[key] = {h: float(per_day[m].sum()) for h, m in self.masks.items()}
        return self._cache[key]

    def goalies(self, key):
        """Goalie-slot points for this roster's goalies, cached by goalie set (skater swaps reuse it)."""
        if GOALIE_MODE != "confirmed":
            return None
        g = tuple(j for j in key if self.kinds[j] == "G")
        if g not in self._g:
            self._g[g] = goalie_points_confirmed(self.V[list(g)], self.share[list(g)], [self.team[j] for j in g])
        return self._g[g]

    def delta(self, new, old) -> dict:
        a, b = self.score(new), self.score(old)
        return {h: a[h] - b[h] for h in a}


def _n_goalies(sim, idx):
    return int(sum(sim.kinds[j] == "G" for j in idx))


def build(mine: list[dict], fas: list[dict], league: dict[str, list[dict]], table: pd.DataFrame, ctx: dict,
          as_of, pulled: dict | None = None, weekly: list[dict] | None = None) -> dict:
    """{"recs": {name: rec}, "league": [rows on other teams], "unlisted": [...], "ranks": ..., "notes": ...}"""
    as_of = pd.Timestamp(as_of)
    sched, week_end = ctx["sched"], ctx["week_end"]
    rows: list[dict] = []
    owner: list[str] = []
    for r in mine:
        rows.append(r); owner.append("Styles Farm")
    for r in fas:
        rows.append(r); owner.append("")
    teams = {}
    for t, rs in league.items():
        if t == "Styles Farm":
            continue
        teams[t] = []
        for r in rs:
            teams[t].append(len(rows)); rows.append(r); owner.append(t)
    sim = Sim(rows, sched, as_of, week_end)
    paper = Sim(rows, sched, as_of, week_end, paper=True)
    n_mine = len(mine)
    my_all = list(range(n_mine))
    active = [i for i in my_all if rows[i].get("slot") != "IR"]
    ir_used = [i for i in my_all if rows[i].get("slot") == "IR"]
    fa_idx = [i for i in range(n_mine, n_mine + len(fas)) if rows[i].get("model")]
    base = sim.score(active)

    # ---- every free-agent add x every drop (the add/drop scan's matrix) ----
    def all_moves(roster, adds):
        out = []
        n_g = _n_goalies(sim, roster)
        for a in adds:
            for d in roster:
                if not rows[d].get("model"):
                    continue  # no model data means no evidence he's expendable: never suggested as a drop
                if sim.kinds[d] == "G" and sim.kinds[a] != "G" and n_g <= LINEUP["G"]:
                    continue  # never leave fewer goalies than goalie slots
                if sim.kinds[a] == "G" and sim.kinds[d] != "G" and n_g >= GOALIE_MAX:
                    continue  # ESPN allows at most 4 goalies on a roster in this league
                new = [j for j in roster if j != d] + [a]
                out.append((a, d, sim.delta(new, roster), blockers(rows[a], rows[d])))
        return out

    healthy_fa = [a for a in fa_idx if not _hurt(rows[a])]  # injured free agents are stash calls, not swaps
    moves_now = all_moves(active, healthy_fa)
    vsum = {j: float(sim.V[j].sum()) for j in range(len(rows))}
    marg = {}
    for i in active:
        s = sim.score([j for j in active if j != i])
        marg[i] = {h: base[h] - s[h] for h in base}

    # weekly: the moves of the weekly GM plan (gm_plan.py), in order. When given they ARE the plan, and no call
    # on the page offers another add: a player who would help but isn't in it gets "Not this week".
    # ---- the plan: best unblocked rest-of-season move, re-scored after each (as adddrop.py) ----
    # Every other call is made on top of it, so two players never claim the same roster spot
    # (with four goalies on the roster, almost any free agent "beats" the fourth goalie).
    plan, plan_alts, post, left = [], [], list(active), list(healthy_fa)
    pre_roster = []
    ids = {r["name"]: j for j, r in reversed(list(enumerate(rows)))}
    for m in [m for m in weekly or [] if not m.get("small")]:   # optional swaps are not counted on
        a, d = ids.get(m["add"]), ids.get(m["drop"])
        if a is None or d not in post:
            continue
        new = [j for j in post if j != d] + [a]
        plan.append((a, d, sim.delta(new, post)))
        pre_roster.append(list(post))
        plan_alts.append([])
        post = new
        if a in left:
            left.remove(a)
    for _ in range(PLAN_STEPS if weekly is None else 0):
        m = [o for o in all_moves(post, left) if not o[3] and o[2]["ros"] >= ROS_UPGRADE]
        if not m:
            break
        # ties (e.g. two bench players who'd never play) go to dropping the less valuable player
        a, d, dd, _bl = max(m, key=lambda o: (round(o[2]["ros"], 1), -vsum[o[1]]))
        plan.append((a, d, dd))
        pre_roster.append(list(post))
        plan_alts.append(sorted([o for o in m if o[1] == d and o[0] != a], key=lambda o: -o[2]["ros"])[:2])
        post = [j for j in post if j != d] + [a]
        left.remove(a)
    moves_post = all_moves(post, left)

    # ---- trades, judged against the roster after the plan ----
    them_active = {t: [j for j in idx if rows[j].get("slot") != "IR"] for t, idx in teams.items()}
    open_fill = sorted(left, key=lambda a: -sim.score(post + [a])["ros"])[:FILL_CANDIDATES]

    def their_drop(idx):
        """The other manager cuts his least valuable player (lowest rest-of-season value) to make room."""
        return min(idx, key=lambda j: sim.V[j].sum())

    planned = [a for a, _, _ in plan]

    def offer_eval(t, give, get):
        """None when either roster would break the goalie limits. A player the plan drops can be offered too:
        he is already gone from `post`, so the deal brings back more than cutting him, and his planned add may go."""
        me_new = [j for j in post if j not in give] + list(get)
        th = them_active[t]
        th_new = [j for j in th if j not in get] + list(give)
        if len(give) > len(get):  # 2-for-1: they cut someone
            th_new.remove(their_drop(th_new))
        skip = None
        if len(me_new) < len(post):  # I fill the open spot with a free agent
            fills = [me_new + [f] for f in open_fill if f not in me_new] or [me_new]
            me_new = max(fills, key=lambda x: sim.score(x)["ros"])
        elif len(me_new) > len(post):  # no room for every planned add: leave out the one that matters least
            skip = max((a for a in planned if a in me_new), key=lambda a: sim.score([j for j in me_new if j != a])["ros"])
            me_new.remove(skip)
        if not LINEUP["G"] <= _n_goalies(sim, me_new) <= GOALIE_MAX or _n_goalies(sim, th_new) > max(GOALIE_MAX, _n_goalies(sim, th)):
            return None
        me = sim.delta(me_new, post)
        me_p = paper.delta(me_new, post)
        them = sim.delta(th_new, th)
        them_p = paper.delta(th_new, th)
        fill = [rows[j]["name"] for j in me_new if j in fa_set]
        fill = [f for f in fill if f not in plan_adds]
        return me, me_p, them, them_p, fill, rows[skip]["name"] if skip is not None else None

    fa_set = set(fa_idx)
    plan_adds = {rows[a]["name"] for a, _, _ in plan}
    offers_for = {}   # target -> best offer
    near_for = {}     # target -> best offer that failed a fairness test (for the explanation)
    all_offers = []   # every offer that passes, for the trade list
    free_gain = {}
    give_value = {}   # my player -> best 1-for-1 he brings back
    for t, th in them_active.items():
        for x in th:
            if not rows[x].get("model") or _hurt(rows[x]):
                continue
            fg = sim.delta(post + [x], post)["ros"]
            free_gain[x] = fg
            # hurt players are left out (nobody pays for them); players the plan drops are in: offer them before cutting them
            mine_ok = [g for g in active if rows[g].get("model") and not _hurt(rows[g])]
            singles = [(g,) for g in mine_ok]
            pairs = list(itertools.combinations(mine_ok, 2)) if fg >= TRADE_MIN else []
            for give in singles + pairs:
                if len(give) > 1 and not _headliner(rows, give, rows[x]):
                    continue
                ev = offer_eval(t, give, (x,))
                if ev is None:
                    continue
                me, me_p, them, them_p, fill, skip = ev
                rec = dict(team=t, give=[rows[g]["name"] for g in give], get=rows[x]["name"], fill=fill, skip=skip,
                           me=me, me_paper=me_p["ros"], them=them["ros"], them_paper=them_p["ros"])
                fair = them["ros"] >= 0 and them_p["ros"] >= 0
                if len(give) == 1 and fair and me["ros"] >= 0 and me_p["ros"] >= 0:
                    g = give[0]
                    if g not in give_value or me["ros"] > give_value[g]["me"]["ros"]:
                        give_value[g] = rec
                if me["ros"] < TRADE_MIN:
                    continue
                if fair and me_p["ros"] >= 0:
                    all_offers.append(rec)
                    cur = offers_for.get(x)
                    better = cur is None or me["ros"] > cur["me"]["ros"] + (2 if len(give) > len(cur["give"]) else 0)
                    if better:
                        offers_for[x] = rec
                else:
                    cur = near_for.get(x)
                    if cur is None or me["ros"] > cur["me"]["ros"]:
                        near_for[x] = rec

    # ---- league-wide ranks (model pts/gm and season pts/gm, players with 10+ GP / 5+ GS) ----
    def ranks(col, kind):
        t = table[(table["kind"] == kind) & (table["gp"].fillna(0) >= (5 if kind == "G" else 10))]
        if kind == "G":
            t = t[t["gs"].fillna(0) >= 5]
        return t[["name", "team", col]].dropna().sort_values(col, ascending=False).reset_index(drop=True)

    rank_tabs = {(k, c): ranks(c, k) for k in ("F", "D", "G")
                 for c in (("proj_fp_start", "fp_per_start_season") if k == "G" else ("proj_fpg", "fpg_season"))}

    def rank_of(r):
        out = {}
        if not r.get("model"):
            return out
        cols = ("proj_fp_start", "fp_per_start_season") if r["kind"] == "G" else ("proj_fpg", "fpg_season")
        for lbl, c in zip(("model", "season"), cols):
            t = rank_tabs[(r["kind"], c)]
            hit = t.index[(t["name"] == r["name"]) & (t["team"] == r.get("model_team"))]
            if len(hit):
                out[lbl] = [int(hit[0]) + 1, len(t)]
        return out

    # ---- per-player recommendations ----
    recs = {}
    kind_word = {"F": "forward", "D": "defenceman", "G": "goalie"}

    def index(moves):
        by_drop, by_add = {}, {}
        for a, d, dd, bl in moves:
            by_drop.setdefault(d, []).append((a, dd, bl))
            by_add.setdefault(a, []).append((d, dd, bl))
        return by_drop, by_add

    now_drop, now_add = index(moves_now)
    post_drop, post_add = index(moves_post)
    plan_by_add = {a: (k, d, dd) for k, (a, d, dd) in enumerate(plan, 1)}
    plan_by_drop = {d: (k, a, dd) for k, (a, d, dd) in enumerate(plan, 1)}
    P = dict(vsum=vsum, rows=rows, active=active, my_all=my_all, rank_of=rank_of, marg=marg, ir_used=ir_used, plan=plan, plan_by_add=plan_by_add,
             plan_by_drop=plan_by_drop, kind_word=kind_word, sim=sim,
             depth={d: _goalie_depth(sim, pre_roster[k - 1], d, a, rows) for k, (a, d, dd) in enumerate(plan, 1) if rows[d]["kind"] == "G" and rows[a]["kind"] != "G"})
    for i in my_all:
        r = rows[i]
        recs[r["name"]] = _rec_mine(i, r, P, post_drop.get(i, []), give_value.get(i)) | {"rank": rank_of(r), "side": "mine"}
    for a in range(n_mine, n_mine + len(fas)):
        r = rows[a]
        recs[r["name"]] = _rec_fa(a, r, P, post_add.get(a, []), now_add.get(a, [])) | {"rank": rank_of(r), "side": "fa"}
    for t, idx in teams.items():
        for x in idx:
            r = rows[x]
            recs[r["name"]] = _rec_other(x, r, t, P, offers_for.get(x), near_for.get(x), free_gain.get(x)) | {"rank": rank_of(r), "side": "team"}

    if weekly is not None:
        _weekly_calls(recs, weekly)

    # ---- players the model rates who are on no ESPN list in today's pull ----
    listed = {norm(r["name"]) for r in rows}
    cur = table[(table["gp"].fillna(0) >= 1) & ~table["name"].map(norm).isin(listed)]
    unl = []
    for _, m in cur.iterrows():
        g = m["kind"] == "G"
        rate = m["proj_fp_start"] if g else m["proj_fpg"]
        seas = m["fp_per_start_season"] if g else m["fpg_season"]
        row = dict(name=m["name"], team=m["team"], pos=m["pos"], kind=m["kind"], gp=int(m["gs"] if g else m["gp"] or 0),
                   season=_r(seas), model_rate=_r(rate), games_week=int(m["games_week"]), proj_ros=_r(m["proj_ros"], 1),
                   flag=m["flag"] or "", toi=None if g else _r(m["toi_proj"], 1))
        row["rank"] = rank_of(dict(row, model=True, model_team=m["team"]))
        unl.append(row)
    league_rows = [dict(rows[j], owner=t) for t, idx in teams.items() for j in idx]
    plan_out = [dict(step=k, add=rows[a]["name"], drop=rows[d]["name"], gains=_g(dd),
                     alts=[_alt(rows[o[0]], o[2]) for o in plan_alts[k - 1]]) for k, (a, d, dd) in enumerate(plan, 1)]
    try:
        import meta as _meta
        idx_by_team = {"Styles Farm": active, **{t: ix for t, ix in teams.items()}}
        meta_out = dict(history=_meta.history(), usage=_meta.usage(sim, rows, idx_by_team),
                        nights=_meta.light_nights(sim, active, sched), goalie_mode=GOALIE_MODE,
                        goalies=sorted(({"name": rows[i]["name"], "ros": round(marg[i]["ros"])} for i in active if rows[i]["kind"] == "G"),
                                       key=lambda x: -x["ros"]),
                        stream=_meta.stream_value(sim, post, [a for a in left if not _hurt(rows[a])], rows,
                                                  keep_out={a for a, _, _ in plan}),
                        nightly=_meta.nightly_stream(sim, post, {d for _, d, _ in plan} | {a for a, _, _ in plan},
                                                     [a for a in left if not _hurt(rows[a]) and rows[a].get("state") != "waivers"
                                                      and (rows[a].get("espn_gp") or 0) >= 10], rows),
                        plan_adds=len(plan))
    except Exception as e:  # noqa: BLE001
        meta_out = dict(error=str(e))
    from trades import shortlist
    offers = []
    cut = {rows[d]["name"] for _, d, _ in plan}
    for o in shortlist(all_offers):
        people = {n: next(q for q in rows if q["name"] == n) for n in [*o["give"], o["get"], *o["fill"][:1]]}
        offers.append(_trade_out(o) | dict(
            planned_drops=[g for g in o["give"] if g in cut],
            players={n: {k: q.get(k) for k in ("team", "pos", "kind", "espn_ppg", "espn_gp", "rate", "proj_fp_start", "injury")} for n, q in people.items()}))
    return dict(recs=recs, offers=offers, offers_found=len(all_offers), plan=plan_out, league=league_rows, unlisted=unl, pulled=pulled or {}, meta=meta_out,
                base={h: round(v, 1) for h, v in base.items()},
                rules=dict(ros_upgrade=ROS_UPGRADE, stream_week=STREAM_WEEK, stream_ros_floor=STREAM_ROS_FLOOR,
                           trade_min=TRADE_MIN, stash_rate=STASH_RATE))


def _weekly_calls(recs, weekly) -> None:
    """Rewrite the calls around the weekly plan: its moves are the only adds the page suggests."""
    by_add, by_drop = {m["add"]: m for m in weekly}, {m["drop"]: m for m in weekly}
    for name, r in recs.items():
        n, v, extra = _last(name), r.get("verdict"), r.get("extra") or []
        m = by_add.get(name) or by_drop.get(name)
        if m and v not in ("No call",):
            when = m.get("deadline") or m["day"]
            hurt = f" {m['drop']} is out until about {pd.Timestamp(m['back']):%b %-d}, and the IR spot is taken." if m.get("hurt") and m.get("back") else ""
            later = by_drop.get(name) if name in by_add else None
            small = m.get("small")
            r.update(verdict="Optional" if small else "Add" if name in by_add else "Replace", tone="info" if small else "good" if name in by_add else "bad", vs=m["drop"] if name in by_add else m["add"], conf=None,
                     headline=f"Add {m['add']} for {m['drop']} before {when}. It's worth {_s(m.get('worth', m['gain']), 1)} fantasy points {m.get('span', 'by the next visit')}{', so you can skip it' if small else ''}.{hurt}"
                              + (f" He gives way to {later['add']} at a later visit." if later else ""))
        elif v in ("Add", "Stream") and r.get("side") == "fa":
            r.update(verdict="Not this week", tone="info", conf=None,
                     headline=f"He'd help, but this week's plan has better uses for your adds. In place of {r.get('vs')} he'd change your lineup by "
                              f"{_s((r.get('gains') or {}).get('ros', 0))} fantasy points over the rest of the season.")
        elif v == "Replace" and r.get("side") == "mine":
            r.update(verdict="Keep for now", tone="info", conf=None,
                     headline=f"{r.get('vs')} projects {_fp((r.get('gains') or {}).get('ros', 0))} better over the rest of the season, but he isn't in this week's plan.")
            r.pop("alts", None)
        r["extra"] = [x for x in extra if not x.startswith("This week only: streaming")]
        r["why"] = [x.replace("today's add/drop plan", "this week's plan") for x in r.get("why") or []]
        r["headline"] = (r.get("headline") or "").replace("today's add/drop plan", "this week's plan")


def _headliner(rows, give, target) -> bool:
    """A 2-for-1 must hand over one player close to the one coming back, by the model and by this season."""
    tm, ts = _model(target), target.get("espn_ppg")
    for g in give:
        gm, gs = _model(rows[g]), rows[g].get("espn_ppg")
        if None not in (tm, ts, gm, gs) and gm >= tm - STAR_GAP and gs >= ts - STAR_GAP:
            return True
    return False


def _r(x, d=2):
    try:
        if x is None or pd.isna(x):
            return None
    except (TypeError, ValueError):
        return None
    return round(float(x), d)


def _g(dd):
    return {h: round(v, 1) for h, v in dd.items()}


def _flag_line(r) -> str | None:
    f = r.get("flag") or ""
    if f.startswith("SELL-HIGH"):
        if r["kind"] == "G":
            return f"His save percentage is well above the model's estimate of his true level, so expect his fantasy points per start to fall toward {_f(_model(r))}."
        return f"His shooting percentage is well above his three-year norm, so expect his scoring to fall toward the model's {_f(_model(r))} fantasy pts/gm."
    if f.startswith("BUY-LOW"):
        if r["kind"] == "G":
            return f"His save percentage is well below the model's estimate of his true level, so expect his fantasy points per start to rise toward {_f(_model(r))}."
        return f"His shooting percentage is well below his three-year norm, so expect his scoring to rise toward the model's {_f(_model(r))} fantasy pts/gm."
    return None


def _fp(x, d=0) -> str:
    """'27 fantasy points' with the sign spelled out by the caller's verb."""
    v = abs(x)
    return f"{v:.{d}f} fantasy point{'' if round(v, d) == 1 else 's'}"


def _change(x, d=0) -> str:
    """'gain you 5 fantasy points' / 'cost you 41 fantasy points' / 'change nothing'."""
    if round(x, d) == 0:
        return "change nothing"
    return ("gain you " if x > 0 else "cost you ") + _fp(x, d)


def _sentence(t: str) -> str:
    return t[0].upper() + t[1:] + ("" if t.endswith(".") else ".")


def _rank_words(r, P) -> str | None:
    """'By the model he's your 2nd-best goalie of 4 (2.47 pts/start).'"""
    same = sorted([j for j in P["my_all"] if P["rows"][j]["kind"] == r["kind"] and P["rows"][j].get("model")],
                  key=lambda j: -(_model(P["rows"][j]) or 0))
    names = [P["rows"][j]["name"] for j in same]
    if r["name"] not in names:
        return None
    k = names.index(r["name"]) + 1
    best = "best" if k == 1 else f"{k}{_ord(k)}-best"
    return f"By the model he's your {best} {P['kind_word'][r['kind']]} of {len(names)} ({_f(_model(r))} {_unit(r)})."


CORE_RANK = {"F": 60, "D": 30, "G": 12}  # league-wide model rank that makes a player a core piece (about 2 per team)


def _rec_mine(i, r, P, opts, trade) -> dict:
    rows = P["rows"]
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data matching {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"], extra=[])
    if r.get("slot") == "IR":
        v = "Hold on IR" if _hurt(r) else "Activate"
        head = (f"{n} is in your IR slot. Keep him there until he's cleared." if _hurt(r)
                else f"{n} is in your IR slot but ESPN lists him as active. Move him to an active slot or he earns you nothing.")
        why = [f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} once he's back."]
        return dict(verdict=v, tone="info" if _hurt(r) else "warn", headline=head, why=why, extra=[])
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    rw = _rank_words(r, P)
    if rw:
        why.append(rw)
    out = dict(vs=None, gains=None, conf=None)
    if i in P["plan_by_drop"]:
        k, a_i, dd = P["plan_by_drop"][i]
        a = rows[a_i]
        out.update(verdict="Replace", tone="bad", vs=a["name"], gains=_g(dd), conf=_conf(dd["ros"], a, r), plan_step=k,
                   headline=f"Drop him for {a['name']}: {_s(dd['ros'])} fantasy points over the rest of the season (move {k} of today's add/drop plan).")
        why.append(f"{a['name']} ({a['team']} {a['pos']}): {_season(a)}, model {_f(_model(a))} {_unit(a)}.")
        if i in P["depth"]:
            why.append(P["depth"][i])
        if dd["week"] < 0:
            why.append(f"It costs you {_fp(dd['week'], 1)} this week, so make the swap after his last game this week if you're chasing the matchup.")
        extra += [_sentence(c) for c in cautions(a, r)]
        out.update(why=why, extra=extra)
        return out
    ok = sorted([o for o in opts if not o[2]], key=lambda o: -o[1]["ros"])
    blocked = sorted([o for o in opts if o[2]], key=lambda o: -o[1]["ros"])
    best = ok[0] if ok else None
    if best and best[1]["ros"] >= ROS_UPGRADE:
        a = rows[best[0]]
        out.update(verdict="Replace", tone="bad", vs=a["name"], gains=_g(best[1]), conf=_conf(best[1]["ros"], a, r),
                   headline=f"Drop him for {a['name']}: {_s(best[1]['ros'])} fantasy points over the rest of the season, on top of today's add/drop plan.")
        why.append(f"{a['name']} ({a['team']} {a['pos']}): {_season(a)}, model {_f(_model(a))} {_unit(a)}.")
        out["alts"] = [_alt(rows[o[0]], o[1]) for o in ok[1:3] if o[1]["ros"] >= ROS_UPGRADE]
        extra += [_sentence(c) for c in cautions(a, r)]
    else:
        out.update(verdict="Keep", tone="good")
        same_ok = [o for o in ok if rows[o[0]]["kind"] == r["kind"]]
        show = same_ok[0] if same_ok else best
        if blocked and blocked[0][1]["ros"] >= ROS_UPGRADE:
            a = rows[blocked[0][0]]
            out.update(vs=a["name"], gains=_g(blocked[0][1]))
            out["headline"] = (f"The model rates {a['name']} {_fp(blocked[0][1]['ros'])} better over the rest of the season, "
                               f"but this season's numbers say keep {n}.")
            why.append(f"Why not {_last(a['name'])}: {blocked[0][2][0]}.")
        elif show:
            a = rows[show[0]]
            out.update(vs=a["name"], gains=_g(show[1]))
            out["headline"] = (f"No free agent gains you 10+ fantasy points in his place. The closest, {a['name']}, would "
                               f"{_change(show[1]['ros'])} over the rest of the season.")
        else:
            out["headline"] = "No free agent improves your lineup in his place."
        rk = P["rank_of"](r).get("model")
        if rk and rk[0] <= CORE_RANK[r["kind"]]:
            out["verdict"] = "Keep: core"
        mine_p = r.get("espn_ppg")
        stream = sorted([o for o in ok if o[1]["week"] >= STREAM_WEEK and o[1]["ros"] >= STREAM_ROS_FLOOR
                         and mine_p is not None and (rows[o[0]].get("espn_ppg") or 0) >= mine_p
                         and (rows[o[0]].get("rate") or 0) >= (r.get("rate") or 0)],  # he'd be gone for good
                        key=lambda o: -o[1]["week"])
        if stream:
            a = rows[stream[0][0]]
            extra.append(f"This week only: streaming {a['name']} in his spot would gain you {_fp(stream[0][1]['week'], 1)} this week "
                         f"and {_change(stream[0][1]['ros'], 1)} over the rest of the season.")
    fl = _flag_line(r)
    if fl:
        extra.append(fl)
    if trade:
        extra.append(f"Trade value: he could bring back {trade['get']} from {trade['team']}, which would {_change(trade['me']['ros'])} "
                     "over the rest of the season without weakening their lineup.")
        out["trade"] = _trade_out(trade)
    out["why"] = why
    out["extra"] = extra
    return out


def _ord(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _alt(a, dd):
    return dict(name=a["name"], team=a["team"], pos=a["pos"], season=_season(a), gains=_g(dd))


def _trade_out(t):
    return dict(team=t["team"], give=t["give"], get=t["get"], fill=t.get("fill") or [], skip=t.get("skip"), me=_g(t["me"]),
                me_paper=round(t.get("me_paper", 0), 1), them=round(t["them"], 1), them_paper=round(t["them_paper"], 1))


def _games_words(r) -> str:
    gw, gn = r.get("games_week") or 0, r.get("games_next") or 0
    return f"{gw} more game{'s' if gw != 1 else ''} this week and {gn} next week"


def _goalie_depth(sim, roster, d, a, rows) -> str:
    """What a 3rd/4th goalie does for the roster, against the skater who'd take his spot (both in fantasy points)."""
    g = [j for j in roster if sim.kinds[j] == "G"]
    rest = [j for j in g if j != d]
    ones = lambda ix: goalie_points_confirmed((sim.V[ix] > 0).astype(float) * sim.share[ix], sim.share[ix],
                                              [sim.team[j] for j in ix]).sum() if ix else 0.0
    starts = ones(g) - ones(rest)
    without = [j for j in roster if j != d]
    keep = sim.score(roster)["ros"] - sim.score(without)["ros"]
    swap = sim.score(without + [a])["ros"] - sim.score(without)["ros"]
    nth = {3: "third", 4: "fourth"}.get(len(g), f"{len(g)}th")
    mate = [rows[j]["name"].split()[-1] for j in rest if sim.team[j] == sim.team[d]]
    why_few = f" (he backs up {mate[0]})" if mate else ""
    return (f"As your {nth} goalie, set after starters are confirmed, {_last(rows[d]['name'])} fills about {starts:.0f} starts "
            f"the rest of the season that your other goalies can't{why_few}: about {keep:.0f} fantasy points. "
            f"{_last(rows[a]['name'])} in his spot: about {swap:.0f}, because your skater slots sit empty on many nights.")


def _rec_fa(a, r, P, opts, opts_now) -> dict:
    rows, active, ir_used, kind_word = P["rows"], P["active"], P["ir_used"], P["kind_word"]
    opts = sorted(opts, key=lambda o: P["vsum"][o[0]])  # equal gains: name the less valuable drop
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data matching {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"], extra=[])
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    out = dict(vs=None, gains=None, conf=None)
    if r.get("state") == "waivers":
        extra.append("He's on waivers: a 1-day claim, not an instant add.")
    if r["kind"] == "G":
        extra.append("Goalie projections barely beat chance in backtests, so check who is confirmed to start before acting.")
    fl = _flag_line(r)
    if fl:
        extra.append(fl)
    out.update(why=why, extra=extra)
    if _hurt(r):
        stash = (r.get("rate") or 0) >= STASH_RATE and r["kind"] != "G"
        if stash and not ir_used:
            out.update(verdict="Stash", tone="good", headline=f"Put {n} in your open IR slot: ESPN lists him as {r.get('injury')}, and the model expects {_f(r.get('rate'))} fantasy pts/gm once he's back.")
        elif stash:
            out.update(verdict="Watch", tone="info", headline=f"{n} would be worth an IR stash ({_f(r.get('rate'))} fantasy pts/gm once healthy), but your IR slot is taken.")
        else:
            out.update(verdict="Pass", tone="info", headline=f"ESPN lists {n} as {r.get('injury')}, and at {_f(_model(r))} {_unit(r)} once healthy he isn't worth an IR stash (the bar is {STASH_RATE:.2f}).")
        return out
    if a in P["plan_by_add"]:
        k, d_i, dd = P["plan_by_add"][a]
        d = rows[d_i]
        out.update(verdict="Add", tone="good", vs=d["name"], gains=_g(dd), conf=_conf(dd["ros"], r, d), plan_step=k,
                   headline=f"Add {n}, drop {d['name']}: {_s(dd['ros'])} fantasy points over the rest of the season (move {k} of today's add/drop plan).")
        why.append(f"{d['name']} ({d['team']} {d['pos']}): {_season(d)}, model {_f(_model(d))} {_unit(d)}.")
        if d_i in P["depth"]:
            why.append(P["depth"][d_i])
        if dd["week"] < 0:
            why.append(f"It costs you {_fp(dd['week'], 1)} this week, so time it after {_last(d['name'])}'s last game this week if the matchup is close.")
        return out
    ok = sorted([o for o in opts if not o[2]], key=lambda o: -o[1]["ros"])
    blocked = sorted([o for o in opts if o[2]], key=lambda o: -o[1]["ros"])
    best = ok[0] if ok else None
    now_ok = sorted([o for o in opts_now if not o[2]], key=lambda o: -o[1]["ros"])
    if best and best[1]["ros"] >= ROS_UPGRADE:
        d = rows[best[0]]
        out.update(verdict="Add", tone="good", vs=d["name"], gains=_g(best[1]), conf=_conf(best[1]["ros"], r, d),
                   headline=f"Add {n}, drop {d['name']}: {_s(best[1]['ros'])} fantasy points over the rest of the season, on top of today's add/drop plan.")
        why.append(f"{d['name']} ({d['team']} {d['pos']}): {_season(d)}, model {_f(_model(d))} {_unit(d)}.")
        return out
    # A dropped player is gone for good (other teams can claim him), so a stream may only drop someone who
    # scores no more per game this season than the player streamed in (12-09: Sameer was told to drop
    # Svechnikov, 2.15, to stream Meier, 1.94).
    def _expendable(d):
        a_p, d_p = r.get("espn_ppg"), rows[d].get("espn_ppg")
        # ...and no better by the model's projection either (it carries his past seasons)
        return a_p is not None and d_p is not None and d_p <= a_p and (rows[d].get("rate") or 0) <= (r.get("rate") or 0)
    stream = sorted([o for o in ok if max(o[1]["week"], o[1]["next"]) >= STREAM_WEEK and o[1]["ros"] >= STREAM_ROS_FLOOR
                     and _expendable(o[0])],
                    key=lambda o: -max(o[1]["week"], o[1]["next"]))
    if stream:
        d, dd = rows[stream[0][0]], stream[0][1]
        wk = "this week" if dd["week"] >= dd["next"] else "next week"
        out.update(verdict="Stream", tone="warn", vs=d["name"], gains=_g(dd),
                   headline=f"Stream {n} {wk} in place of {d['name']}: {_s(max(dd['week'], dd['next']), 1)} fantasy points {wk}.")
        why.append(f"{n} plays {_games_words(r)}; {_last(d['name'])} plays {_games_words(d)}.")
        why.append(f"Over the rest of the season the swap would {_change(dd['ros'], 1)}, short of the {ROS_UPGRADE:.0f} a permanent add needs, "
                   "because on most nights your lineup already has someone the model rates as high.")
        why.append(f"{_last(d['name'])} scores {_f(d.get('espn_ppg'))} fantasy pts/gm this season, no more than {_last(n)}'s {_f(r.get('espn_ppg'))}, "
                   "so losing him for good costs nothing on season numbers. It uses one of your 7 adds this matchup.")
        return out
    if blocked and blocked[0][1]["ros"] >= ROS_UPGRADE:
        d, dd, bl = rows[blocked[0][0]], blocked[0][1], blocked[0][2]
        out.update(verdict="Watch", tone="warn", vs=d["name"], gains=_g(dd),
                   headline=f"The model rates him {_fp(dd['ros'])} better than {d['name']} over the rest of the season, but {bl[0]}.")
        why += [_sentence(b) for b in bl[1:]]
        return out
    # Pass or next in line: name the swap a reader would think of first, the same position if one exists
    same = [o for o in ok if rows[o[0]]["kind"] == r["kind"]]
    show = same[0] if same else best
    close = best is not None and best[1]["ros"] >= ROS_UPGRADE / 2
    out.update(verdict="Next in line" if close else "Pass", tone="warn" if close else "info")
    shown = show if not close else best
    if shown:
        d, dd = rows[shown[0]], shown[1]
        out.update(vs=d["name"], gains=_g(dd))
        out["headline"] = ((f"After today's add/drop plan, s" if P["plan"] else "S") +
                           f"wapping him in for {d['name']} would {_change(dd['ros'])} over the rest of the season. A move needs a gain of {ROS_UPGRADE:.0f}.")
    else:
        out["headline"] = "He doesn't improve your lineup for any drop that passes the guards."
    if now_ok and now_ok[0][1]["ros"] >= ROS_UPGRADE and P["plan"]:
        d0, dd0 = rows[now_ok[0][0]], now_ok[0][1]
        taker = P["plan_by_drop"].get(now_ok[0][0])
        if taker:
            why.append(f"On today's roster he'd gain you {_fp(dd0['ros'])} in place of {d0['name']}, but the plan gives that spot to "
                       f"{rows[taker[1]]['name']}, who gains {_fp(taker[2]['ros'])}.")
    same_mine = [j for j in active if rows[j]["kind"] == r["kind"] and rows[j].get("model") and j not in P["plan_by_drop"]]
    if same_mine:
        w = min(same_mine, key=lambda j: _model(rows[j]) or 0)
        why.append(f"Your weakest {kind_word[r['kind']]} by the model, {rows[w]['name']}: {_season(rows[w])}, model {_f(_model(rows[w]))} {_unit(rows[w])}.")
    return out


def _lose_gain(x, d=1) -> str:
    return ("gains " if x > 0 else "loses " if x < 0 else "changes by ") + (f"{abs(x):.{d}f}" if round(x, d) else "nothing")


def _rec_other(x, r, team, P, offer, near, free_gain) -> dict:
    rows, kind_word = P["rows"], P["kind_word"]
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data matching {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"], owner=team, extra=[])
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    out = dict(vs=None, gains=None, conf=None, owner=team)
    if _hurt(r):
        out.update(verdict="Not now", tone="info", headline=f"ESPN lists {n} as {r.get('injury')}. Look again once he's back.")
    elif offer:
        give = " + ".join(offer["give"])
        fill = f", then pick up {offer['fill'][0]} with the open roster spot" if offer.get("fill") and len(offer["give"]) > 1 else ""
        out.update(verdict="Trade for", tone="good", trade=_trade_out(offer), gains=_g(offer["me"]),
                   vs=offer["give"][0], conf="lean" if r["kind"] == "G" else ("strong" if offer["me"]["ros"] >= 30 else "lean"),
                   headline=f"Offer {give} to {team} for {n}{fill}: {_s(offer['me']['ros'])} fantasy points for you over the rest of the season.")
        if offer.get("skip"):
            why.append(f"He takes the roster spot today's plan gives {offer['skip']}, so make the trade instead of that pickup.")
        for g in offer["give"]:
            gr = next(q for q in rows if q["name"] == g)
            why.append(f"You give {g} ({gr['team']} {gr['pos']}): {_season(gr)}, model {_f(_model(gr))} {_unit(gr)}.")
        why.append(f"{team}'s best lineup {_lose_gain(offer['them'])} fantasy points over the rest of the season by the model and "
                   f"{_lose_gain(offer['them_paper'])} by this season's scoring rates, so the deal should look fair to them.")
        if offer["me"]["week"] < 0:
            why.append(f"It costs you {_fp(offer['me']['week'], 1)} this week.")
    else:
        out.update(verdict="Not a fit", tone="info")
        if free_gain is not None and free_gain < TRADE_MIN:
            add = "add nothing to" if round(free_gain) == 0 else (f"add only {_fp(free_gain)} to" if free_gain > 0 else f"take {_fp(free_gain)} from")
            out["headline"] = (f"Even for nothing, {n} would {add} your best lineup over the rest of the season: "
                               f"the {kind_word[r['kind']]}s who'd play ahead of him are rated as high or higher.")
        elif near:
            give = " + ".join(near["give"])
            if near["them"] < 0 or near["them_paper"] < 0:
                out["headline"] = (f"{give} for {n} would gain you {_fp(near['me']['ros'])} over the rest of the season, but {team}'s best lineup "
                                   f"{_lose_gain(near['them'])} fantasy points by the model and {_lose_gain(near['them_paper'])} by this season's scoring rates, "
                                   "so they'd likely say no.")
            else:
                out["headline"] = (f"{give} for {n} would gain you {_fp(near['me']['ros'])} by the model, but at this season's scoring rates your lineup "
                                   f"{_lose_gain(near['me_paper'])} fantasy points. The two disagree, so don't chase it.")
        else:
            out["headline"] = (f"None of the 1-for-1 or 2-for-1 offers from your roster gains you {TRADE_MIN:.0f}+ fantasy points over the rest of the season "
                               f"without weakening {team}'s lineup.")
    fl = _flag_line(r)
    if fl:
        extra.append(("You'd be buying high. " if "above" in fl else "A buy-low target. ") + fl)
    out.update(why=why, extra=extra)
    return out
