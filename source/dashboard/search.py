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
                     lineup_points, value_matrix)
from fmodel.config import LINEUP  # noqa: E402
from fmodel.players import norm  # noqa: E402

TRADE_MIN = 10.0      # rest-of-season gain an offer must bring Styles Farm
STASH_RATE = 1.8      # injured free agent worth an IR stash (model pts/gm), as in the add/drop report
OUT_DAYS = 10         # days an IR/Out player is assumed to miss (adddrop default)
FILL_CANDIDATES = 3   # free agents tried for the open spot a 2-for-1 leaves
PLAN_STEPS = 7        # moves assumed made before any other call (at most the 7 adds per matchup)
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
    return f"{r.get('espn_gp') or 0} {'starts' if r['kind'] == 'G' else 'GP'}"


def _season(r) -> str:
    """'1.84 pts/gm in 31 GP' from ESPN's own season totals under league scoring."""
    if r.get("espn_ppg") is None:
        return "no ESPN season stats"
    return f"{_f(r['espn_ppg'])} {_unit(r)} in {_gp(r)}"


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
                    q["rate"] = r["espn_ppg"] * (r.get("start_share") or 0) if r["kind"] == "G" else r["espn_ppg"]
                src.append(q)
        self.V = value_matrix(src, sched, self.days, OUT_DAYS)
        self.kinds = np.array([r["kind"] for r in rows])
        self.masks = {"week": np.asarray(self.days < week_end),
                      "next": np.asarray((self.days >= week_end) & (self.days < week_end + pd.Timedelta(days=7))),
                      "ros": np.ones(len(self.days), bool)}
        self._cache: dict = {}

    def score(self, idx) -> dict:
        key = tuple(sorted(idx))
        if key not in self._cache:
            per_day = lineup_points(self.V[list(key)], self.kinds[list(key)])
            self._cache[key] = {h: float(per_day[m].sum()) for h, m in self.masks.items()}
        return self._cache[key]

    def delta(self, new, old) -> dict:
        a, b = self.score(new), self.score(old)
        return {h: a[h] - b[h] for h in a}


def _n_goalies(sim, idx):
    return int(sum(sim.kinds[j] == "G" for j in idx))


def build(mine: list[dict], fas: list[dict], league: dict[str, list[dict]], table: pd.DataFrame, ctx: dict,
          as_of, pulled: dict | None = None) -> dict:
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

    # ---- the plan: best unblocked rest-of-season move, re-scored after each (as adddrop.py) ----
    # Every other call is made on top of it, so two players never claim the same roster spot
    # (with four goalies on the roster, almost any free agent "beats" the fourth goalie).
    plan, plan_alts, post, left = [], [], list(active), list(healthy_fa)
    for _ in range(PLAN_STEPS):
        m = [o for o in all_moves(post, left) if not o[3] and o[2]["ros"] >= ROS_UPGRADE]
        if not m:
            break
        # ties (e.g. two bench players who'd never play) go to dropping the less valuable player
        a, d, dd, _bl = max(m, key=lambda o: (round(o[2]["ros"], 1), -vsum[o[1]]))
        plan.append((a, d, dd))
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

    def offer_eval(t, give, get):
        me_new = [j for j in post if j not in give] + list(get)
        th = them_active[t]
        th_new = [j for j in th if j not in get] + list(give)
        if len(give) > len(get):  # 2-for-1: they cut someone, I fill the open spot with a free agent
            th_new.remove(their_drop(th_new))
            fills = [me_new + [f] for f in open_fill if f not in me_new] or [me_new]
            me_new = max(fills, key=lambda x: sim.score(x)["ros"])
        me = sim.delta(me_new, post)
        me_p = paper.delta(me_new, post)
        them = sim.delta(th_new, th)
        them_p = paper.delta(th_new, th)
        fill = [rows[j]["name"] for j in me_new if j in fa_set]
        fill = [f for f in fill if f not in plan_adds]
        return me, me_p, them, them_p, fill

    fa_set = set(fa_idx)
    plan_adds = {rows[a]["name"] for a, _, _ in plan}
    offers_for = {}   # target -> best offer
    near_for = {}     # target -> best offer that failed a fairness test (for the explanation)
    free_gain = {}
    give_value = {}   # my player -> best 1-for-1 he brings back
    for t, th in them_active.items():
        for x in th:
            if not rows[x].get("model") or _hurt(rows[x]):
                continue
            fg = sim.delta(post + [x], post)["ros"]
            free_gain[x] = fg
            mine_ok = [g for g in post if rows[g].get("model") and g < n_mine]
            singles = [(g,) for g in mine_ok]
            pairs = list(itertools.combinations(mine_ok, 2)) if fg >= TRADE_MIN else []
            for give in singles + pairs:
                if len(give) > 1 and not _headliner(rows, give, rows[x]):
                    continue
                me, me_p, them, them_p, fill = offer_eval(t, give, (x,))
                rec = dict(team=t, give=[rows[g]["name"] for g in give], get=rows[x]["name"], fill=fill,
                           me=me, me_paper=me_p["ros"], them=them["ros"], them_paper=them_p["ros"])
                fair = them["ros"] >= 0 and them_p["ros"] >= 0
                if len(give) == 1 and fair and me["ros"] >= 0 and me_p["ros"] >= 0:
                    g = give[0]
                    if g not in give_value or me["ros"] > give_value[g]["me"]["ros"]:
                        give_value[g] = rec
                if me["ros"] < TRADE_MIN:
                    continue
                if fair and me_p["ros"] >= 0:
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
    P = dict(vsum=vsum, rows=rows, active=active, marg=marg, ir_used=ir_used, plan=plan, plan_by_add=plan_by_add,
             plan_by_drop=plan_by_drop, kind_word=kind_word)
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
    return dict(recs=recs, plan=plan_out, league=league_rows, unlisted=unl, pulled=pulled or {},
                base={h: round(v, 1) for h, v in base.items()},
                rules=dict(ros_upgrade=ROS_UPGRADE, stream_week=STREAM_WEEK, stream_ros_floor=STREAM_ROS_FLOOR,
                           trade_min=TRADE_MIN, stash_rate=STASH_RATE))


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
        return "Shooting well above his norm: expect his scoring to dip toward the model's " + f"{_f(_model(r))} {_unit(r)}."
    if f.startswith("BUY-LOW"):
        return "Shooting well below his norm: the model expects him to pick up to " + f"{_f(_model(r))} {_unit(r)}."
    return None


def _plan_words(P, skip=None) -> str:
    xs = [f"{P['rows'][a]['name']} for {P['rows'][d]['name']}" for a, d, _ in P["plan"] if a != skip]
    return "; ".join(xs)


def _rec_mine(i, r, P, opts, trade) -> dict:
    rows, active, marg = P["rows"], P["active"], P["marg"]
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data for {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"])
    if r.get("slot") == "IR":
        v = "Hold on IR" if _hurt(r) else "Activate"
        head = (f"{n} sits in your IR slot. Keep him there until he's cleared." if _hurt(r)
                else f"{n} is in your IR slot but ESPN lists him active. Activate him or he can't score.")
        why = [f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} once he plays."]
        return dict(verdict=v, tone="info" if _hurt(r) else "warn", headline=head, why=why, extra=[])
    m = marg.get(i, {"ros": 0, "week": 0, "next": 0})
    rank_in = sorted(active, key=lambda j: -marg[j]["ros"]).index(i) + 1
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    why.append(f"He's worth {_f(m['ros'], 0)} lineup points over the rest of the season, {rank_in}{_ord(rank_in)} of {len(active)} on your active roster.")
    out = dict(vs=None, gains=None, conf=None)
    if i in P["plan_by_drop"]:
        k, a_i, dd = P["plan_by_drop"][i]
        a = rows[a_i]
        out.update(verdict="Replace", tone="bad", vs=a["name"], gains=_g(dd), conf=_conf(dd["ros"], a, r), plan_step=k,
                   headline=f"Drop him for {a['name']}: {_s(dd['ros'])} pts rest of season (move {k} of today's add/drop plan).")
        why.append(f"{a['name']} ({a['team']} {a['pos']}): {_season(a)}, model {_f(_model(a))}.")
        if dd["week"] < 0:
            why.append(f"It costs {_f(-dd['week'], 1)} pts this week, so make the swap after his last game this week if you're chasing the matchup.")
        for c in cautions(a, r):
            extra.append(c[0].upper() + c[1:] + ".")
        out.update(why=why, extra=extra)
        return out
    ok = sorted([o for o in opts if not o[2]], key=lambda o: -o[1]["ros"])
    blocked = sorted([o for o in opts if o[2]], key=lambda o: -o[1]["ros"])
    best = ok[0] if ok else None
    if best and best[1]["ros"] >= ROS_UPGRADE:
        a = rows[best[0]]
        out.update(verdict="Replace", tone="bad", vs=a["name"], gains=_g(best[1]), conf=_conf(best[1]["ros"], a, r),
                   headline=f"Drop him for {a['name']}: {_s(best[1]['ros'])} pts rest of season, on top of today's add/drop plan.")
        why.append(f"{a['name']} ({a['team']} {a['pos']}): {_season(a)}, model {_f(_model(a))}.")
        out["alts"] = [_alt(rows[o[0]], o[1]) for o in ok[1:3] if o[1]["ros"] >= ROS_UPGRADE]
        for c in cautions(a, r):
            extra.append(c[0].upper() + c[1:] + ".")
    else:
        out.update(verdict="Keep", tone="good")
        if blocked and blocked[0][1]["ros"] >= ROS_UPGRADE:
            a = rows[blocked[0][0]]
            out.update(vs=a["name"], gains=_g(blocked[0][1]))
            out["headline"] = f"The model likes {a['name']} by {_s(blocked[0][1]['ros'])}, but the real numbers say wait."
            why.append(f"Why not {_last(a['name'])}: {blocked[0][2][0]}.")
        elif best:
            a = rows[best[0]]
            out.update(vs=a["name"], gains=_g(best[1]))
            out["headline"] = (f"No free agent beats him by 10+ points: the best swap, {a['name']}, is "
                               f"{_s(best[1]['ros'])} rest of season.")
        else:
            out["headline"] = "No free agent improves your lineup in his place."
        if rank_in <= max(3, len(active) // 3):
            out["verdict"] = "Keep: core"
        stream = sorted([o for o in ok if o[1]["week"] >= STREAM_WEEK and o[1]["ros"] >= STREAM_ROS_FLOOR], key=lambda o: -o[1]["week"])
        if stream:
            a = rows[stream[0][0]]
            extra.append(f"This week only: streaming {a['name']} in his spot gains {_s(stream[0][1]['week'], 1)} pts this week "
                         f"at {_s(stream[0][1]['ros'], 1)} rest of season.")
    fl = _flag_line(r)
    if fl:
        extra.append(fl)
    if trade:
        txt = (f"Trade value: he could bring back {trade['get']} from {trade['team']} "
               f"({_s(trade['me']['ros'])} for you rest of season, and their lineup doesn't get worse).")
        extra.append(txt)
        out["trade"] = _trade_out(trade)
    out["why"] = why
    out["extra"] = extra
    return out


def _ord(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _alt(a, dd):
    return dict(name=a["name"], team=a["team"], pos=a["pos"], season=_season(a), gains=_g(dd))


def _trade_out(t):
    return dict(team=t["team"], give=t["give"], get=t["get"], fill=t.get("fill") or [], me=_g(t["me"]),
                me_paper=round(t.get("me_paper", 0), 1), them=round(t["them"], 1), them_paper=round(t["them_paper"], 1))


def _rec_fa(a, r, P, opts, opts_now) -> dict:
    rows, active, ir_used, kind_word = P["rows"], P["active"], P["ir_used"], P["kind_word"]
    opts = sorted(opts, key=lambda o: P["vsum"][o[0]])  # equal gains: name the less valuable drop
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data for {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"], extra=[])
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    out = dict(vs=None, gains=None, conf=None)
    if r.get("state") == "waivers":
        extra.append("He's on waivers: a 1-day claim, not an instant add.")
    if r["kind"] == "G":
        extra.append("Goalie projections test close to noise; confirm who starts before acting.")
    fl = _flag_line(r)
    if fl:
        extra.append(fl)
    out.update(why=why, extra=extra)
    if _hurt(r):
        stash = (r.get("rate") or 0) >= STASH_RATE and r["kind"] != "G"
        if stash and not ir_used:
            out.update(verdict="Stash", tone="good", headline=f"Grab {n} for your open IR slot: he's out ({r.get('injury')}) but projects {_f(r.get('rate'))} pts/gm when back.")
        elif stash:
            out.update(verdict="Watch", tone="info", headline=f"{n} is worth an IR stash ({_f(r.get('rate'))} pts/gm when healthy), but your IR slot is full.")
        else:
            out.update(verdict="Pass", tone="info", headline=f"{n} is listed {r.get('injury')} and doesn't project high enough to stash.")
        return out
    if a in P["plan_by_add"]:
        k, d_i, dd = P["plan_by_add"][a]
        d = rows[d_i]
        out.update(verdict="Add", tone="good", vs=d["name"], gains=_g(dd), conf=_conf(dd["ros"], r, d), plan_step=k,
                   headline=f"Add {n}, drop {d['name']}: {_s(dd['ros'])} pts rest of season (move {k} of today's add/drop plan).")
        why.append(f"{d['name']} ({d['team']} {d['pos']}): {_season(d)}, model {_f(_model(d))}.")
        why.append(f"This week {_s(dd['week'], 1)}, next week {_s(dd['next'], 1)}." if dd["week"] >= 0 else
                   f"It costs {_f(-dd['week'], 1)} pts this week, so time it after {_last(d['name'])}'s last game this week if the matchup is close.")
        return out
    ok = sorted([o for o in opts if not o[2]], key=lambda o: -o[1]["ros"])
    blocked = sorted([o for o in opts if o[2]], key=lambda o: -o[1]["ros"])
    best = ok[0] if ok else None
    now_ok = sorted([o for o in opts_now if not o[2]], key=lambda o: -o[1]["ros"])
    if best and best[1]["ros"] >= ROS_UPGRADE:
        d = rows[best[0]]
        out.update(verdict="Add", tone="good", vs=d["name"], gains=_g(best[1]), conf=_conf(best[1]["ros"], r, d),
                   headline=f"Add {n}, drop {d['name']}: {_s(best[1]['ros'])} pts rest of season, on top of today's add/drop plan.")
        why.append(f"{d['name']} ({d['team']} {d['pos']}): {_season(d)}, model {_f(_model(d))}.")
        return out
    stream = sorted([o for o in ok if max(o[1]["week"], o[1]["next"]) >= STREAM_WEEK and o[1]["ros"] >= STREAM_ROS_FLOOR],
                    key=lambda o: -max(o[1]["week"], o[1]["next"]))
    if stream:
        d, dd = rows[stream[0][0]], stream[0][1]
        wk = "this week" if dd["week"] >= dd["next"] else "next week"
        out.update(verdict="Stream", tone="warn", vs=d["name"], gains=_g(dd),
                   headline=f"Stream {n} {wk} for {d['name']}: {_s(max(dd['week'], dd['next']), 1)} pts {wk}, {_s(dd['ros'], 1)} rest of season.")
        why.append(f"{r.get('games_week', 0)} games left this week, {r.get('games_next', 0)} next week; {d['name']} {rows[stream[0][0]].get('games_week', 0)} and {rows[stream[0][0]].get('games_next', 0)}.")
        why.append(f"Rest of season it's {_s(dd['ros'])}, under the +{ROS_UPGRADE:.0f} bar for a permanent add: on most nights your lineup already has someone who projects as much.")
        why.append("A stream uses one of your 7 adds this matchup, and you'd swap back afterwards to keep the long-term value.")
        return out
    if blocked and blocked[0][1]["ros"] >= ROS_UPGRADE:
        d, dd, bl = rows[blocked[0][0]], blocked[0][1], blocked[0][2]
        out.update(verdict="Watch", tone="warn", vs=d["name"], gains=_g(dd),
                   headline=f"Watch {n}. The model has him {_s(dd['ros'])} over {d['name']}, but {bl[0]}.")
        for b in bl[1:]:
            why.append(b[0].upper() + b[1:] + ".")
        return out
    plan_spot = now_ok and now_ok[0][1]["ros"] >= ROS_UPGRADE and P["plan"]
    close = best is not None and best[1]["ros"] >= ROS_UPGRADE / 2
    out.update(verdict="Next in line" if close else "Pass", tone="warn" if close else "info")
    if best:
        d, dd = rows[best[0]], best[1]
        out.update(vs=d["name"], gains=_g(dd))
        out["headline"] = ((f"After today's add/drop plan, h" if P["plan"] else "H") +
                           f"is best swap is {_s(dd['ros'])} pts rest of season for {d['name']}, under the +{ROS_UPGRADE:.0f} bar.")
    else:
        out["headline"] = "He doesn't improve your lineup for any drop that passes the guards."
    if plan_spot:
        d0, dd0 = rows[now_ok[0][0]], now_ok[0][1]
        why.append(f"He'd beat {d0['name']} by {_s(dd0['ros'])} today, but the plan's pickups fill that spot better "
                   f"({_plan_words(P)}).")
    same = [j for j in active if rows[j]["kind"] == r["kind"] and rows[j].get("model") and j not in P["plan_by_drop"]]
    if same:
        w = min(same, key=lambda j: rows[j].get("proj_ros") or 0)
        why.append(f"Your weakest {kind_word[r['kind']]}, {rows[w]['name']}: {_season(rows[w])}, model {_f(_model(rows[w]))}.")
    return out


def _rec_other(x, r, team, P, offer, near, free_gain) -> dict:
    rows, kind_word = P["rows"], P["kind_word"]
    n = _last(r["name"])
    why, extra = [], []
    if not r.get("model"):
        return dict(verdict="No call", tone="info", headline=f"The model has no NHL data for {r['name']}, so there's no call on him.",
                    why=[f"ESPN: {_season(r)}."], missing=["model projection"], owner=team)
    why.append(f"{_season(r)}; the model expects {_f(_model(r))} {_unit(r)} from here.")
    out = dict(vs=None, gains=None, conf=None, owner=team)
    if _hurt(r):
        out.update(verdict="Not now", tone="info", headline=f"{n} is listed {r.get('injury')}. Revisit when he's back.")
    elif offer:
        give = " + ".join(offer["give"])
        fill = f", then add {offer['fill'][0]} with the open spot" if offer.get("fill") and len(offer["give"]) > 1 else ""
        out.update(verdict="Trade for", tone="good", trade=_trade_out(offer), gains=_g(offer["me"]),
                   vs=offer["give"][0], conf="lean" if r["kind"] == "G" else ("strong" if offer["me"]["ros"] >= 30 else "lean"),
                   headline=f"Offer {give} to {team} for {n}{fill}: {_s(offer['me']['ros'])} pts rest of season for you.")
        for g in offer["give"]:
            gr = next(q for q in rows if q["name"] == g)
            why.append(f"You give {g} ({gr['team']} {gr['pos']}): {_season(gr)}, model {_f(_model(gr))}.")
        why.append(f"Their best lineup changes {_s(offer['them'], 1)} by the model and {_s(offer['them_paper'], 1)} "
                   "by this season's pts/gm, so it should look fair to them.")
        if offer["me"]["week"] < 0:
            why.append(f"It costs you {_f(-offer['me']['week'], 1)} pts this week.")
    else:
        out.update(verdict="Not a fit", tone="info")
        if free_gain is not None and free_gain < TRADE_MIN:
            out["headline"] = (f"Even for nothing, {n} adds only {_s(free_gain)} pts to your lineup rest of season: "
                               f"your {kind_word[r['kind']]}s who'd play ahead of him project as much or more.")
        elif near:
            give = " + ".join(near["give"])
            if near["them"] < 0 or near["them_paper"] < 0:
                out["headline"] = (f"{give} for {n} gains you {_s(near['me']['ros'])}, but it weakens {team} "
                                   f"({_s(near['them'], 1)} by the model, {_s(near['them_paper'], 1)} by this season's stats), so they'd likely say no.")
            else:
                out["headline"] = (f"{give} for {n} gains you {_s(near['me']['ros'])} by the model, but by this season's "
                                   f"actual scoring your lineup gets worse ({_s(near['me_paper'], 1)}). The evidence is split, so don't chase it.")
        else:
            out["headline"] = f"No 1-for-1 or 2-for-1 from your roster gains you 10+ pts without weakening {team}."
    fl = _flag_line(r)
    if fl:
        extra.append(("You'd be buying high. " if "above" in fl else "A buy-low candidate. ") + fl)
    out.update(why=why, extra=extra)
    return out
