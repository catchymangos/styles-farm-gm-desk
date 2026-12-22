"""How this league's scoring rewards each position, and how the six rosters use it ("scoring meta").

Built inside search.build from the same daily-lineup simulation that makes every call, plus NHL game data
already cached by fmodel (data/tables), scored with the league's rules. Nothing here changes a call by
itself: it explains, in numbers, what the simulation is doing, so the strategy view never disagrees with
the cards. Research version with the same numbers: research/scoring_meta.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent.parent / "data" / "tables"


def _seasons():
    # only seasons with skaters AND goalies: older skater-only files exist for the pickup model
    ids = lambda k: {p.name.split("_")[1].split(".")[0] for p in TABLES.glob(f"{k}_*.csv.gz")}
    return sorted(ids("skaters") & ids("goalies"))


def history() -> dict:
    """Where the points come from, how dependable each position's numbers are, and slot value over replacement."""
    seasons = _seasons()
    if not seasons:
        return {}
    cur, done = seasons[-1], seasons[:-1][-3:]
    sk = {s: pd.read_csv(TABLES / f"skaters_{s}.csv.gz") for s in seasons}
    gk = {s: pd.read_csv(TABLES / f"goalies_{s}.csv.gz") for s in seasons}
    tm = pd.read_csv(TABLES / f"teams_{cur}.csv.gz")
    out = {"season": cur}
    s, g = sk[cur], gk[cur]
    comp = {}
    for grp, d in (("F", s[s.pos != "D"]), ("D", s[s.pos == "D"])):
        n = len(d)
        comp[grp] = {"Goals": 2 * d.goals.sum() / n, "Assists": d.assists.sum() / n, "PP points": .5 * d.ppPoints.sum() / n,
                     "Shots": .1 * d.shots.sum() / n, "Hits": .1 * d.hits.sum() / n, "Blocks": .5 * d.blockedShots.sum() / n}
    st = g[g.gamesStarted > 0]
    n = len(st)
    comp["G"] = {"Wins": 4 * st.wins.sum() / n, "Saves": .2 * st.saves.sum() / n, "Goals against": -2 * st.goalsAgainst.sum() / n,
                 "Shutouts": 3 * st.shutouts.sum() / n, "OT losses": st.otLosses.sum() / n}
    out["per_game"] = {k: {c: round(v, 2) for c, v in d.items()} for k, d in comp.items()}

    def split_half(df, min_n):
        pairs = [(d.fpts.iloc[0::2].mean(), d.fpts.iloc[1::2].mean()) for _, d in df.sort_values("date").groupby("playerId") if len(d) >= min_n]
        if len(pairs) < 10:
            return None
        a = np.array(pairs)
        c = np.corrcoef(a[:, 0], a[:, 1])[0, 1]
        return 2 * c / (1 + c)
    pick = {"F": (sk, lambda d: d[d.pos != "D"], 40), "D": (sk, lambda d: d[d.pos == "D"], 40), "G": (gk, lambda d: d[d.gamesStarted > 0], 25)}
    rel, yy, sd = {}, {}, {}
    for k, (fr, f, mn) in pick.items():
        r = [x for x in (split_half(f(fr[y]), mn) for y in done) if x is not None]
        rel[k] = round(float(np.mean(r)), 2) if r else None
        sd[k] = round(float(np.mean([f(fr[y]).fpts.std() for y in done])), 1) if done else None
        cs = []
        for a, b in zip(done[:-1], done[1:]):
            A = f(fr[a]).groupby("playerId").fpts.agg(["mean", "count"])
            B = f(fr[b]).groupby("playerId").fpts.agg(["mean", "count"])
            j = A.join(B, lsuffix="a", rsuffix="b").dropna()
            j = j[(j.counta >= mn) & (j.countb >= mn)]
            if len(j) > 10:
                cs.append(j.meana.corr(j.meanb))
        yy[k] = round(float(np.mean(cs)), 2) if cs else None
    out["reliability"], out["year_to_year"], out["sd_game"] = rel, yy, sd

    games = tm.groupby("team").gameId.nunique()
    def tiers(d, mn, slots, held):
        a = d.groupby("playerId").agg(team=("team", "last"), fp=("fpts", "sum"), n=("gameId", "count"))
        a = a[a.n >= mn]
        a["per_tg"] = a.fp / a.team.map(games)
        a["per_g"] = a.fp / a.n
        a = a.sort_values("per_tg", ascending=False)
        repl = a.per_tg.iloc[held: held + 10].mean()
        return dict(elite=round(a.per_tg.iloc[:6].mean(), 2), starter=round(a.per_tg.iloc[:slots].mean(), 2), replacement=round(repl, 2),
                    elite_per_game=round(a.per_g.iloc[:6].mean(), 2))
    # 6 teams: 54 F + 30 D (+6 UTIL, mostly F) + 12 G in lineups; replacement = just past what rosters hold
    out["tiers"] = {"F": tiers(s[s.pos != "D"], 15, 58, 80), "D": tiers(s[s.pos == "D"], 15, 32, 40), "G": tiers(st, 6, 12, 16)}
    out["avg_start"] = round(sum(comp["G"].values()), 2)
    nights = tm.groupby("date").team.nunique() / 32
    out["team_plays_share"] = round(float(nights.mean()), 2)
    return out


def usage(sim, rows, idx_by_team: dict[str, list[int]], kinds_slots=(("F", 9), ("D", 5))) -> dict:
    """How each roster turns the schedule into filled lineup slots, rest of season, from the simulation."""
    from adddrop import goalie_points_confirmed
    sched_games = None
    teams = {}
    for t, ix in idx_by_team.items():
        ix = [i for i in ix if rows[i].get("slot") != "IR" and rows[i].get("model")]
        if not ix:
            continue
        V, k = sim.V[ix], sim.kinds[ix]
        fill = {p: float(np.minimum((V[k == p] > 0).sum(0), n).mean()) for p, n in kinds_slots}
        gi = [i for i in ix if sim.kinds[i] == "G"]
        gstarts = goalie_points_confirmed((sim.V[gi] > 0).astype(float) * sim.share[gi][:, None], sim.share[gi],
                                          [sim.team[j] for j in gi]) if gi else np.zeros(len(sim.days))
        gpts = sim.goalies(tuple(sorted(gi)))
        gpts = gpts.sum() if gpts is not None else 0.0
        teams[t] = dict(goalies=len(gi), ros=round(sim.score(ix)["ros"]), goalie_pts=round(float(gpts)),
                        fill_F=round(fill["F"], 1), fill_D=round(fill["D"], 1), g_starts=round(float(gstarts.mean()), 2))
        if sched_games is None:
            sched_games = (V > 0)
    return teams


def light_nights(sim, ix, sched) -> list[dict]:
    """Average filled F and D slots for one roster, by how many NHL games are on that night."""
    ng = sched.groupby("date").team.nunique() / 2
    V, k = sim.V[ix], sim.kinds[ix]
    df = pd.DataFrame({"games": [ng.get(d, 0) for d in sim.days],
                       "F": np.minimum((V[k == "F"] > 0).sum(0), 9), "D": np.minimum((V[k == "D"] > 0).sum(0), 5)})
    df = df[df.games > 0]
    bins = [(1, 4, "1-4 games"), (5, 8, "5-8 games"), (9, 12, "9-12 games"), (13, 16, "13+ games")]
    out = []
    for lo, hi, lab in bins:
        d = df[(df.games >= lo) & (df.games <= hi)]
        if len(d):
            out.append(dict(label=lab, nights=int(len(d)), F=round(float(d.F.mean()), 1), D=round(float(d.D.mean()), 1)))
    return out


def stream_value(sim, roster: list[int], fa_idx: list[int], rows, horizon: int = 14, keep_out: set[int] = frozenset()) -> dict | None:
    """What one roster spot earns if used to stream: each day, add the free agent who adds the most to that
    night's lineup (one add a day, the league allows 7 per matchup week). Compared with the player who holds
    that spot now: the roster player who adds least to the lineup over the same days."""
    from adddrop import lineup_points
    days = min(horizon, len(sim.days))
    if days == 0 or not fa_idx:
        return None
    sl = slice(0, days)
    def pts(ix):
        g = sim.goalies(tuple(sorted(ix)))
        return lineup_points(sim.V[ix][:, sl], sim.kinds[ix], g[sl] if g is not None else None)
    full = pts(roster)
    n_g = sum(1 for j in roster if sim.kinds[j] == "G")
    cands = [j for j in roster if j not in keep_out and rows[j].get("model") and not (sim.kinds[j] == "G" and n_g <= 2)]
    if not cands:
        return None
    sk = [j for j in cands if sim.kinds[j] != "G" and rows[j].get("espn_ppg") is not None] or cands
    worst = min(sk, key=lambda j: rows[j].get("proj_ros") or 0)  # same stream spot as nightly_stream
    base = [j for j in roster if j != worst]
    bp = pts(base)
    hold = float(full.sum() - bp.sum())
    gain, picks = np.zeros(days), []
    for t in range(days):
        best, who = 0.0, None
        for a in fa_idx:
            if sim.V[a, t] <= 0 or sim.kinds[a] == "G":
                continue
            ix = base + [a]
            v = lineup_points(sim.V[ix][:, t:t + 1], sim.kinds[ix], (sim.goalies(tuple(sorted(base)))[t:t + 1]
                              if sim.goalies(tuple(sorted(base))) is not None else None))[0] - bp[t]
            if v > best:
                best, who = v, a
        gain[t] = best
        picks.append(rows[who]["name"] if who is not None else None)
    wk = days / 7
    return dict(per_week=round(float(gain.sum() / wk), 1), hold_per_week=round(hold / wk, 1), holder=rows[worst]["name"],
                days=days, nights_used=int((gain > 0).sum()), first=[p for p in picks[:3]])


def nightly_stream(sim, roster: list[int], keep_out: set[int], fa_idx: list[int], rows, nights: int = 2,
                   min_gain: float = 1.0) -> dict | None:
    """Tonight's (and tomorrow's) stream pick for one roster spot.

    roster: the roster after today's add/drop plan. The spot is the one whose player adds least to the
    lineup over the next 14 days (players the plan drops are left out: they're already going). Each night,
    the free agent who adds the most to that night's lineup takes the spot; the next night, he is the drop
    unless he's still the best pick. Only instant adds (free agents, not waivers) and healthy players."""
    from adddrop import lineup_points
    days = min(14, len(sim.days))
    if days == 0:
        return None
    sl = slice(0, days)
    def pts(ix, s=sl):
        g = sim.goalies(tuple(sorted(ix)))
        return lineup_points(sim.V[ix][:, s], sim.kinds[ix], g[s] if g is not None else None)
    n_g = sum(1 for j in roster if sim.kinds[j] == "G")
    cands = [j for j in roster if j not in keep_out and rows[j].get("model") and not (sim.kinds[j] == "G" and n_g <= 2)]
    if not cands:
        return None
    full = pts(roster).sum()
    loss = {j: full - pts([x for x in roster if x != j]).sum() for j in cands}
    # The stream spot is your lowest rest-of-season projection: the model blends four seasons, so a veteran in a
    # cold stretch keeps credit for his track record. Not the 14-day simulation (picked Pastrnak and Toews on
    # 12-09) and not raw season pts/gm (picked Crosby: 1.48 this season, 1.81 projected).
    sk = [j for j in cands if sim.kinds[j] != "G" and rows[j].get("espn_ppg") is not None] or cands
    holder = min(sk, key=lambda j: (rows[j].get("proj_ros") or 0, loss[j]))
    base = [j for j in roster if j != holder]
    out, occ = [], holder  # occ: whoever holds the spot going into the night
    for t in range(min(nights, len(sim.days))):
        one = slice(t, t + 1)
        bp = pts(base, one)[0]
        hold_t = pts(base + [occ], one)[0] - bp
        best, who = 0.0, None
        for a in fa_idx:
            if a == occ or sim.V[a, t] <= 0 or sim.kinds[a] == "G":
                continue
            # never stream away someone who scores more per game this season than the add (he's gone for good)
            if (rows[a].get("espn_ppg") or 0) < (rows[occ].get("espn_ppg") or 0) or (rows[a].get("rate") or 0) < (rows[occ].get("rate") or 0):
                continue  # the add must match him on BOTH season pts/gm and the model's projection
            v = pts(base + [a], one)[0] - bp
            if v > best:
                best, who = v, a
        day = sim.days[t].date().isoformat()
        if who is None or best - hold_t < min_gain:
            out.append(dict(date=day, add=None, keep=rows[occ]["name"], hold=round(float(hold_t), 1)))
            continue
        r = rows[who]
        out.append(dict(date=day, add=r["name"], team=r["team"], pos=r["pos"], rate=round(r.get("rate") or 0, 2),
                        season=r.get("espn_ppg"), gp=r.get("espn_gp"), gain=round(float(best), 1), hold=round(float(hold_t), 1),
                        drop=rows[occ]["name"], first=occ == holder))
        occ = who
    return dict(spot=rows[holder]["name"], spot_14=round(float(loss[holder]), 1), nights=out)
