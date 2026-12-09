"""How this league's scoring rewards each position and stat (2026-12-09, Sameer: "evaluate the entire scoring meta").

Uses NHL game data already cached by fmodel (data/tables), scored with the league's rules.
Prints a JSON summary used by dashboard/meta.py and the report."""
import json, sys
import numpy as np, pandas as pd

T = "data/tables/"
SEASONS = ["20232024", "20242025", "20252026", "20262027"]
sk = {s: pd.read_csv(f"{T}skaters_{s}.csv.gz") for s in SEASONS}
gk = {s: pd.read_csv(f"{T}goalies_{s}.csv.gz") for s in SEASONS}
tm = {s: pd.read_csv(f"{T}teams_{s}.csv.gz") for s in SEASONS}
out = {}

# 1. Where the points come from (this season)
s, g = sk["20262027"].copy(), gk["20262027"].copy()
s["grp"] = np.where(s["pos"] == "D", "D", "F")
comp = {}
for grp, d in s.groupby("grp"):
    parts = {"Goals": 2 * d.goals.sum(), "Assists": d.assists.sum(), "PP points": .5 * d.ppPoints.sum(), "SH points": .5 * d.shPoints.sum(),
             "Shots": .1 * d.shots.sum(), "Hits": .1 * d.hits.sum(), "Blocks": .5 * d.blockedShots.sum()}
    tot = sum(parts.values()); comp[grp] = {k: round(v / tot, 3) for k, v in parts.items()}
st = g[g.gamesStarted > 0]
parts = {"Wins": 4 * st.wins.sum(), "Saves": .2 * st.saves.sum(), "Goals against": -2 * st.goalsAgainst.sum(),
         "Shutouts": 3 * st.shutouts.sum(), "OT losses": st.otLosses.sum()}
comp["G"] = {k: round(v / len(st), 2) for k, v in parts.items()}  # per start
out["composition"] = comp

# 2. Per-game spread and reliability, by position, pooled over complete seasons
def split_half(df, key, val, min_n):
    r = []
    for _, d in df.groupby(key):
        d = d.sort_values("date")
        if len(d) < min_n: continue
        r.append((d[val].iloc[0::2].mean(), d[val].iloc[1::2].mean()))
    a = np.array(r); c = np.corrcoef(a[:, 0], a[:, 1])[0, 1]
    return round(2 * c / (1 + c), 2), len(a)   # Spearman-Brown: reliability of the full-season average
rel = {}
for name, frames, filt, mn in [("F", sk, lambda d: d[d.pos != "D"], 40), ("D", sk, lambda d: d[d.pos == "D"], 40),
                               ("G", gk, lambda d: d[d.gamesStarted > 0], 25)]:
    rs = [split_half(filt(frames[x]), "playerId", "fpts", mn) for x in SEASONS[:3]]
    sd = np.mean([filt(frames[x]).fpts.std() for x in SEASONS[:3]])
    rel[name] = dict(reliability=round(np.mean([r[0] for r in rs]), 2), players=int(np.mean([r[1] for r in rs])), sd_game=round(sd, 2))
# goalie components: wins (team) vs save %
wr, svr = [], []
for x in SEASONS[:3]:
    d = gk[x][gk[x].gamesStarted > 0].copy(); d["svp"] = d.saves / d.shotsAgainst.clip(lower=1)
    d["w4"] = 4 * d.wins; d["svpts"] = .2 * d.saves - 2 * d.goalsAgainst
    wr.append(split_half(d, "playerId", "w4", 25)[0]); svr.append(split_half(d, "playerId", "svpts", 25)[0])
rel["G"]["wins_part"] = round(np.mean(wr), 2); rel["G"]["saves_minus_ga_part"] = round(np.mean(svr), 2)
out["reliability"] = rel

# 3. Year to year: does a strong fantasy goalie stay strong? (per start, 25+ starts both years)
yy = {}
for name, frames, filt, mn in [("F", sk, lambda d: d[d.pos != "D"], 40), ("D", sk, lambda d: d[d.pos == "D"], 40), ("G", gk, lambda d: d[d.gamesStarted > 0], 25)]:
    cs = []
    for a, b in zip(SEASONS[:2], SEASONS[1:3]):
        A = filt(frames[a]).groupby("playerId").fpts.agg(["mean", "count"]); B = filt(frames[b]).groupby("playerId").fpts.agg(["mean", "count"])
        j = A.join(B, lsuffix="a", rsuffix="b").dropna(); j = j[(j.counta >= mn) & (j.countb >= mn)]
        cs.append(j.meana.corr(j.meanb))
    yy[name] = round(float(np.mean(cs)), 2)
out["year_to_year"] = yy

# 4. Per lineup slot per team game: starters vs replacement in a 6-team league, this season
def per_team_game(df, val_col="fpts", gfilter=None):
    games = tm["20262027"].groupby("team").gameId.nunique()
    d = df if gfilter is None else gfilter(df)
    agg = d.groupby("playerId").agg(name=("name", "last"), team=("team", "last"), fp=(val_col, "sum"), n=("gameId", "count"))
    agg["tg"] = agg.team.map(games)
    agg["per_tg"] = agg.fp / agg.tg
    agg["per_g"] = agg.fp / agg.n
    return agg
F = per_team_game(s[s.pos != "D"]); D = per_team_game(s[s.pos == "D"]); G = per_team_game(g[g.gamesStarted > 0])
G["per_g"] = G.fp / G.n
slots = {"F": 54 + 4, "D": 30 + 2, "G": 12}   # 6 teams x (9 F, 5 D, 2 G); the 6 UTIL spots split about 4 F / 2 D
held = {"F": 6 * 9 + 6 + 20, "D": 6 * 5 + 10, "G": 16}  # roughly how deep each position is rostered (bench included)
tier = {}
for k, df, mn in [("F", F, 15), ("D", D, 15), ("G", G, 6)]:
    q = df[df.n >= mn].sort_values("per_tg", ascending=False)
    top = q.per_tg.iloc[: slots[k]]
    repl = q.per_tg.iloc[held[k]: held[k] + 10].mean()
    tier[k] = dict(elite=round(q.per_tg.iloc[:6].mean(), 2), starter_avg=round(top.mean(), 2), last_starter=round(top.iloc[-1], 2),
                   replacement=round(repl, 2), elite_over_repl=round(q.per_tg.iloc[:6].mean() - repl, 2),
                   starter_over_repl=round(top.mean() - repl, 2),
                   per_start_elite=round(q.per_g.iloc[:6].mean(), 2) if k == "G" else None)
out["per_team_game"] = tier

# 5. Goalie slot fill: share of team games a starter actually starts, and nights a 2-goalie set leaves a slot empty
starts = g[g.gamesStarted > 0].groupby("playerId").agg(team=("team", "last"), gs=("gameId", "count"))
tg = tm["20262027"].groupby("team").gameId.nunique()
starts["share"] = starts.gs / starts.team.map(tg)
top_share = starts.sort_values("share", ascending=False).groupby("team").share.first()
out["starter_share"] = dict(median=round(top_share.median(), 2), top8=round(top_share.sort_values().iloc[-8:].mean(), 2))
# a 2-goalie set fills on average this many of its 2 slot-nights per calendar night (NHL plays ~ 7.5 games a night out of 16 possible)
nights = tm["20262027"].groupby("date").team.nunique() / 32
out["team_plays_share_of_nights"] = round(float(nights.mean()), 2)
print(json.dumps(out, indent=1))
