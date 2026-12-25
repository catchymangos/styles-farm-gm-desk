"""Projection model.

Skaters
  Every counting stat is modelled as a rate per minute of ice time, estimated
  from all past games with exponential time decay (half-life `half_life_days`)
  and regressed toward the position average by `reg_minutes[stat]` minutes of
  league-average play (empirical Bayes / Marcel style). Goals are modelled as
  shots/min x shooting %, with shooting % regressed toward the player's
  position average by `reg_shots` shots, so hot shooting streaks are not
  extrapolated. Ice time is projected separately with a short half-life
  (`toi_half_life_days`) so role changes show up fast.
  Per-game points = sum(weight x rate x projected TOI).
  Availability = share of the team's recent games the player dressed for.

Goalies
  Points per start = 4 P(win) + 1 P(OTL) - 2 GA + 0.2 SV + 3 P(SO), where
  shots against come from the team's (regressed) shots-against rate, save %
  is the goalie's decayed save % regressed by `reg_sv_shots` shots toward the
  league average, P(win) is the team's regressed win rate (log5 against the
  opponent when known), and P(SO) uses a calibrated Poisson on expected GA.
  Starts = goalie's share of the team's recent games.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import GOALIE_WEIGHTS, SKATER_WEIGHTS

RATE_STATS = ["shots", "assists", "ppPoints", "shPoints", "hits", "blockedShots"]


@dataclass(frozen=True)
class Params:
    half_life_days: float = 365.0
    toi_half_life_days: float = 30.0
    reg_toi_games: float = 3.0
    # regression amounts, in minutes of league-average ice time
    reg_minutes: dict = field(default_factory=lambda: {
        "shots": 150.0, "assists": 600.0, "ppPoints": 600.0, "shPoints": 1500.0,
        "hits": 100.0, "blockedShots": 100.0,
    })
    reg_shots: float = 250.0           # shooting % regression, in shots
    avail_window: int = 10             # team games used for availability
    avail_prior: float = 0.9           # prior probability a regular dresses
    avail_prior_games: float = 2.0
    # goalies
    g_half_life_days: float = 365.0
    reg_sv_shots: float = 1500.0
    team_half_life_days: float = 60.0
    reg_team_games: float = 15.0
    start_window: int = 10
    # opponent strength (skaters): projected pts x (1 + opp_weight x how far above/below
    # league average the opponent's fantasy points allowed are, regressed by opp_reg_games)
    opp_weight: float = 0.0
    opp_reg_games: float = 20.0

    def scaled(self, reg_scale: float = 1.0, **kw) -> "Params":
        rm = {k: v * reg_scale for k, v in self.reg_minutes.items()}
        return replace(self, reg_minutes=rm, reg_shots=self.reg_shots * reg_scale, **kw)


def _decay(dates: pd.Series, cutoff: pd.Timestamp, half_life: float) -> np.ndarray:
    age = (cutoff - dates).dt.days.to_numpy(dtype=float)
    return np.power(0.5, age / half_life)


def _norm_pos(p: str) -> str:
    return "D" if p == "D" else "F"


def project_skaters(sk: pd.DataFrame, cutoff, params: Params = Params(),
                    teams: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-game projections for every skater with games before `cutoff`.

    sk: skater game table (see data.normalize_skater_rows). Only rows with
    date < cutoff are used, so this is safe to call inside a backtest.
    """
    cutoff = pd.Timestamp(cutoff)
    hist = sk[sk["date"] < cutoff].copy()
    if hist.empty:
        return pd.DataFrame()
    hist["grp"] = hist["pos"].map(_norm_pos)
    hist["mins"] = hist["toi"].fillna(hist.groupby("grp")["toi"].transform("median")) / 60.0
    hist["w"] = _decay(hist["date"], cutoff, params.half_life_days)
    hist["wt"] = _decay(hist["date"], cutoff, params.toi_half_life_days)
    for c in RATE_STATS + ["goals"]:
        hist[c] = hist[c].fillna(0)

    # position (F/D) league rates per minute, decayed the same way
    lg = {}
    for grp, g in hist.groupby("grp"):
        wm = (g["w"] * g["mins"]).sum()
        lg[grp] = {c: (g["w"] * g[c]).sum() / wm for c in RATE_STATS}
        ws = (g["w"] * g["shots"]).sum()
        lg[grp]["sh_pct"] = (g["w"] * g["goals"]).sum() / ws if ws else 0.09
        lg[grp]["toi"] = (g["w"] * g["mins"]).sum() / g["w"].sum()

    # weighted sums per player
    for c in RATE_STATS + ["goals"]:
        hist[f"w_{c}"] = hist["w"] * hist[c]
    hist["w_mins"] = hist["w"] * hist["mins"]
    hist["wt_mins"] = hist["wt"] * hist["mins"]
    agg = hist.groupby("playerId").agg(
        name=("name", "last"), pos=("pos", "last"), grp=("grp", "last"), team=("team", "last"),
        last_date=("date", "max"), gp_all=("gameId", "count"),
        w_mins=("w_mins", "sum"), wt=("wt", "sum"), wt_mins=("wt_mins", "sum"),
        **{f"w_{c}": (f"w_{c}", "sum") for c in RATE_STATS + ["goals"]},
    )
    season = hist["season"].max()
    cur = hist[hist["season"] == season].groupby("playerId").agg(
        gp=("gameId", "count"), fpts_total=("fpts", "sum"), goals_cur=("goals", "sum"),
        shots_cur=("shots", "sum"), toi_cur=("mins", "mean"))
    agg = agg.join(cur, how="left")
    agg[["gp", "fpts_total", "goals_cur", "shots_cur"]] = agg[["gp", "fpts_total", "goals_cur", "shots_cur"]].fillna(0)

    out = agg[["name", "pos", "grp", "team", "last_date", "gp", "gp_all", "fpts_total", "goals_cur", "shots_cur", "toi_cur"]].copy()
    out["fpg_season"] = np.where(out["gp"] > 0, out["fpts_total"] / out["gp"].clip(lower=1), np.nan)

    # projected ice time: short-memory decayed mean, regressed toward the position average
    lg_toi = agg["grp"].map(lambda g: lg[g]["toi"])
    out["toi_proj"] = (agg["wt_mins"] + params.reg_toi_games * lg_toi) / (agg["wt"] + params.reg_toi_games)

    per_game = {}
    for c in RATE_STATS:
        R = params.reg_minutes[c]
        lr = agg["grp"].map(lambda g, c=c: lg[g][c])
        rate = (agg[f"w_{c}"] + R * lr) / (agg["w_mins"] + R)
        per_game[c] = rate * out["toi_proj"]
    lg_sh = agg["grp"].map(lambda g: lg[g]["sh_pct"])
    sh = (agg["w_goals"] + params.reg_shots * lg_sh) / (agg["w_shots"] + params.reg_shots)
    out["sh_pct_proj"] = sh
    per_game["goals"] = per_game["shots"] * sh
    for c, v in per_game.items():
        out[f"p_{c}"] = v
    out["proj_fpg"] = sum(SKATER_WEIGHTS[c] * per_game[c] for c in SKATER_WEIGHTS)

    # availability: games dressed / team games over the team's last N games before cutoff
    out["avail"] = _availability(hist, out, params)
    return out.reset_index()


def _availability(hist: pd.DataFrame, out: pd.DataFrame, params: Params) -> pd.Series:
    tg = hist[["team", "gameId", "date"]].drop_duplicates(["team", "gameId"]).sort_values("date")
    recent = tg.groupby("team").tail(params.avail_window)
    rec_ids = recent.groupby("team")["gameId"].apply(set).to_dict()
    played = hist.groupby("playerId")["gameId"].apply(set).to_dict()
    # a traded player is only judged on his new team's games since he joined it
    joined = hist.groupby(["playerId", "team"])["date"].min().to_dict()
    gdate = tg.set_index("gameId")["date"].to_dict()
    res = {}
    for pid, team in out["team"].items():
        since = joined.get((pid, team))
        ids = {g for g in rec_ids.get(team, set()) if since is None or gdate.get(g, since) >= since}
        n = len(ids)
        k = len(ids & played.get(pid, set()))
        res[pid] = (k + params.avail_prior * params.avail_prior_games) / (n + params.avail_prior_games)
    return pd.Series(res)


# ----------------------------------------------------------------- opponents
def opponent_index(sk: pd.DataFrame, cutoff, reg_games: float = 20.0) -> pd.DataFrame:
    """How generous each team's defence is to F and D, this season, before `cutoff`.

    Returns index team, columns F and D: (regressed pts allowed per player-game /
    league average) - 1. +0.10 means the team allows 10% more fantasy points than
    average to that position group. Teams with few games are pulled toward 0.
    """
    cutoff = pd.Timestamp(cutoff)
    h = sk[sk["date"] < cutoff]
    if h.empty:
        return pd.DataFrame(columns=["F", "D"], dtype=float)
    h = h[h["season"] == h["season"].max()].copy()
    h["grp"] = h["pos"].map(_norm_pos)
    per_game = h.groupby(["opp", "grp", "gameId"])["fpts"].mean().reset_index()
    out = {}
    for grp, g in per_game.groupby("grp"):
        lg = g["fpts"].mean()
        t = g.groupby("opp")["fpts"].agg(["sum", "count"])
        reg = (t["sum"] + reg_games * lg) / (t["count"] + reg_games)
        out[grp] = reg / lg - 1.0
    return pd.DataFrame(out).fillna(0.0)


def opponent_multiplier(index: pd.DataFrame, opps, grp: str, weight: float) -> float:
    """Average multiplier over a list of opponents for one position group."""
    opps = list(opps)
    if not opps or weight == 0 or index.empty or grp not in index:
        return 1.0
    vals = [index[grp].get(o, 0.0) for o in opps]
    return float(1.0 + weight * np.mean(vals))


# ----------------------------------------------------------------- goalies
def team_strength(teams: pd.DataFrame, cutoff, params: Params = Params()) -> pd.DataFrame:
    cutoff = pd.Timestamp(cutoff)
    h = teams[teams["date"] < cutoff].copy()
    season = h["season"].max()
    h = h[h["season"] == season]  # teams change a lot between seasons
    lg_sa = h["shotsAgainst"].mean() if len(h) else 29.0
    lg_gf = h["goalsFor"].mean() if len(h) else 3.0
    h["w"] = _decay(h["date"], cutoff, params.team_half_life_days)
    R = params.reg_team_games
    g = h.groupby("team").apply(lambda d: pd.Series({
        "sa_pg": ((d["w"] * d["shotsAgainst"]).sum() + R * lg_sa) / (d["w"].sum() + R),
        "win_pct": ((d["w"] * d["win"]).sum() + R * 0.5) / (d["w"].sum() + R),
        "gf_pg": ((d["w"] * d["goalsFor"].fillna(lg_gf)).sum() + R * lg_gf) / (d["w"].sum() + R),
        "games": len(d),
    }), include_groups=False)
    g.attrs["lg_sa"] = lg_sa
    return g


def project_goalies(gk: pd.DataFrame, teams: pd.DataFrame, cutoff, params: Params = Params()) -> pd.DataFrame:
    cutoff = pd.Timestamp(cutoff)
    hist = gk[gk["date"] < cutoff].copy()
    if hist.empty:
        return pd.DataFrame()
    ts = team_strength(teams, cutoff, params)
    hist["w"] = _decay(hist["date"], cutoff, params.g_half_life_days)
    lg_sv = hist["saves"].sum() / max(hist["shotsAgainst"].sum(), 1)
    starts = hist[hist["gamesStarted"] > 0]
    lg_otl = (starts["otLosses"].sum() / max(len(starts), 1))
    lg_so = (starts["shutouts"].sum() / max(len(starts), 1))
    agg = hist.groupby("playerId").agg(
        name=("name", "last"), team=("team", "last"), last_date=("date", "max"),
        w_sv=("saves", lambda s: (s * hist.loc[s.index, "w"]).sum()),
        w_sa=("shotsAgainst", lambda s: (s * hist.loc[s.index, "w"]).sum()))
    season = hist["season"].max()
    cur = hist[hist["season"] == season].groupby("playerId").agg(
        gs=("gamesStarted", "sum"), gp=("gameId", "count"), fpts_total=("fpts", "sum"),
        sv_cur=("saves", "sum"), sa_cur=("shotsAgainst", "sum"))
    out = agg.join(cur, how="left").fillna({"gs": 0, "gp": 0, "fpts_total": 0, "sv_cur": 0, "sa_cur": 0})
    out["sv_proj"] = (out["w_sv"] + params.reg_sv_shots * lg_sv) / (out["w_sa"] + params.reg_sv_shots)
    out["sv_cur_pct"] = np.where(out["sa_cur"] > 0, out["sv_cur"] / out["sa_cur"].clip(lower=1), np.nan)
    out["fp_per_start_season"] = np.where(out["gs"] > 0, out["fpts_total"] / out["gs"].clip(lower=1), np.nan)
    out["sa_pg"] = out["team"].map(ts["sa_pg"]).fillna(ts.attrs["lg_sa"])
    out["win_pct"] = out["team"].map(ts["win_pct"]).fillna(0.5)

    # calibrate Poisson shutout factor to the league rate
    lam_all = out["sa_pg"] * (1 - out["sv_proj"])
    so_cal = lg_so / max(np.exp(-lam_all).mean(), 1e-6)
    out["_so_cal"] = so_cal
    out["_lg_otl"] = lg_otl

    # start share over the team's last N games
    tg = teams[(teams["date"] < cutoff) & (teams["season"] == season)].sort_values("date")
    recent = tg.groupby("team").tail(params.start_window)
    rec_ids = recent.groupby("team")["gameId"].apply(set).to_dict()
    started = hist[hist["gamesStarted"] > 0].groupby("playerId")["gameId"].apply(set).to_dict()
    share = {}
    for pid, team in out["team"].items():
        ids = rec_ids.get(team, set())
        share[pid] = (len(ids & started.get(pid, set())) + 0.5) / (len(ids) + 1.0)
    out["start_share"] = pd.Series(share)
    pts = per_start_points(out["sv_proj"], out["sa_pg"], out["win_pct"], 0.5, lg_otl, so_cal)
    out["proj_fp_start"] = pts
    return out.reset_index()


def log5(a, b):
    return a * (1 - b) / (a * (1 - b) + b * (1 - a))


def per_start_points(sv, sa, win_pct, opp_win_pct, lg_otl, so_cal):
    p_win = log5(np.asarray(win_pct, float), np.asarray(opp_win_pct, float))
    ga = sa * (1 - sv)
    saves = sa * sv
    p_otl = lg_otl * (1 - p_win) / 0.5
    p_so = np.clip(so_cal * np.exp(-ga), 0, 1)
    W = GOALIE_WEIGHTS
    return W["wins"] * p_win + W["otLosses"] * p_otl + W["goalsAgainst"] * ga + W["saves"] * saves + W["shutouts"] * p_so
