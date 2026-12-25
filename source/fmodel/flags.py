"""Regression / breakout signals, computed from underlying rates (no opinions)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def skater_flags(proj: pd.DataFrame, sk: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Adds columns: sh_z, goals_vs_expected, toi_change, form_gap, flag."""
    cutoff = pd.Timestamp(cutoff)
    p = proj.copy()
    exp_goals = p["shots_cur"] * p["sh_pct_proj"]
    var = (p["shots_cur"] * p["sh_pct_proj"] * (1 - p["sh_pct_proj"])).clip(lower=1e-9)
    p["goals_vs_expected"] = p["goals_cur"] - exp_goals
    p["sh_z"] = np.where(p["shots_cur"] > 0, p["goals_vs_expected"] / np.sqrt(var), 0.0)

    hist = sk[sk["date"] < cutoff]
    season = hist["season"].max()
    prev = hist[hist["season"] < season].groupby("playerId")["toi"].mean() / 60.0
    p["toi_prev"] = p["playerId"].map(prev)
    p["toi_change"] = p["toi_cur"] - p["toi_prev"]
    p["form_gap"] = p["fpg_season"] - p["proj_fpg"]

    def label(r):
        tags = []
        if r.gp >= 8 and r.sh_z >= 1.5 and r.goals_vs_expected >= 2.5:
            tags.append("SELL-HIGH: shooting % well above his norm")
        if r.gp >= 8 and r.sh_z <= -1.5 and r.goals_vs_expected <= -2.5:
            tags.append("BUY-LOW: shooting % well below his norm")
        if r.gp >= 5 and pd.notna(r.toi_change) and r.toi_change >= 2.0:
            tags.append(f"ROLE UP: +{r.toi_change:.1f} min TOI vs last season")
        if r.gp >= 5 and pd.notna(r.toi_change) and r.toi_change <= -2.0:
            tags.append(f"ROLE DOWN: {r.toi_change:.1f} min TOI vs last season")
        return "; ".join(tags)

    p["flag"] = p.apply(label, axis=1)
    return p


def goalie_flags(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    se = np.sqrt((g["sv_proj"] * (1 - g["sv_proj"])) / g["sa_cur"].clip(lower=1))
    g["sv_z"] = np.where(g["sa_cur"] > 0, (g["sv_cur_pct"] - g["sv_proj"]) / se, 0.0)

    def label(r):
        if r.sa_cur >= 150 and r.sv_z >= 1.5:
            return "SELL-HIGH: save % above his true-talent estimate"
        if r.sa_cur >= 150 and r.sv_z <= -1.5:
            return "BUY-LOW: save % below his true-talent estimate"
        return ""

    g["flag"] = g.apply(label, axis=1)
    return g
