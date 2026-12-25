"""League scoring: turns raw stat lines into fantasy points."""
from __future__ import annotations

import pandas as pd

from .config import GOALIE_WEIGHTS, SKATER_WEIGHTS

SKATER_STATS = list(SKATER_WEIGHTS)
GOALIE_STATS = list(GOALIE_WEIGHTS)


def skater_points(df: pd.DataFrame | dict) -> pd.Series | float:
    """Fantasy points for skater stat lines (DataFrame rows or one dict)."""
    if isinstance(df, dict):
        return float(sum(SKATER_WEIGHTS[k] * float(df.get(k, 0) or 0) for k in SKATER_WEIGHTS))
    total = pd.Series(0.0, index=df.index)
    for k, w in SKATER_WEIGHTS.items():
        total = total + w * df[k].fillna(0).astype(float)
    return total


def goalie_points(df: pd.DataFrame | dict) -> pd.Series | float:
    if isinstance(df, dict):
        return float(sum(GOALIE_WEIGHTS[k] * float(df.get(k, 0) or 0) for k in GOALIE_WEIGHTS))
    total = pd.Series(0.0, index=df.index)
    for k, w in GOALIE_WEIGHTS.items():
        total = total + w * df[k].fillna(0).astype(float)
    return total
