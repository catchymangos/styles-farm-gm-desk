"""Tune on one season, then test out-of-sample on later seasons, and write a report."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from .backtest import goalie_backtest, skater_backtest, summarize_goalies, summarize_skaters
from .config import CURRENT_SEASON, prev_season, season_label
from .data import load_seasons
from .model import Params

TUNE_SEASON = prev_season(CURRENT_SEASON, 2)        # 2024-25
TEST_SEASONS = [prev_season(CURRENT_SEASON, 1), CURRENT_SEASON]


OPP_SETTINGS = {"opp_weight": 0.5, "opp_reg_games": 40.0}


def grid(quick: bool = False):
    if quick:
        return [dict(half_life_days=h, reg_scale=r, toi_half_life_days=30.0) for h in (365.0,) for r in (1.0,)]
    return [dict(half_life_days=h, reg_scale=r, toi_half_life_days=t)
            for h, r, t in itertools.product((180.0, 365.0, 730.0), (0.5, 1.0, 2.0), (15.0, 30.0, 90.0))]


def make_params(g: dict) -> Params:
    g = dict(g)
    rs = g.pop("reg_scale")
    return Params().scaled(rs, **g)


def tune(sk: pd.DataFrame, season: int, quick: bool = False) -> tuple[dict, pd.DataFrame]:
    rows = []
    for g in grid(quick):
        bt = skater_backtest(sk, season, make_params(g))
        s = summarize_skaters(bt, pairs=4000)
        rows.append({**g, "mae_per_game": s.loc["model", "mae_per_game"],
                     "pick_pct": s.loc["model", "pick_better_player_pct"]})
    res = pd.DataFrame(rows).sort_values("mae_per_game")
    best = res.iloc[0][["half_life_days", "reg_scale", "toi_half_life_days"]].to_dict()
    return best, res


def run_backtest_report(out: Path, quick: bool = False):
    seasons = [prev_season(TUNE_SEASON, n) for n in (3, 2, 1)] + [TUNE_SEASON] + TEST_SEASONS
    t = load_seasons(sorted(set(seasons)))
    sk, gk, tm = t["skaters"], t["goalies"], t["teams"]
    best, grid_res = tune(sk, TUNE_SEASON, quick)
    # Opponent strength: tested 2026-11-13. Its effect was ~0 in 2024-25 and positive in
    # 2025-26 and 2026-27 (residual slopes 0.01, 0.47, 1.14), so it is set by hand at a
    # moderate weight from the pooled evidence rather than tuned on 2024-25 alone.
    best.update(OPP_SETTINGS)
    params = make_params(best)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "tuned_params.json").write_text(json.dumps(best, indent=2))

    lines = [f"# Backtest report\n\nTuned on {season_label(TUNE_SEASON)}; tested out-of-sample on "
             f"{', '.join(season_label(s) for s in TEST_SEASONS)}. Every projection uses only games before the "
             "Monday of the week it predicts.\n\nChosen parameters: " + json.dumps(best) + "\n\n"
             "`model_opp` = model x (1 + opp_weight x opponent's fantasy points allowed vs league average, "
             "this season, regressed by opp_reg_games). The opponent weight was set from all three seasons, "
             "so its rows are not a clean out-of-sample test.\n"]
    lines.append("\n## Tuning grid (top 5, by per-game MAE)\n\n" + grid_res.head(5).to_markdown(index=False, floatfmt=".3f") + "\n")
    for s in TEST_SEASONS:
        bt = skater_backtest(sk, s, params)
        bt.to_csv(out.parent / f"backtest_skaters_{s}.csv.gz", index=False)
        summ = summarize_skaters(bt)
        lines.append(f"\n## Skaters, {season_label(s)} ({summ.attrs['n_player_weeks']} player-weeks, "
                     f"top-300 pool; {summ.attrs['n_pairs']} same-position pairs)\n\n")
        lines.append(summ.to_markdown(floatfmt=".3f") + "\n")
        early = bt[bt["week_index"] < 6]
        if len(early):
            se = summarize_skaters(early)
            lines.append(f"\nFirst 6 weeks only (small samples, where regression matters most):\n\n{se.to_markdown(floatfmt='.3f')}\n")
        gb = goalie_backtest(gk, tm, s, params)
        gs = summarize_goalies(gb)
        lines.append(f"\n## Goalies per start, {season_label(s)} ({gs.attrs['n_starts']} starts)\n\n{gs.to_markdown(floatfmt='.3f')}\n")
    lines.append("\nMetrics: mae_per_game = games-weighted mean absolute error of pts/game for the week; "
                 "mae_weekly_total = error of the week's total (model also uses availability); weekly_rank_corr = "
                 "Spearman correlation of projected vs actual weekly totals; pick_better_player_pct = how often the "
                 "method picks the higher-scoring of two same-position players that week (50% = coin flip).\n")
    out.write_text("".join(lines))
    print("".join(lines))
