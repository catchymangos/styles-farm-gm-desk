# Better goalie forecasts: how much will he play? (2026-12-29)

**Switched on: a learned forecast of each goalie's share of his team's starts.** Before, the model assumed a goalie would keep
starting at the rate of his team's last 10 games until April. A learned points-per-start formula was also tested and left off.

Code: `fmodel/goalies.py`. Test: `python -m fmodel.goalies --test` (about 30 s). Refit each summer: `python -m fmodel.goalies --fit`.

## How it was tested
- Goalie game logs back to 2012-13 (11 more seasons than before). Every week of every season is a checkpoint that sees only earlier games.
- Inputs and settings were chosen on 2017-18 to 2022-23. The bar was set before one run on 2023-24 to 2026-27: a gain of 0.5+ in
  picking the better of two goalies on total points for the rest of the season, whole 95% range above zero, next week not worse.
- Goalies with at least 20% of their team's starts (this season or last 10) or 30% last season. Weights always come from earlier seasons.
- After that run one detail changed: forecasts for one team's goalies are capped at 100% together. The table is the version that is live.

## Result on 2023-24 to 2026-27
| | Before | Learned starts (on) | Learned starts and pts/start (off) |
|---|---|---|---|
| Rest of season, better of two goalies | 63.7% | 65.3%, +1.7 (0.3 to 3.3) | 65.7%, +2.1 (0.4 to 3.9) |
| Next 7 days, better of two goalies | 56.3% | 56.7%, +0.5 (-0.2 to 1.1) | 57.1%, +0.8 (0.0 to 1.7) |
| Average miss on share of starts, rest of season | 14.5 pts | 11.7 pts | |
| Average miss on share of starts, next 7 days | 19.2 pts | 17.8 pts | |

On the choosing seasons the starts forecast gained +2.4 (1.1 to 3.6).

## Why points per start was left off
Judged alone it picks the better goalie per start 62.8% against 61.6% (+1.2, -1.0 to 3.3): the same size of gain on both sets of
seasons, but the range includes zero, so it missed the bar. Re-test after this season. Season average manages 56.7%.

## What it does
- It leans on the last 3 to 10 games and the whole season together, how long since his last start, his save % against the league over
  three seasons, and the goalies he shares the net with. Extreme shares move toward the middle.
- Used in add/drop, trades, This week, and projected week and rest-of-season points. Points per start, tonight's start/sit calls and
  the Starts tab are unchanged. The paper team keeps the old share so its test stays comparable.

## Limits
- It does not read injury news: it cannot know when a hurt partner is due back.
- Goalie points per start stay hard to call. This improves who will play, not how well.
