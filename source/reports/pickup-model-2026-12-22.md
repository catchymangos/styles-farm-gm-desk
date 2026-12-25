# Picking the better player: what helped and what didn't (2026-12-22)

Code: `fmodel/pickup.py` (model), `fmodel/picktest.py` (test). Re-run: `python -m fmodel.pickup --test` (about 30 s).

## How it was tested
- Every pair of same-position skaters among the 300 most relevant each week (F with F, D with D). The method is right when the
  player it ranks higher scores more fantasy points.
- About 30 variants were compared on 2023-24 and 2024-25 only. The chosen one was then scored on 2025-26 and 2026-27 (to Dec 21),
  with weights fitted only on earlier seasons.
- Ranges are 95% bootstrap intervals that resample players and weeks.
- "Old model" is the version live until today, refitted the same way.

## Result on the held-out seasons (2025-26 and 2026-27 together)
| Total fantasy points | season average | season average x games scheduled | old model | new model | new vs season average | new vs old |
|---|---|---|---|---|---|---|
| Next 7 days | 59.1% | 62.9% | 67.7% | **70.2%** | +11.0 (9.4 to 12.6) | +2.4 (1.8 to 3.1) |
| Rest of season | 65.1% | 65.2% | 69.9% | **72.7%** | +7.5 (5.4 to 9.8) | +2.8 (1.7 to 3.8) |

When the new model and season average disagree, the new model is right 67% of the time for the next 7 days and 66% for the
rest of the season. The gain over the old model holds in each season: 2025-26 +2.4 and +3.0, 2026-27 +2.4 and +2.1.

**The add/drop scan gains less.** It already treated healthy players as at least 90% available, which avoided part of the old
model's error. Against that rule, for players who dressed for their team's last game:

| | season average x games | old add/drop rule | new model | new vs old rule |
|---|---|---|---|---|
| Next 7 days | 63.8% | 66.5% | 66.9% | +0.4 (0.1 to 0.7) |
| Rest of season | 65.3% | 71.1% | 72.1% | +1.0 (0.3 to 1.7) |

## What helped
- **Forecasting games played** (most of the gain: +2.3 of the 2.4 for a week, +2.2 of the 2.8 for the rest of the season). The old
  model used the share of the last 10 games dressed. The new one learns from games missed in a row, durability over this and the last
  two seasons, and ice time.
- **A new points-per-game formula** fitted on six seasons instead of two, with four recency averages of every stat: +0.6 for the rest
  of the season (0.1 to 1.1).

## What didn't
- On points per game alone, new against old on the held-out seasons is +0.4 for the rest of the season (-0.1 to 1.0), so not
  separable from zero.
- Power-play time, shot attempts and even-strength / short-handed minutes: about 0.3 points better on the tuning seasons but
  only 0.1 on the held-out ones. Left out; they would also add two downloads a day.
- Boosted trees (LightGBM) instead of a linear formula: no better on the held-out seasons.
- Deeper trees, longer training, and training on the last three seasons only: no better.

## Why one week of points per game can't go much higher
Knowing every player's exact true level would pick the better points-per-game week about 66% of the time (2025-26, simulated from
players' own game logs). Season average gets 61%, the old model 64%. The rest is one-week luck.

## Limits
- Skaters only. Goalie projections are unchanged and still weak.
- The backtest has no injury news. ESPN's status is used live, so part of the 7-day gain (spotting players who are out) was already
  covered on the desk. The second table is the fairer guide for healthy players.
- 2025-26 had been used in earlier project tests of the old model. This season had not been used to tune this one.
