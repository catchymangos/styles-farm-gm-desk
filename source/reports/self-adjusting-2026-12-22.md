# Does a self-adjusting model pick better players? (2026-12-22)

**No, not beyond the adjusting it already does.** Feeding it new stats every day clearly helps. Letting it rewrite its own
formula, or correct itself from its own misses, adds nothing measurable. Neither was switched on.

Code: `fmodel/adapt.py`. Re-run: `python -m fmodel.adapt --test` (about 1 min).

## How it was tested
- 2025-26 and 2026-27 (to Dec 18 games) replayed week by week. Each week, every method saw only games already played.
- Score: how often it picks the higher-scoring of two same-position skaters, on total points, among the 300 most relevant.
- Settings were chosen on 2022-23 to 2024-25. Ranges are 95% bootstrap intervals that resample players and weeks.
- "Live model" is the pickup model from earlier the same day, with weights fitted on earlier seasons.

## Result, both test seasons together
| | Next 7 days | vs live | Rest of season | vs live |
|---|---|---|---|---|
| Live model | 70.2% | | 72.6% | |
| Re-learns its formula every week | 70.2% | +0.01 (-0.04 to 0.07) | 72.6% | +0.02 (-0.07 to 0.12) |
| Learns from its misses on each player | 70.2% | +0.01 (-0.05 to 0.07) | 72.6% | -0.01 (-0.11 to 0.10) |
| Hindsight: weights fitted on the test season itself | 70.4% | +0.15 (0.00 to 0.30) | 73.5% | +0.90 (0.46 to 1.29) |

Hindsight is not a usable method. It is roughly the most that re-weighting these inputs could gain, so for a one-week pickup
there is almost nothing for any re-weighting scheme to find.

## What adjusting is worth today
| Players who dressed last game | Stats 4 weeks old | Live model | Gain |
|---|---|---|---|
| Next 7 days | 64.5% | 66.8% | +2.3 (1.5 to 3.1) |
| Rest of season | 69.4% | 71.0% | +1.7 (1.1 to 2.3) |

More seasons of history help too: weights learned from 2020-21 alone are 0.5 points worse for the rest of the season
(0.1 to 0.9) than weights learned from every earlier season. So the once-a-year refit is worth keeping.

## Why it doesn't help
- The formula barely changes from year to year: weights from the last season alone score the same as weights from all of them
  (-0.06 for the rest of the season, -0.34 to 0.22).
- The model already sees each player's last 4, 12, 35 and 100 games, so a hot or cold run is in the forecast. Counting the
  misses again double-counts luck: the more weight recent misses got, the worse it did (up to 1.7 points worse on pts/gm).

## Also tried on the tuning seasons
- This season counting 1, 3, 10 or 30 times in the weekly refit: 0.0 to +0.04 at best, and worse at 30.
- Correcting for misses by team, for games-played misses, and for recent misses only: zero or worse.

## Goalies
A formula learned from past seasons looked 2.2 points better than the live one for the rest of the season on 2022-23 to
2024-25 (0.5 to 4.1), but on the test seasons the gain was 0.9 and could be zero (-1.3 to 3.5). Weekly re-learning added 0.0
(-0.3 to 0.3). Goalies left as they are. This check was a one-off script and is not in `adapt.py`.

## The bar for next time
`adapt.verdict` says switch only if a challenger gains at least 0.5 points and its whole range is above zero.
