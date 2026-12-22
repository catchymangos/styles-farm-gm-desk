# Do new linemates, a better power-play unit or a new coach come before a breakout? (2026-12-22)

**Breakout** = points per game over the next 28 days at least 0.5 above the player's season average so far (10+ games
played, 5+ games in the 28 days, league scoring).

## Answer
| Change | Broke out | Model already expected | Beyond the model (95% range) | Verdict |
|---|---|---|---|---|
| Moved up to a better power-play unit | 21.6% | 12.2% | +9.4 (5.0 to 14.1) | Real, but the breakout watch already catches it |
| New, better even-strength linemates | 15.4% | 13.6% | +1.8 (0.3 to 3.6) | Small; not confirmed on held-out seasons |
| New coach in the last 28 days | 15.4% | 13.4% | +2.0 (-0.8 to 5.2) | Nothing shown; 19 changes is too few to rule out a small effect |

2021-22 to 2026-27, the 450 most relevant skaters each week (coach and linemate rows: ranks 100 to 450, the pickup range).
About 12% of everyone breaks out at any time.

**Nothing here should change the projection or the breakout chance.** The flag is useful as a reason to show next to a name.

## The power-play signal
Flag: under 35% of his team's power-play time before, 50% or more over his last 3 games, next to better scorers than before.

- Same direction in all six seasons, for forwards (+9.4) and defencemen (+9.3), and without traded players or anyone
  who missed one of his last 10 team games (+9.8).
- Counting only the first week it fires, on the held-out seasons (2025-26, 2026-27): 25% broke out against 13% expected,
  +12.2 (4.4 to 20.1), 103 cases, 85 players.
- More power-play time without better mates: +2.4 (-3.0 to 8.5), 150 cases.
- The average gain is small: 1.43 pts/gm before, 1.51 after. About four in five flagged players do not break out.
- About 40% of the jump in power-play share is still there four weeks later.

## Why it is not added to the model
- **Breakout watch** (`fmodel/breakout.py`) already uses power-play share. For flagged players on the held-out seasons it said
  19.6% and 21.6% broke out: +2.0 (-5.1 to 9.0). Adding the flag moved its top 20 by +0.7 per 100 names (-0.3 to 1.7).
  Adding linemates, power-play mates or a new coach moved it by -0.7 to -0.2, all ranges including zero.
- **Picking the better of two players** on points per game, held-out seasons: next 28 days +0.08 points (-0.13 to 0.28), next
  7 days +0.03 (-0.15 to 0.25), rest of season +0.02 (-0.12 to 0.18), from adding linemate and power-play mate changes.

## Linemates
A forward's linemate quality is the projected offence of the forwards he shares 5v5 ice with, weighted by time. "Better" is
0.10 or more above his earlier games with at least one new regular linemate, last 3 games. About 40% of the jump is left
four weeks later. On the held-out seasons: +2.9 (-0.6 to 6.8) in the pickup range, +0.1 (-2.8 to 3.5) in the top 300.

## Coaches
19 in-season changes with a usable follow-up. In the first 14 days 14.8% of the pickup range broke out against 13.8% expected;
over 28 days, points per game against the model were 0.00 (-0.05 to 0.05). The held-out seasons had only two or three usable
changes, so this row has no separate held-out test.

## How it was tested
- NHL shift charts for every regular-season game from 2020-21 to 2026-12-21, about 8,000 games, second by second. Where the chart
  was empty (about 46% of this season so far, 57 games of 2024-25) the NHL HTML time-on-ice reports were used. Coaches come
  from the NHL game pages.
- Features use only games before each week. The model was fitted on earlier seasons only. The 12 flags were set before any result was
  seen, then read on 2021-22 to 2024-25 and on 2025-26 and 2026-27 (held out) side by side. Ranges resample players (coaches: resample coaching changes).
- "Already expected" is a breakout chance from the model's projection and the season average, fitted without the season
  being scored and levelled to that season's overall breakout rate.

## Limits
- 12 flags were read, so one could look good by luck. The power-play one is far outside that; the linemate one is not.
- A flag needs about 3 games to show, so it lags news reports of a new unit.
- Injuries to other players cause many promotions; the test does not separate those from a coach's choice.

## Files
- `data/lines/weekly.csv.gz`: one row per player per week (playerId, season, week as in `pickup.checkpoints`). `_new` = last 3
  games, `_old` = earlier this season. `evq`/`ppq` = quality of linemates / power-play mates, `pps` = share of team power-play
  time, `*_new_mates` = how many regular mates are new, `pp_promoted`, `pp_demoted`, `coach_days` = days since a new coach started.
- `data/lines/pairs_*.csv.gz`: seconds each pair of teammates shared, per game.
- `fmodel/lines.py`: `--collect` (new games), `--now` (today's promotions), `--table`. `research/lines_addon.py`: the breakout-watch test.
