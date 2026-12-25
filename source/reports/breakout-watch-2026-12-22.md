# What comes before a breakout (2026-12-22)

**Breakout** = points per game over the next 28 days at least 0.5 above the player's season average so far, for a
player with 12+ games who is in the lineup. About 1 regular in 9 does it at any given time.

## Answer
Two things flag a breakout early: the model already rating a player above his season average, and a recent rise in ice
time, share of the team's power play or shot attempts. Together, 34% of each week's top 20 broke out in the held-out
seasons, against 11% of everyone and 13% of the hottest players over the last five games.

| Top 20 a week, 2025-26 and 2026-27 (held out) | Broke out | 95% range | Season pts/gm | Next 28 days |
|---|---|---|---|---|
| Everyone | 11.2% | 10.0 to 12.3 | 1.33 | 1.32 |
| Hottest last 5 games | 12.7% | 9.2 to 16.6 | 1.42 | 1.42 |
| Model above season average | 32.9% | 27.5 to 39.3 | 1.39 | 1.68 |
| Breakout watch (that plus changes) | 34.3% | 29.0 to 40.0 | 1.39 | 1.70 |

Most of the lift comes from the model gap. Adding the changes is worth about 2 more hits per 100 names over four
seasons (range about 0 to 4.6), so that part is not proven. They stay in because they say *why* a player is moving.
Some of any gap comes from season averages that were unluckily low, not from a player improving.

Stated chances against what happened (held out): 4% said, 1% happened; 8%, 5%; 14%, 12%; 24%, 23%; 34%, 30%; 49%, 57%.

## What was screened
122 signals, 30,568 player-weeks, 2021-22 to 2024-25, each asked whether it says anything the model does not know.

- **Held the same direction in all four seasons:** recent rises in ice time, shifts, power-play share and even-strength ice.
- **Weaker:** more shot attempts, more blocks, takeaways, younger players, softer upcoming opponents. Fading after a
  team-wide scoring binge, and after finishing above expected goals.
- **Little or nothing:** high-danger chances, rush chances, rebounds, shot share, on-ice shooting, injury layoffs and
  returns, trades, rookies, form over the past two years, hits, penalties, scoring streaks.

With this many signals some look good by chance, so the survivors were combined and tested on the held-out seasons.
They did not hold up: 31.9% of top names broke out against 33.1% for the model gap alone (difference -1.2, range -5.7 to
3.1). They are not in the watch. Shot share added to the points model changed forward picks by -0.1 points and
defence picks by 0.0.

## Limits
- About two in three names on the list will not break out.
- Nothing here improved the points-per-game projection, so add/drop calls are unchanged.
- The held-out seasons were looked at more than once during this work, so expect live results a little lower.
- Not covered: line combinations and coach changes (separate test), and news before it shows up in ice time.

Code: `fmodel/breakout.py`. Re-run: `python -m fmodel.breakout --test`; refit after each season with `--fit`.
