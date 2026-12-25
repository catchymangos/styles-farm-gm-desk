# Trade finder test (2026-12-25)

Code: `research/trade_finder_test.py`. Bar set before the first run: up to three accepted deals add 1.0+ real lineup points a week, whole 95% range above zero, positive in four of five seasons. Nothing was tuned. **Passed.**

Six simulated teams, 13 season-and-week starting points (weeks 6, 10 and 14, 2022-23 to 2026-27), six seats each. My team makes its free-agent upgrades first. Points a week to the end of the season, against making no trade:

| Setup | One deal | Up to three deals | Seasons positive (up to three) |
|---|---|---|---|
| Every team holds four goalies | +1.75 (0.91 to 2.54) | +5.42 (3.82 to 6.93) | 5 of 5 |
| Rivals hold two or three goalies, as in the real league | +2.67 (1.82 to 3.50) | +4.35 (3.21 to 5.51) | 5 of 5 |
| Same, only deals giving a goalie for a skater | +2.69 (1.86 to 3.50) | +3.46 (2.50 to 4.40) | 5 of 5 |

- The first deal came out ahead 76% of the time. The model expected slightly more than happened (+2.97 against +2.67).
- Requiring the deal to look fair to them on last season's average too changes nothing: +1.70 and +5.30.

## Limits
Every offer is accepted, which is the big one. Rosters are simulated and stay fixed afterwards, so later pickups could shrink the gain. In a 2-for-1 the open spot goes to a free agent, whose points are in the total. Goalies on the same NHL team are not linked. Offers that use a player the plan would drop were added after this test and use the same scoring, but were not replayed. These seasons were used in earlier project tests, so this is not a clean holdout. It replaces the rough skater-only sizing in `brainstorm-2026-12-25.md`.
