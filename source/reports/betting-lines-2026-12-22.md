# Do betting lines improve our picks? (2026-12-22)

Free ESPN data only. Weights fitted on seasons up to 2024-25, scored on 2025-26 and 2026-27 (to Dec 21). Opening prices, so nothing from after the game
can leak in. "Right" = the higher-ranked player scored more fantasy points. Ranges are 95% bootstrap intervals over nights
(players and weeks for the pickup test). The bar for going live: at least +0.5 points with the whole range above zero.

## Game odds for goalies: ON for same-day calls
Two starters on the same night, 3,728 starts. "Live model" is `project_goalies`, rebuilt for every night from earlier games only.

| | Both seasons | vs live model | 2025-26 | 2026-27 |
|---|---|---|---|---|
| Goalie's season average | 52.2% | -0.1 (-1.0 to 0.9) | 51.9% | 52.9% |
| Live model | 52.3% | | 51.8% | 53.4% |
| Live model + opening odds | **54.1%** | **+1.9 (0.5 to 3.2)** | 53.1% (+1.3, -0.4 to 3.0) | 56.7% (+3.2, 0.7 to 5.5) |
| Live model + closing odds | 54.3% | +2.0 (0.8 to 3.1) | 53.1% | 57.0% |
| Live model + team ratings built from past odds | 53.7% | +1.4 (0.1 to 2.6) | 52.4% | 56.6% |

- Most of the gain is from this season. Last season alone can't be told apart from zero.
- When two goalies are within 0.5 pts/start, odds (51.7%) and season average (51.5%) are both close to a coin flip, so the Starts tab keeps its tie rule.
- Odds are only out for today's games, so weekly plans and add/drop calls don't change. The team ratings row would work for later days. It passes on both
  seasons together but not on 2025-26 alone, so it is not switched on.

## Player lines for skaters: OFF
Lines on goals, assists, power-play points and shots turned into expected fantasy points; hits and blocks from our model. 2,826 games had lines. 17,808 held-out
player-games on 131 nights. "Live model" is `pickup.py` refitted on earlier seasons only.

| Tonight, same position | Right | vs live model |
|---|---|---|
| Season average | 57.3% | -2.3 |
| Live model | 59.6% | |
| Lines only | 60.0% | +0.4 (0.2 to 0.6) |
| Model + opening lines | 60.0% | +0.4 (0.3 to 0.5) |
| Model + closing lines | 60.1% | +0.5 (0.3 to 0.8) |
| Close calls (model gap under 0.3): model | 53.1% | |
| Close calls: model + opening lines | 54.1% | +1.0 (0.6 to 1.4) |

| Pickups (total points, last 14 days of lines) | Live model | With lines | Change |
|---|---|---|---|
| Next 7 days | 68.41% | 68.45% | +0.04 (-0.05 to 0.16) |
| Rest of season | 72.05% | 72.13% | +0.07 (-0.05 to 0.21) |

The gain for tonight is real but under the bar, and there is none for pickups. The close-call gain could justify a tiebreaker on skater start/sit calls.
Only players with lines are covered. Lines from Dec 2025 to Apr 2026 are nearly all missing.

Scripts: `research/odds_*.py`, `research/props_*.py` (they read and write /tmp/w and use a copy of this folder at /tmp/m). Data: `data/game_odds_2023_2026.csv`, `data/props/`.
