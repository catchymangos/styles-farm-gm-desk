# Advanced stats: what we can get, and what helps (2026-12-22)

Sameer asked which advanced player and team stats could improve the model, and later shared a research report ranking stats by how well they predict next season. Everything below is measured against the live model, not against season averages.

## Result
- **Skaters: no change.** The stats are real, but the live model already gets what they carry from shots, ice time, power-play points, hits and blocks. The full set from Sameer's report picks the better skater for the rest of the season 72.8% of the time against 72.6% (+0.24, 95% range 0.02 to 0.48) on 2025-26 and 2026-27, and does nothing on 2022-23 to 2024-25 (-0.02, -0.20 to 0.16). The bar to go live is +0.5 with the whole range above zero.
- **Goalies: one gap found and fixed.** The model treated every opponent as average. Adding the opponent's scoring and home ice picks the better of two same-night starters 54.7% against 53.7% (+1.0, 0.4 to 1.6; 11,589 starts, 2022-23 to 2026-27, up in every period). Live since 12-22 for days without betting odds (`dashboard/opponent.py`).
- Goals saved above expected (GSAx) adds nothing to goalie calls: -0.04 (-0.15 to 0.07). Sameer's report says the same.

## What is available
| Stats | Source | History, detail | Status |
|---|---|---|---|
| Expected goals per shot, danger, rebounds, rush | MoneyPuck shot files (free, non-commercial, credit MoneyPuck.com) | every shot; 2020-21 on used here | tested |
| On-ice expected goals for/against, share, relative to teammates, high-danger share | built here from NHL shift charts + MoneyPuck shots | every game, 2020-21 on | tested |
| RAPM (impact on 5v5 expected goals, separated from linemates and opponents) | built here from the same data | every week, 2021-22 on | tested |
| Primary/secondary assists, zone starts, relative shot share, power-play and penalty-kill time | NHL stats reports and shift charts | every game | tested |
| Skating speed, bursts, distance, shot speed, zone time | NHL Edge | season totals only, 2021-22 on | tested as last season's value |
| GSAx, high-danger and short-handed saves | MoneyPuck shot files | every start | tested |
| Penalties drawn | NHL penalties report | every game | tested |
| Passing, zone entries, pre-shot movement | All Three Zones | paid, about 3,000 games | not available free |
| GAR and similar | Evolving Hockey | subscription | RAPM above is the free equivalent |

Tested earlier by the pickup, stat-leads and linemates work, and not repeated alone: individual expected goals, danger, shot attempts, on-ice shot share and shooting %, finishing, power-play share, ice time, linemate quality.

## Skater tests
Change in how often the better of two same-position skaters is picked, total points, with 95% ranges. Weights always come from earlier seasons.

| Added to the live model | Rest of season, 2022-23 to 2024-25 | Rest of season, 2025-26 and 2026-27 | Next week, 2025-26 and 2026-27 |
|---|---|---|---|
| Goals set (attempts, expected goals, shots, shooting %, finishing) | +0.03 (-0.06, 0.11) | +0.11 (0.01, 0.20) | +0.04 (-0.02, 0.10) |
| Assists set (PP time, on-ice xG, primary and secondary assists) | -0.03 (-0.13, 0.09) | -0.10 (-0.24, 0.03) | -0.01 (-0.07, 0.05) |
| PPP set (PP share and time, PPP/60, unit attempts and xG) | -0.04 (-0.13, 0.08) | +0.14 (-0.01, 0.31) | +0.01 (-0.06, 0.08) |
| Blocks/hits set (PK time, defensive starts, attempts against) | -0.03 (-0.15, 0.09) | +0.19 (0.06, 0.34) | +0.07 (0.02, 0.13) |
| All of the above | -0.02 (-0.20, 0.16) | +0.24 (0.02, 0.48) | +0.05 (-0.04, 0.13) |
| On-ice expected goals, 5v5 | +0.05 (-0.06, 0.17) | +0.09 (-0.05, 0.21) | +0.05 (-0.01, 0.11) |
| RAPM | +0.02 (-0.08, 0.11) | +0.08 (-0.04, 0.17) | +0.05 (-0.01, 0.10) |
| Zone starts | -0.03 (-0.10, 0.04) | -0.02 (-0.08, 0.04) | +0.01 (-0.02, 0.06) |
| Penalties drawn and taken | -0.05 (-0.15, 0.03) | +0.03 (-0.05, 0.12) | +0.01 (-0.04, 0.05) |
| Edge speed, bursts, distance, shot speed (last season) | +0.02 (-0.09, 0.14) | 0.00 (-0.19, 0.22) | -0.03 (-0.13, 0.06) |

For scale, the live model beats plain season average by 3.3 and 4.6 points in the two rest-of-season columns. Limiting the test to early weeks or to players with 12 or fewer games did not change the answer. Opponent expected goals added +0.06 (-0.03 to 0.16) to single-night skater picks.

Why Sameer's report and this test agree: it finds that shot volume and deployment predict best, and those are already the model's inputs. Its lifts are measured from one season to the next over a baseline of last season's rate and role. The live model also sees this season's games, so little is left to add.

## Goalie tests
Same-night starters, live model 54.4% (2022-23 to 2024-25) and 52.3% (2025-26 and 2026-27).

| Added to the live model | 2022-23 to 2024-25 | 2025-26 and 2026-27 | All |
|---|---|---|---|
| Opponent goals + home (switched on) | +0.90 (0.23, 1.59) | +1.19 (0.04, 2.43) | +1.00 (0.41, 1.58) |
| Opponent expected goals + home | +0.76 (0.09, 1.41) | +1.34 (0.23, 2.46) | +0.95 (0.37, 1.52) |
| Both + home | +0.95 (0.27, 1.63) | +1.44 (0.30, 2.63) | +1.11 (0.51, 1.70) |
| Home ice alone | +0.08 (-0.33, 0.49) | -0.19 (-1.13, 0.79) | 0.00 (-0.42, 0.43) |
| GSAx | -0.08 (-0.23, 0.08) | +0.03 (-0.12, 0.17) | -0.04 (-0.15, 0.07) |
| GSAx with high-danger and short-handed | -0.03 (-0.29, 0.23) | -0.01 (-0.30, 0.28) | -0.02 (-0.22, 0.18) |

- Opponent goals and opponent expected goals are not separable, so the simpler one is used. It needs no new download, and it works as well with week-old data (+0.96, 0.38 to 1.54).
- Betting odds, same day only: 54.2% against 53.6% for opponent expected goals + home on the same 3,728 starts, a gap that is not separable from zero (0.55, -0.27 to 1.33). Dropping the odds would cost little if anything proven.
- Goalie calls stay close to coin flips either way.

## Limits
- Several versions were compared, so the best one is probably a little flattered. The opponent effect was positive in both periods in every form tried.
- 2025-26 and 2026-27 have been used as a test several times today.
- Edge data has no dates within a season, so only last season's value could be tested.

Test: `research/advanced_goalie_test.py`. Skater tests were one-off scripts and are not kept. Per-game on-ice data: `data/advanced/`.
