# Styles Farm R&D log

One entry per piece of work, newest last. Every idea tried is counted here, passed or not. Pass marks are written
before a test runs. Points are fantasy points a week; ranges are 95%.

Ideas tried so far in the program (before 2027-01-02, from the reports): about 30 skater-model variants, the
advanced-stats sets, betting lines, breakout watch, goalie starts, the add planner, goalie benching, the trade finder and
the weekly GM plan. Count of program ideas formally tested from 2027-01-02: 0.

---

## 2027-01-02: first step (reproduce, then size)

### Reproducing the weekly GM plan
`python research/gm_plan_replay.py final`, data unchanged since 2026-12-22, code as of commit 2b3ab9a.

| | Report (2027-01-01) | My rerun |
|---|---|---|
| GM plan (core of 15) vs today's advice, same 3 visits | +5.2 (3.1 to 7.3) | +4.8 (2.5 to 6.9) |
| same, vs today's advice every day | +2.0 (-0.4 to 4.5) | +2.8 (0.8 to 4.9) |
| same, vs today's advice one visit a week | +7.1 (4.5 to 9.7) | +6.9 (4.2 to 9.7) |
| plan + injury rule vs today, 3 visits | +7.0 (4.8 to 9.1) | +7.2 (4.7 to 9.6) |
| keeping the core vs not | -1.8 | -2.4 (-3.7 to -1.2) |
| win chance, GM plan vs today 3 visits | 60% vs 50% | 58.3% vs 50% |

Verdict: reproduced within simulation noise, not to the decimal.

Why the numbers differ:
1. numba is not installed here, so the replay ran as plain Python through a stand-in (`rd/_nonumba/`). numba has its
   own random-number generator inside compiled code, so rival claims come out in a different random order.
2. A bug: `rep[g]=x[2]` read past the end of an empty array in early weeks (fewer than three free agents with 10+
   games). Compiled numba does not check this and reads whatever is in memory; plain Python stops. Fixed with a guard
   (`rep=0` in that case). Early weeks are dropped from scoring but the roster carries forward, so it can matter a little.
3. Simulation noise is larger than the report's range suggests. With four other seed sets the same comparison gives
   +5.7, +5.7 and +6.1. Across 16 seeds the mean is +5.6. The 95% range resamples weeks only, so it leaves out about
   plus or minus 0.7 points of seed-to-seed spread. Future tests should pool at least 16 seeds or add that spread.
4. The gain is uneven: about +4.3 in 2025-26 and +9.2 in 2026-27 (9 weeks) across the 16 seeds.

Other findings:
- The script that builds `data/replay/*.npz` is not in the repo, so the replay data can't be rebuilt or extended to
  older seasons from code. That blocks a fresh, untouched exam set.
- 2025-26 and 2026-27 have now been used in many tests, including the sizing runs below. They are no longer a clean
  exam for anything. Honest final tests need older seasons rebuilt and never looked at, plus new weeks from now on.

### Sizing runs (not exams; they looked at all five seasons)
Script: `rd/sizing_2027_01_02.py`. All against the frozen GM plan, 3 visits, seeds 0-3.

| Change | 2022-25 | 2025-27 |
|---|---|---|
| All of today's starters known before the first puck (vs 60%) | +0.1 (-0.6 to 0.8) | -0.0 (-0.9 to 0.8) |
| Only 35% known | -0.9 (-1.5 to -0.2) | -0.3 (-1.1 to 0.7) |
| Every goalie start known all week in advance (ceiling) | +2.8 (1.0 to 4.7) | +0.0 (-3.0 to 2.8) |
| Hurt skater's keep value set by his true healthy share (ceiling, best of 3 scales) | +0.2 (-0.2 to 0.6) | +0.0 (-0.5 to 0.6) |
| Core of 12 instead of 15 | +0.6 (-0.1 to 1.3) | +0.1 (-0.7 to 0.9) |
| Core of 9 | +0.9 (0.2 to 1.7) | +0.3 (-0.7 to 1.2) |
| No core at all (skaters and the 3 fixed goalies) | +1.2 (0.2 to 2.1) | +2.7 (1.4 to 4.0) |
| Core kept, visits every day | +0.7 (-0.9 to 2.3) | +1.8 (0.5 to 3.2) |
| Core kept, up to 5 moves a visit | -0.7 (-1.5 to 0.0) | -0.5 (-1.1 to -0.1) |

What this says:
- Better goalie-start and injury-timing information has little room under the current plan. Even perfect knowledge of
  today's starters, or of how long each injury lasts, adds nothing measurable. Perfect weekly start knowledge is worth
  up to about 3 points, so a realistic forecast would capture well under that.
- The room is in the decision rule. The fixed core costs 1 to 3 points, mostly from the last few spots and the three
  locked goalies (a core of 9 skaters still costs most of it). More visits and more moves a visit should never hurt a
  good policy, yet 5 moves a visit loses points and daily visits add only 1 to 2. The plan uses about 4.2 of 7 adds.

---

## 2027-01-02: step zero, rebuilt replay data

- The NHL stats site is blocked from this computer, and the saved game tables (in the NHL project) have skater games
  only from 2018-19. So the untouched exam is 2019-20, 2020-21 and 2021-22 (2018-19 is history only). Two of the
  three were cut short by Covid.
- `rd/replay_build.py` rebuilds the replay inputs from the game tables into `data/replay_rd/`. Checked against the old
  2022-23 file: player list, points, dressed, team plays, season average, games, last season exact; healthy flag 99.97%;
  rate and dress share correlate 0.994 (the model code changed after the old files were made). Goalies: actual points and
  games exact, starts so far and start share 98 to 99%, model pts/start 0.96, value against that night's opponent 0.93.
- Pickup weights for the rebuild are fitted on 2022-23 to 2025-26 only (numpy; they agree with the live weights to a
  0.998 correlation), so the exam seasons are built with weights that never saw them. Every season uses the same builder.
- Rebuilt 2025-26 and 2026-27 give the GM plan +4.2 over today's advice (16 seeds; old files +5.6). 2025-26 alone:
  +3.8 against +4.3. The rebuilt 2026-27 runs to Dec 29 instead of Dec 21. Close enough to trust the builder.

## 2027-01-02: idea 1, keep-by-value rule. Pass mark, written before any run

Rule: instead of naming 15 skaters and 3 goalies each week who are never dropped while healthy, protect a healthy
skater only while his rest-of-season value above the best free agents is at least X points, and lock the best K goalies.
Everything else is the frozen GM plan. Code: `rd/keep_rule.py`.

Tuning: X in {5, 10, 20, 30, 45, 60}, K in {2, 3}, on the rebuilt 2022-23 to 2026-27, 8 seeds. Choice: the highest mean
gain over the GM plan among versions with at most 0.5 healthy top-9 skater drops per team-season. Frozen in the code
before the exam.

Exam: one run on the rebuilt 2019-20, 2020-21 and 2021-22, 16 seeds, three set visits a week. It passes only if all hold:
1. Beats the current GM plan by 2.0+ points a week, pooled over the three seasons.
2. The whole 95% range (week-block bootstrap on 16-seed means) is above zero, and all four 4-seed groups are above zero.
3. Up in at least 2 of the 3 seasons.
4. Win chance against the same week's rivals on today's advice does not fall.
5. At most 0.5 drops of a healthy top-9 skater per team-season. (Amended below, before the exam: no more than the live GM plan.)
If it passes, it runs on paper beside the live plan before anything is proposed. If it fails, it is reported as failed.

### Tuning result (rebuilt 2022-23 to 2026-27, 8 seeds; gains over the GM plan, points a week)

| Version | Gain | Win chance | Top-9 drops per team-season | Adds a week |
|---|---|---|---|---|
| GM plan (core of 15, 3 goalies locked) | | | 1.06 | 4.3 |
| X=5, lock 3 goalies | +0.97 (0.4 to 1.6) | +1.7 | 0.68 | 4.2 |
| X=10, lock 3 | +1.13 (0.6 to 1.7) | +1.9 | 0.78 | 4.3 |
| X=20 to 60, lock 3 | +1.27 to +1.28 | +2.2 | 0.86 to 0.87 | 4.3 |
| X=5, lock 2 goalies | +1.78 (1.1 to 2.4) | +3.5 | 0.68 | 5.0 |
| **X=10, lock 2** | **+1.81 (1.2 to 2.5)** | **+3.3** | **0.83** | **5.1** |
| X=20 to 60, lock 2 | +1.70 to +1.71 | +3.0 | 0.89 to 0.91 | 5.1 |

Up in all five seasons for every version. Most of the gain is from locking 2 goalies instead of 3, so one more
goalie spot streams. Above X=20 the threshold stops mattering: few healthy skaters are worth that much more than the
free agents, and the plan's own rule already blocks swaps for a player with a lower season average or rate.

Amendment, made before the exam and after seeing only tuning seasons: the pass mark's behaviour test (at most 0.5
top-9 drops per team-season) was set on the belief that the fixed core makes that number zero. It doesn't: the live
GM plan itself scores 1.06, because the core is named once a week and rankings move in between. No version could pass
a limit the live plan fails, so the test becomes: no more top-9 drops than the live GM plan. Its purpose, not dropping
stars more often than today, is unchanged. The selection rule then picks X=10, lock 2 goalies, frozen in the code.

Expectation before the exam: tuning gain +1.8 is under the +2.0 bar, so a pass needs the exam seasons to run higher.

### Exam result (one run, rebuilt 2019-20, 2020-21, 2021-22, 16 seeds): FAILED

| Test | Result | Pass? |
|---|---|---|
| 1. Gain over the GM plan 2.0+ | +1.25 a week (95% range 0.43 to 2.08) | No |
| 2. Whole range above zero, all four seed groups above zero | 0.43 to 2.08; groups +1.24, +1.18, +1.81, +0.77 | Yes |
| 3. Up in 2 of 3 seasons | +1.26, +1.71, +0.95 | Yes |
| 4. Win chance does not fall | +1.9 points | Yes |
| 5. Top-9 drops no more than the GM plan | 0.90 against 0.10 per team-season | No |

The gain is real but small, and it comes from letting a third goalie spot stream (goalie points +1.2 a week, skaters
flat). It also drops top-9 skaters about once a season where the live plan almost never does in these seasons.
Not promoted. Idea 1 counts as tried and failed.

Side result worth more than the idea: on these untouched seasons the live GM plan beats today's advice by +6.5 a week
(5.2 to 7.9), up in all three seasons (+6.5, +8.0, +5.6), win chance +10 points. That is the first clean check of the
plan on seasons it was never tuned or looked at on, though with the rebuilt data, not the old files.

Cost: the three untouched seasons have now been used for one exam. Each further exam on them is logged, so the count
of ideas tested on them stays visible.

Leads from this run, not yet tested: lock 2 goalies but keep the 15-skater core (most of the gain came from the goalie
spot, and the drops from the skaters).
